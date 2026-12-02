//! Native hashed memory cache parity and export compatibility.
#![allow(clippy::unwrap_used)]

use burn::prelude::{Device, Tensor};
use burn::tensor::{DType, TensorData};
use lillm_core::config::ModelConfig;
use lillm_core::model::{ForwardInput, InitConfig, KvCache, KvCacheError, Model, ModelError};
use lillm_core::units::OptimizerStep;
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile};
use lillm_inference::bundle::{self, GenerationConfig, Prefix, Provenance, VerifiedBundle};
use lillm_inference::capability::{ExportTarget, GgufPrecision, Unsupported, preflight};
use serde_json::json;

fn configuration(family: &str, branches: Option<usize>, vocab: usize) -> ModelConfig {
    let mut wire = json!({
        "schema_version": 1,
        "family": family,
        "profile": "micro",
        "ngram_memory": "hashed",
        "ngram": {"orders": [2,3], "buckets": [17,19], "width": 3, "seed": 37},
        "shape": {"vocab_size": vocab, "d_model": 12, "d_head": 6,
            "n_q_heads": 2, "n_kv_heads": 1, "context_length": 7,
            "mlp": {"hidden": 20}},
    });
    if family == "loop" {
        wire["loop"] = json!({"prelude_layers":1, "core_layers":1, "coda_layers":1,
            "train_loops":2, "max_inference_loops":4, "injection":"reinject", "injection_alpha":0.13});
    } else {
        wire["shape"]["n_layers"] = json!(1);
    }
    if let Some(branches) = branches {
        wire["residual"] = json!("gated_branches");
        wire["branches"] = json!(branches);
    }
    ModelConfig::from_json_value(wire).unwrap()
}

fn scores(tensor: Tensor<3>) -> Vec<f32> {
    tensor.into_data().try_into_vec().unwrap()
}

fn same_logits(actual: Tensor<3>, expected: Tensor<3>) {
    assert_eq!(actual.dims(), expected.dims(), "logits dimensions");
    for (got, want) in scores(actual).into_iter().zip(scores(expected)) {
        assert!(
            (got - want).abs() <= 2e-5 + 2e-4 * want.abs(),
            "cached {got}, full {want}"
        );
    }
}

#[test]
fn ngram_cached_logits_match_full_prefix_across_packed_dense_and_loop_windows() {
    const BATCH: usize = 2;
    const LENGTH: usize = 7;
    let device = Device::flex();
    let tokens = Tensor::from_data(
        [[257i32, 4, 5, 6, 9, 10, 11], [257, 21, 256, 27, 36, 47, 57]],
        &device,
    );
    let positions = Tensor::from_data([[0i32, 1, 2, 3, 4, 5, 6]; BATCH], &device);
    let segments = [[0, 0, 0, 0, 1, 1, 1], [0, 0, -1, 1, 1, 1, 1]];
    let mask_data = segments
        .iter()
        .flat_map(|row| {
            row.iter()
                .flat_map(move |query| row.iter().map(move |key| *query >= 0 && query == key))
        })
        .collect();
    let mask = Tensor::from_data(
        TensorData::new(mask_data, [BATCH, 1, LENGTH, LENGTH]),
        &device,
    );
    for (family, branches, depth) in [
        ("dense", None, None),
        ("dense", Some(2), None),
        ("loop", None, Some(1)),
        ("loop", Some(4), Some(3)),
    ] {
        let cfg = configuration(family, branches, 263);
        let model = Model::new(&cfg, &InitConfig::default(), &device).unwrap();
        let full = model
            .forward(ForwardInput {
                token_ids: tokens.clone(),
                position_ids: positions.clone(),
                attention_mask: mask.clone(),
                loop_count: depth,
            })
            .unwrap()
            .logits;
        let mut cache = KvCache::new(&cfg, BATCH, depth, DType::F32, &device).unwrap();
        let initial_bytes = cache.bytes();
        assert!(
            initial_bytes > 0,
            "fixed per-row token history counts toward cache storage"
        );
        for (start, end) in [(0, 3), (3, 5), (5, 6), (6, 7)] {
            let len = end - start;
            let positions = positions.clone().narrow(1, start, len);
            let eligible = mask.clone().narrow(2, start, len).narrow(3, 0, end);
            if start == 3 {
                let rejected = model.forward_step_with_mask(
                    Tensor::full([BATCH, len], -1, &device),
                    positions.clone(),
                    eligible.clone(),
                    &mut cache,
                    depth,
                );
                assert!(
                    matches!(rejected, Err(ModelError::Index)),
                    "invalid input must reject before updating n-gram history"
                );
                assert_eq!(
                    cache.cache_len(),
                    start,
                    "a rejected append cannot consume any positions"
                );
            }
            let appended = model
                .forward_step_with_mask(
                    tokens.clone().narrow(1, start, len),
                    positions,
                    eligible,
                    &mut cache,
                    depth,
                )
                .unwrap();
            same_logits(appended, full.clone().narrow(1, start, len));
        }
        let replay_tokens = Tensor::from_data([[31i32, 61], [83, 91]], &device);
        let replay_positions = Tensor::from_data([[7i32, 8]; BATCH], &device);
        assert!(
            matches!(
                model.forward_step(
                    replay_tokens.clone(),
                    replay_positions.clone(),
                    Tensor::ones([BATCH, LENGTH + 2], &device),
                    &mut cache,
                    depth
                ),
                Err(ModelError::Cache(KvCacheError::ContextLimit)),
            ),
            "context exhaustion must not roll the history window silently"
        );
        cache.reset();
        assert_eq!(
            (cache.cache_len(), cache.bytes()),
            (0, initial_bytes),
            "reset releases K/V and retains only empty bounded metadata"
        );
        // Rotary positions continue from the old window. The first token still
        // has no available history, even if its predecessor existed before reset.
        let replay = model
            .forward_step(
                replay_tokens.clone(),
                replay_positions.clone(),
                Tensor::ones([BATCH, 2], &device),
                &mut cache,
                depth,
            )
            .unwrap();
        let fresh = model
            .forward(ForwardInput {
                token_ids: replay_tokens,
                position_ids: replay_positions,
                attention_mask: Tensor::ones([BATCH, 1, 2, 2], &device),
                loop_count: depth,
            })
            .unwrap()
            .logits;
        same_logits(replay, fresh);
    }
}

#[test]
fn ngram_native_bundle_reloads_tables_logits_and_refuses_graph_formats() {
    let tokenizer =
        BpeTokenizer::train(&["fox in a garden"], 263, PretokenizerProfile::LillmDefault).unwrap();
    let device = Device::flex();
    let root = tempfile::tempdir().unwrap();
    let depth = Some(3);
    let cfg = configuration("loop", Some(2), tokenizer.vocab_size());
    let model = Model::new(&cfg, &InitConfig::default(), &device).unwrap();
    for (target, format) in [
        (ExportTarget::Onnx { loop_count: depth }, "ONNX"),
        (ExportTarget::Gguf(GgufPrecision::F32), "GGUF"),
    ] {
        assert_eq!(
            preflight(&cfg, &tokenizer, target),
            Err(Unsupported::NgramMemory { format }),
            "don't silently drop memory from {format}"
        );
    }
    let ids = [257, 102, 111, 120];
    let path = root.path().join("canonical");
    let manifest = bundle::publish(
        &path,
        &model,
        &tokenizer,
        Provenance {
            checkpoint_sha256: "a".repeat(64),
            metrics_sha256: None,
            weight_average: None,
            step: OptimizerStep::new(1),
            licence: "Apache-2.0".into(),
        },
        &GenerationConfig {
            loop_count: depth,
            max_new_tokens: 2,
        },
        &[Prefix::unpadded(&ids).unwrap()],
    )
    .unwrap();
    assert_eq!(
        manifest.native_parity.max_absolute_error, 0.0,
        "publication requires exact CPU logits"
    );
    let bundle = VerifiedBundle::open(&path).unwrap();
    assert_eq!(
        bundle.config(),
        &cfg,
        "hash algorithm, seed, versions, shapes and injection survive reload"
    );
    let restored = bundle.load_model(&device).unwrap();
    let forward = |m: &Model| {
        scores(
            m.forward(ForwardInput {
                token_ids: Tensor::from_data([ids.map(i32::from)], &device),
                position_ids: Tensor::from_data([[0i32, 1, 2, 3]], &device),
                attention_mask: Tensor::ones([1, 1, 4, 4], &device),
                loop_count: depth,
            })
            .unwrap()
            .logits,
        )
    };
    assert_eq!(
        forward(&restored),
        forward(&model),
        "standalone native reload preserves logits with both memory orders"
    );
}
