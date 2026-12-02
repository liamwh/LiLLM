//! Native widened-residual bundle parity and portable graph refusal.
#![allow(clippy::unwrap_used)]

use burn::prelude::{Device, Tensor};
use burn::tensor::{DType, TensorData};
use lillm_core::config::{ModelConfig, Residual};
use lillm_core::model::{ForwardInput, InitConfig, KvCache, Model};
use lillm_core::units::OptimizerStep;
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile};
use lillm_inference::bundle::{self, GenerationConfig, Prefix, Provenance, VerifiedBundle};
use lillm_inference::capability::{ExportTarget, GgufPrecision, Unsupported, preflight};
use serde_json::json;

#[test]
fn widened_residual_native_bundle_restores_logits_and_refuses_external_graphs() {
    let corpus = ["a fox in the garden", "a fox in the garden"];
    let tokenizer = BpeTokenizer::train(&corpus, 272, PretokenizerProfile::LillmDefault).unwrap();
    let device = Device::flex();
    let root = tempfile::tempdir().unwrap();
    let ids = [97, 32, 102, 111];
    let prefix = Prefix::unpadded(&ids).unwrap();
    for (family, branches, depth) in [("dense", 2, None), ("loop", 4, Some(3))] {
        let mut wire = json!({
            "schema_version": 1, "family": family, "profile": "micro",
            "residual": "gated_branches", "branches": branches, "gate_rank": 3,
            "shape": {"vocab_size": tokenizer.vocab_size(), "d_model": 8,
                "n_q_heads": 2, "n_kv_heads": 1, "d_head": 4,
                "n_layers": if depth.is_some() {3} else {1},
                "context_length": 8, "mlp": {"hidden": 12}}
        });
        if depth.is_some() {
            wire["loop"] = json!({"prelude_layers":1,"core_layers":1,"coda_layers":1,
                "train_loops":2,"max_inference_loops":3,"injection":"reinject","injection_alpha":0.17});
        }
        let cfg = ModelConfig::from_json_value(wire).unwrap();
        for (target, format) in [
            (ExportTarget::Onnx { loop_count: depth }, "ONNX"),
            (ExportTarget::Gguf(GgufPrecision::F32), "GGUF"),
            (ExportTarget::Gguf(GgufPrecision::Q8_0), "GGUF"),
            (ExportTarget::Gguf(GgufPrecision::Q4KM), "GGUF"),
        ] {
            let error = preflight(&cfg, &tokenizer, target).unwrap_err();
            assert_eq!(
                error,
                Unsupported::GatedResidual { format },
                "must refuse before graph export"
            );
            assert!(
                error.to_string().contains("SafeTensors"),
                "report the supported alternative"
            );
        }
        let model = Model::new(&cfg, &InitConfig::default(), &device).unwrap();
        let path = root.path().join(family);
        bundle::publish(
            &path,
            &model,
            &tokenizer,
            Provenance {
                checkpoint_sha256: "5c".repeat(32),
                step: OptimizerStep::new(0),
                metrics_sha256: None,
                weight_average: None,
                licence: "Original local test fixture".into(),
            },
            &GenerationConfig {
                max_new_tokens: 2,
                loop_count: depth,
            },
            std::slice::from_ref(&prefix),
        )
        .unwrap();
        let bundle = VerifiedBundle::open(&path).unwrap();
        assert_eq!(
            bundle.config().residual(),
            Residual::GatedBranches,
            "bundle preserves the update rule"
        );
        assert_eq!(
            bundle.config().digest(),
            cfg.digest(),
            "bundle preserves all architectural options"
        );
        let restored = bundle.load_model(&device).unwrap();
        let tokens = Tensor::from_data(TensorData::new(ids.to_vec(), [1, 4]), &device);
        let positions = Tensor::from_data(TensorData::new(vec![0i32, 1, 2, 3], [1, 4]), &device);
        let input = ForwardInput {
            token_ids: tokens.clone(),
            position_ids: positions.clone(),
            attention_mask: Tensor::ones([1, 1, 4, 4], &device),
            loop_count: depth,
        };
        let scores = |model: &Model| {
            model
                .forward(input.clone())
                .unwrap()
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        let expected = scores(&model);
        assert_eq!(
            scores(&restored)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            expected
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            "SafeTensors round trip changed FP32 logits"
        );
        let mut cache = KvCache::new(bundle.config(), 1, depth, DType::F32, &device).unwrap();
        let _prefill = restored
            .forward_step(
                tokens.clone().narrow(1, 0, 3),
                positions.clone().narrow(1, 0, 3),
                Tensor::ones([1, 3], &device),
                &mut cache,
                depth,
            )
            .unwrap();
        let cached = restored
            .forward_step(
                tokens.narrow(1, 3, 1),
                positions.narrow(1, 3, 1),
                Tensor::ones([1, 4], &device),
                &mut cache,
                depth,
            )
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let vocab = tokenizer.vocab_size();
        assert_eq!(cached.len(), vocab, "decode returns one score per token ID");
        for (got, want) in cached.into_iter().zip(&expected[3 * vocab..]) {
            assert!(
                (got - want).abs() <= 1e-5,
                "restored cached logit {got} differs from {want}"
            );
        }
    }
}
