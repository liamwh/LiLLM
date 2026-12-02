//! Native GatedNorm bundle round trips and strict external format rejection.
#![allow(clippy::unwrap_used)]

use burn::prelude::{Device, Tensor};
use burn::tensor::TensorData;
use lillm_core::config::ModelConfig;
use lillm_core::model::{ForwardInput, InitConfig, Model};
use lillm_core::units::OptimizerStep;
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile};
use lillm_inference::bundle::{self, GenerationConfig, Prefix, Provenance, VerifiedBundle};
use lillm_inference::capability::{ExportTarget, GgufPrecision, Unsupported, preflight};
use serde_json::json;

#[test]
fn gated_norm_bundle_round_trips_dense_and_loop_but_graph_formats_refuse() {
    let corpus = ["a fox in the garden", "a fox in the garden"];
    let tokenizer = BpeTokenizer::train(&corpus, 272, PretokenizerProfile::LillmDefault).unwrap();
    let device = Device::flex();
    let root = tempfile::tempdir().unwrap();
    let prefix = Prefix::unpadded(&[97, 32, 102, 111]).unwrap();
    for (family, depth) in [("dense", None), ("loop", Some(2))] {
        let mut value = json!({
            "schema_version": 1, "family": family, "profile": "micro", "pre_norm": "gated",
            "gate_rank": 3, "shape": {"vocab_size": tokenizer.vocab_size(), "d_model": 8,
            "n_q_heads": 2, "n_kv_heads": 1, "d_head": 4, "n_layers": if depth.is_some() {3} else {1},
            "context_length": 8, "mlp": {"hidden": 12}}
        });
        if depth.is_some() {
            value["loop"] = json!({"prelude_layers":1,"core_layers":1,"coda_layers":1,
                "train_loops":2,"max_inference_loops":3,"injection":"reinject","injection_alpha":0.1});
        }
        let cfg = ModelConfig::from_json_value(value).unwrap();
        for (target, format) in [
            (ExportTarget::Onnx { loop_count: depth }, "ONNX"),
            (ExportTarget::Gguf(GgufPrecision::F32), "GGUF"),
            (ExportTarget::Gguf(GgufPrecision::Q8_0), "GGUF"),
            (ExportTarget::Gguf(GgufPrecision::Q4KM), "GGUF"),
        ] {
            let error = preflight(&cfg, &tokenizer, target).unwrap_err();
            assert_eq!(error, Unsupported::GatedNorm { format });
            assert!(error.to_string().contains("SafeTensors"));
        }
        let model = Model::new(
            &cfg,
            &InitConfig {
                seed: 39,
                ..InitConfig::default()
            },
            &device,
        )
        .unwrap();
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
        assert_eq!(bundle.config(), &cfg);
        let restored = bundle.load_model(&device).unwrap();
        let scores = |model: &Model| {
            model
                .forward(ForwardInput {
                    token_ids: Tensor::from_data(
                        TensorData::new(vec![97i32, 32, 102, 111], [1, 4]),
                        &device,
                    ),
                    position_ids: Tensor::from_data(
                        TensorData::new(vec![0i32, 1, 2, 3], [1, 4]),
                        &device,
                    ),
                    attention_mask: Tensor::from_data(
                        TensorData::new(vec![true; 16], [1, 1, 4, 4]),
                        &device,
                    ),
                    loop_count: depth,
                })
                .unwrap()
                .logits
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        assert!(
            scores(&model)
                .iter()
                .zip(scores(&restored))
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
