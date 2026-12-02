#![allow(clippy::unwrap_used)]

use std::path::Path;

use approx::assert_relative_eq;
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::prelude::{Device, Tensor};
use burn::tensor::TensorData;
use lillm_core::config::ModelConfig;
use lillm_core::model::{ForwardInput, InitConfig};
use lillm_core::registry::parameter_layout;
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile};
use lillm_data::units::TokenCount;
use lillm_inference::bundle::{self, GenerationConfig, Prefix, Provenance, VerifiedBundle};
use serde_json::json;

use super::*;
use crate::checkpoint::{self, CheckpointKind, Metadata, Published};
use crate::optim::{GroupedOptimizer, OptimizerConfig};

fn architecture(vocab: usize, recurrent: bool) -> ModelConfig {
    let mut cfg = json!({
        "schema_version": 1, "family": if recurrent { "loop" } else { "dense" },
        "embeddings": {"tied": true},
        "shape": {"vocab_size": vocab, "d_model": 8, "n_q_heads": 2, "n_kv_heads": 1,
            "d_head": 4, "n_layers": if recurrent { 3 } else { 1 }, "context_length": 4,
            "mlp": {"hidden": 12}}
    });
    if recurrent {
        cfg["loop"] = json!({"prelude_layers": 1, "core_layers": 1, "coda_layers": 1,
            "train_loops": 2, "max_inference_loops": 3, "injection": "none"});
    }
    ModelConfig::from_json_value(cfg).unwrap()
}

fn embedding(model: &Model) -> ParamId {
    model
        .parameter_paths()
        .into_iter()
        .find(|p| p.path == "token_embd")
        .unwrap()
        .id
}

// Only channel 0 of token rows 0 and 1 is nonzero. Zero residual output
// projections make each block an identity at any depth. The tied head's two
// nonzero logits are x*x/rms and x/rms, with rms computed independently below.
fn base(cfg: &ModelConfig, x: f32, device: &Device) -> Model {
    struct Seed(ParamId, ParamId, Option<ParamId>, f32);
    impl ModuleMapper for Seed {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let id = param.id;
            param.map(|tensor| {
                let shape = tensor.dims();
                let mut values = vec![if id == self.1 { 1.0 } else { 0.0 }; shape.iter().product()];
                if id == self.0 || Some(id) == self.2 {
                    values[0] = self.3;
                }
                if id == self.0 {
                    values[shape[D - 1]] = 1.0;
                }
                Tensor::from_data(TensorData::new(values, shape), &tensor.device())
            })
        }
    }
    let model = Model::new(cfg, &InitConfig::default(), device).unwrap();
    let norm = model
        .parameter_paths()
        .into_iter()
        .find(|p| p.path == "final_norm")
        .unwrap()
        .id;
    let token = embedding(&model);
    let probe = recurrent_probe(&model);
    model.map(&mut Seed(token, norm, probe, x))
}

fn replace(model: Model, x: f32, freeze: bool) -> Model {
    struct Replace(ParamId, Option<ParamId>, f32, bool);
    impl ModuleMapper for Replace {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let id = param.id;
            if id != self.0 && Some(id) != self.1 {
                return param;
            }
            param.map(|tensor| {
                let shape = tensor.dims();
                let mut values = vec![0.0; shape.iter().product()];
                values[0] = self.2;
                if id == self.0 {
                    values[shape[D - 1]] = 1.0;
                }
                Tensor::from_data(TensorData::new(values, shape), &tensor.device())
                    .set_require_grad(!self.3 && tensor.is_require_grad())
            })
        }
    }
    let token = embedding(&model);
    let probe = recurrent_probe(&model);
    model.map(&mut Replace(token, probe, x, freeze))
}

fn recurrent_probe(model: &Model) -> Option<ParamId> {
    model
        .parameter_paths()
        .into_iter()
        .find(|p| p.path == "blocks.1.ffn_up")
        .map(|p| p.id)
}

fn recurrent_value(model: &Model) -> f32 {
    struct Read(ParamId, Option<f32>);
    impl ModuleVisitor for Read {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            if parameter.id == self.0 {
                assert!(self.1.is_none(), "a shared core tensor must have one owner");
                self.1 = Some(parameter.val().into_data().as_slice::<f32>().unwrap()[0]);
            }
        }
    }
    let mut read = Read(recurrent_probe(model).unwrap(), None);
    model.visit(&mut read);
    read.1.unwrap()
}

fn logits(model: &Model) -> Vec<f32> {
    let device = model.device();
    model
        .forward(ForwardInput {
            token_ids: Tensor::from_data(TensorData::new(vec![0i32], [1, 1]), &device),
            position_ids: Tensor::from_data(TensorData::new(vec![0i32], [1, 1]), &device),
            attention_mask: Tensor::from_data(TensorData::new(vec![true], [1, 1, 1, 1]), &device),
            loop_count: model.config().recurrence().map(|_| 2),
        })
        .unwrap()
        .logits
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()
}

fn check_forward(model: &Model, x: f64) {
    let logits = logits(model);
    let c = model.config();
    let rms = (x * x / c.shape().d_model as f64 + c.norm().epsilon).sqrt();
    assert_relative_eq!(
        f64::from(logits[0]),
        x * x / rms,
        epsilon = 1e-5,
        max_relative = 1e-6
    );
    assert_relative_eq!(
        f64::from(logits[1]),
        x / rms,
        epsilon = 1e-5,
        max_relative = 1e-6
    );
    assert!(
        logits[2..].iter().all(|&x| x == 0.0),
        "other token rows must stay zero with a tied head"
    );
}

fn lineage() -> Lineage {
    Lineage {
        run_id: Uuid::now_v7(),
        job_id: Uuid::now_v7(),
        attempt: 1,
        parent: None,
    }
}

fn metadata(model: &Model, lineage: Lineage, at: u64) -> Metadata {
    Metadata {
        model: model.config().clone(),
        lineage,
        stage: Stage::Pretrain,
        kind: CheckpointKind::Periodic,
        recipe_digest: Sha256Digest::of(b"one recipe and seed"),
        data: DataIdentity {
            dataset: Sha256Digest::of(b"dataset"),
            tokenizer: Sha256Digest::of(b"tokenizer"),
        },
        precision: Precision::F32,
        step: step(at),
    }
}

fn step(step: u64) -> OptimizerStep {
    OptimizerStep::new(step)
}
fn tokens(tokens: u64) -> TokenCount {
    TokenCount::new(tokens)
}

#[test]
fn ema_matches_token_oracle_after_native_interruption_with_tied_recurrent_weights() {
    let root = tempfile::tempdir().unwrap();
    let device = Device::flex();
    let raw0 = base(&architecture(263, true), 2.0, &device.clone().autodiff()).train();
    let config = EmaConfig {
        start: EmaStart::Steps { step: step(0) },
        decay: EmaDecay::ValidTokens { half_life: 4.0 },
    };
    let mut live = EmaState::new(config, &raw0, step(0), tokens(0)).unwrap();
    let initial = live.weights().unwrap();
    let layout = parameter_layout(initial.config()).unwrap();
    assert!(
        layout
            .iter()
            .find(|p| p.name == "token_embd")
            .is_some_and(|p| p.aliases == ["output"]),
        "the fixture must exercise the tied alias"
    );
    assert_eq!(
        initial.parameter_paths(),
        raw0.parameter_paths(),
        "EMA uses the raw model's unique native identities"
    );
    assert!(
        !initial.device().is_autodiff(),
        "EMA must not retain an autodiff graph"
    );
    check_forward(initial, 2.0);

    let raw1 = replace(raw0, 6.0, false);
    live.commit(&raw1, step(1), tokens(4)).unwrap();
    let before = live.metadata();
    assert!(
        live.commit(&raw1, step(1), tokens(8)).is_err(),
        "a skipped/replayed update must not be consumed"
    );
    assert_eq!(
        live.metadata(),
        before,
        "a rejected update must leave cursors unchanged"
    );
    check_forward(live.weights().unwrap(), 4.0);
    let optimizer = GroupedOptimizer::for_model(&raw1, OptimizerConfig::default()).unwrap();
    let published = checkpoint::publish_pretrain(
        root.path(),
        metadata(&raw1, lineage(), 1),
        &raw1,
        &optimizer,
        &(),
        Some(&live),
    )
    .unwrap();
    let derived = ema_checkpoint(&published.path, &device).unwrap();
    assert_eq!(
        logits(&derived.model),
        logits(live.weights().unwrap()),
        "native EMA reload must reproduce logits bit for bit"
    );
    let (manifest, stored, weights) = checkpoint::load_ema(&published.path, &device).unwrap();
    assert_eq!(
        stored, before,
        "native metadata must retain the exact start and cursor"
    );
    let restored_raw = checkpoint::load_model(&published.path, &device.clone().autodiff())
        .unwrap()
        .0
        .train();
    let mut resumed = EmaState::restore(
        config,
        stored,
        Some(weights),
        &restored_raw,
        manifest.metadata.step,
        tokens(4),
    )
    .unwrap();
    resumed
        .commit(&replace(restored_raw, -4.0, false), step(2), tokens(12))
        .unwrap();
    live.commit(&replace(raw1, -4.0, false), step(2), tokens(12))
        .unwrap();
    // Exact oracle: x=2 receives 1/2 retention after 4 tokens, then 1/4
    // retention after a further 8 valid tokens. The stored initial mass is 1/8.
    check_forward(resumed.weights().unwrap(), -2.0);
    assert_eq!(
        recurrent_value(resumed.weights().unwrap()),
        -2.0,
        "the core tensor must advance once per optimiser update, not once per logical layer"
    );
    assert_eq!(
        logits(resumed.weights().unwrap()),
        logits(live.weights().unwrap()),
        "interruption must preserve rounding and forward results"
    );
    assert_relative_eq!(
        resumed.metadata().effective_decay().unwrap(),
        0.125,
        epsilon = 1e-15
    );
}

#[test]
fn ema_delayed_activation_and_invalid_transitions_leave_state_unchanged() {
    let device = Device::flex().autodiff();
    let raw0 = base(&architecture(263, false), 2.0, &device).train();
    let cfg = EmaConfig {
        start: EmaStart::ValidTokens { tokens: tokens(5) },
        decay: EmaDecay::Steps { half_life: 1.0 },
    };
    let mut average = EmaState::new(cfg, &raw0, step(0), tokens(0)).unwrap();
    let raw1 = replace(raw0, 8.0, false);
    average.commit(&raw1, step(1), tokens(2)).unwrap();
    assert!(
        average.weights().is_none(),
        "no average may exist before the first eligible committed boundary"
    );
    average = EmaState::restore(cfg, average.metadata(), None, &raw1, step(1), tokens(2)).unwrap();
    let raw2 = replace(raw1, 4.0, false);
    average.commit(&raw2, step(2), tokens(7)).unwrap();
    assert_eq!(
        average.metadata().updates(),
        step(0),
        "a crossing update seeds the average without double-counting itself"
    );
    check_forward(average.weights().unwrap(), 4.0);
    let seeded = average.metadata();
    let before = logits(average.weights().unwrap());
    assert!(
        EmaState::restore(cfg, seeded, None, &raw2, step(2), tokens(7)).is_err(),
        "active native EMA weights are mandatory"
    );
    assert!(
        EmaState::restore(cfg, seeded, Some(raw2.valid()), &raw2, step(2), tokens(8)).is_err(),
        "persisted EMA progress must exactly match training progress"
    );
    for invalid in [
        replace(raw2.clone(), f32::NAN, false),
        replace(raw2.clone(), 10.0, true),
        base(raw2.config(), 10.0, &device).train(),
    ] {
        assert!(
            average.commit(&invalid, step(3), tokens(8)).is_err(),
            "nonfinite parameters, freezing changes and new parameter IDs must be rejected"
        );
        assert_eq!(
            average.metadata(),
            seeded,
            "a rejected update must not advance EMA"
        );
        assert_eq!(
            logits(average.weights().unwrap()),
            before,
            "a rejected update must not partially replace weights"
        );
    }
    assert!(
        average.commit(&raw2, step(4), tokens(8)).is_err(),
        "gaps must not silently alter EMA cadence"
    );
    assert!(
        average.commit(&raw2, step(3), tokens(7)).is_err(),
        "an update needs at least one valid target"
    );
    average
        .commit(&replace(raw2, 10.0, false), step(3), tokens(8))
        .unwrap();
    check_forward(average.weights().unwrap(), 7.0);

    for decay in [
        EmaDecay::Beta { beta: f64::NAN },
        EmaDecay::Beta { beta: 1.0 },
        EmaDecay::Steps { half_life: -1.0 },
        EmaDecay::ValidTokens {
            half_life: f64::INFINITY,
        },
    ] {
        assert!(
            EmaConfig { decay, ..cfg }.validate().is_err(),
            "invalid retention configuration is rejected before use"
        );
    }
}

fn publish(root: &Path, model: &Model, metadata: Metadata) -> Published {
    let optimizer = GroupedOptimizer::for_model(model, OptimizerConfig::default()).unwrap();
    checkpoint::publish(root, metadata, model, &optimizer, &()).unwrap()
}

#[test]
fn tail_native_and_portable_logits_match_independent_tied_forward() {
    let root = tempfile::tempdir().unwrap();
    let tokenizer =
        BpeTokenizer::train(&["fox in a garden"], 263, PretokenizerProfile::LillmDefault).unwrap();
    let device = Device::flex();
    let initial = base(
        &architecture(tokenizer.vocab_size(), true),
        2.0,
        &device.clone().autodiff(),
    )
    .train();
    let mut first_meta = metadata(&initial, lineage(), 1);
    first_meta.data.tokenizer = tokenizer.digest().unwrap().into();
    let first = publish(root.path(), &initial, first_meta.clone());
    let last = replace(initial, 6.0, false);
    let second = publish(
        root.path(),
        &last,
        Metadata {
            step: step(2),
            ..first_meta
        },
    );
    let paths = [&first.path, &second.path];
    let single = average_checkpoints(&paths[..1], None, &device).unwrap();
    let native = checkpoint::load_model(&first.path, &device).unwrap().0;
    assert_eq!(
        logits(&single.model),
        logits(&native),
        "one source must load unchanged"
    );
    let uniform = average_checkpoints(&paths, None, &device).unwrap();
    check_forward(&uniform.model, 4.0);
    let derived = average_checkpoints(&paths, Some(&[f64::MAX / 3.0, f64::MAX]), &device).unwrap();
    check_forward(&derived.model, 5.0);
    assert_eq!(
        recurrent_value(&derived.model),
        5.0,
        "sum one tensor per recurrent owner"
    );
    let sources = match &derived.provenance.variant {
        WeightVariant::Tail { sources } => Some(sources),
        WeightVariant::Ema { .. } => None,
    }
    .unwrap();
    assert_eq!(
        sources[0].checkpoint.manifest_sha256, first.digest,
        "the first source must be content-addressed"
    );
    assert_eq!(
        sources[1].checkpoint.checkpoint_id, second.manifest.checkpoint_id,
        "the last source must retain its native checkpoint identity"
    );
    assert_relative_eq!(sources[0].weight, 0.25, epsilon = 1e-15);
    assert_relative_eq!(sources[1].weight, 0.75, epsilon = 1e-15);

    let destination = root.path().join("portable");
    bundle::publish(
        &destination,
        &derived.model,
        &tokenizer,
        Provenance {
            checkpoint_sha256: second.digest.to_string(),
            step: step(2),
            metrics_sha256: None,
            weight_average: Some(serde_json::to_value(&derived.provenance).unwrap()),
            licence: "Local test weights".into(),
        },
        &GenerationConfig {
            max_new_tokens: 1,
            loop_count: Some(2),
        },
        &[Prefix::unpadded(&[0]).unwrap()],
    )
    .unwrap();
    let restored = VerifiedBundle::open(&destination)
        .unwrap()
        .load_model(&device)
        .unwrap();
    assert_eq!(
        logits(&derived.model),
        logits(&restored),
        "the normal SafeTensors loader must reproduce native averaged logits"
    );
}

#[test]
fn tail_rejects_mismatched_metadata_invalid_weights_and_corrupt_payload() {
    let root = tempfile::tempdir().unwrap();
    let device = Device::flex();
    let a = base(&architecture(263, false), 1.0, &device.clone().autodiff()).train();
    let first_meta = metadata(&a, lineage(), 1);
    let first = publish(root.path(), &a, first_meta.clone());
    let b = replace(a.clone(), 3.0, false);
    let second_meta = Metadata {
        step: step(2),
        ..first_meta.clone()
    };
    let second = publish(root.path(), &b, second_meta.clone());
    for invalid in [
        &[][..],
        &[1.0],
        &[1.0, f64::NAN],
        &[-1.0, 2.0],
        &[0.0, -0.0],
    ] {
        assert!(
            average_checkpoints(&[&first.path, &second.path], Some(invalid), &device).is_err(),
            "invalid explicit mass must be rejected"
        );
    }
    assert!(
        average_checkpoints(&[&second.path, &first.path], None, &device).is_err(),
        "tail selection must be chronological"
    );
    assert!(
        average_checkpoints(&[&first.path, &first.path], None, &device).is_err(),
        "a checkpoint cannot be counted twice"
    );
    let other_model = base(a.config(), 3.0, &device.clone().autodiff()).train();
    for (model, meta) in [
        (
            &b,
            Metadata {
                lineage: lineage(),
                ..second_meta.clone()
            },
        ),
        (
            &b,
            Metadata {
                stage: Stage::Sft,
                ..second_meta.clone()
            },
        ),
        (
            &b,
            Metadata {
                recipe_digest: Sha256Digest::of(b"different seed"),
                ..second_meta.clone()
            },
        ),
        (
            &b,
            Metadata {
                data: DataIdentity {
                    tokenizer: Sha256Digest::of(b"different tokenizer"),
                    ..second_meta.data
                },
                ..second_meta.clone()
            },
        ),
        (&other_model, second_meta),
    ] {
        let different = publish(root.path(), model, meta);
        assert!(
            matches!(
                average_checkpoints(&[&first.path, &different.path], None, &device),
                Err(AveragingError::Source { .. })
            ),
            "a valid but incompatible checkpoint cannot enter the average"
        );
    }
    std::fs::write(second.path.join("model.bpk"), b"corrupt").unwrap();
    let denied =
        average_checkpoints_with_permit(&[&first.path, &second.path], None, &device, |path| {
            if path == second.path.as_path() {
                return Err(std::io::Error::other("stop before opening corrupt source").into());
            }
            Ok(())
        });
    assert!(
        matches!(denied, Err(AveragingError::Permit(_))),
        "permit must stop the load before checking the corrupt payload"
    );
    assert!(
        matches!(
            average_checkpoints(&[&first.path, &second.path], Some(&[1.0, 0.0]), &device),
            Err(AveragingError::Checkpoint(_))
        ),
        "a zero-weight source must still pass integrity checks"
    );
}
