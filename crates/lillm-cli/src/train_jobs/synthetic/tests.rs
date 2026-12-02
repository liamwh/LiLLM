#![allow(clippy::expect_used)]

use std::cell::Cell;

use burn::prelude::Device;
use lillm_core::model::{InitConfig, Model};
use lillm_core::units::OptimizerStep;
use lillm_data::tokenizer::{BpeTokenizer, PretokenizerProfile};
use lillm_train::checkpoint::{self, CheckpointKind, Lineage, Metadata, Stage};
use lillm_train::config::{DataIdentity, Precision, Sha256Digest};
use lillm_train::optim::{GroupedOptimizer, OptimizerConfig};
use lillm_train::pretrain::Progress;

use super::*;

fn architecture(context: usize) -> ModelConfig {
    ModelConfig::from_toml_str(&format!(
        "schema_version=1\nfamily=\"loop\"\n[shape]\nvocab_size=263\nd_model=8\nn_layers=3\n\
         n_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length={context}\n\
         [shape.mlp]\nactivation=\"relu2\"\nhidden=12\n[embeddings]\ntied=true\n\
         [loop]\nprelude_layers=1\ncore_layers=1\ncoda_layers=1\n\
         max_inference_loops=4\ninjection=\"none\"\ntrain_loops=1"
    ))
    .expect("valid small CPU recurrence model")
}

fn byte_tokenizer() -> BpeTokenizer {
    BpeTokenizer::train(&["fixture"], 263, PretokenizerProfile::LillmDefault)
        .expect("train byte vocabulary")
}

fn generator<'a>(
    model: &'a Model,
    tokenizer: &'a BpeTokenizer,
    device: &'a Device,
) -> Generator<'a> {
    Generator {
        model,
        tokenizer,
        device,
        model_digest: "fixture",
        tokenizer_digest: "byte_fixture",
    }
}

#[test]
fn cpu_sweep_meters_each_forward_with_equal_case_coverage() {
    let config = architecture(64);
    let device = Device::flex();
    let initial = Model::new(&config, &InitConfig::default(), &Device::flex().autodiff())
        .expect("create trainable CPU model");
    let optimizer = GroupedOptimizer::for_model(&initial, OptimizerConfig::default())
        .expect("create checkpoint optimiser without updates");
    let tokenizer = byte_tokenizer();
    let tokenizer_digest = Sha256Digest::from(tokenizer.digest().expect("tokenizer digest"));
    let root = tempfile::tempdir().expect("private checkpoint directory");
    let saved = checkpoint::publish(
        root.path(),
        Metadata {
            stage: Stage::Pretrain,
            kind: CheckpointKind::Initial,
            lineage: Lineage {
                run_id: Uuid::now_v7(),
                job_id: Uuid::now_v7(),
                attempt: 1,
                parent: None,
            },
            model: config.clone(),
            recipe_digest: Sha256Digest::of(b"synthetic CPU fixture recipe"),
            data: DataIdentity {
                dataset: Sha256Digest::of(b"synthetic CPU fixture data identity"),
                tokenizer: tokenizer_digest,
            },
            precision: Precision::F32,
            step: OptimizerStep::ZERO,
        },
        &initial,
        &optimizer,
        &serde_json::json!({"progress": Progress::default()}),
    )
    .expect("publish untrained native checkpoint");
    let (model, manifest) =
        checkpoint::load_model(&saved.path, &device).expect("verify and load native checkpoint");
    let checkpoint_digest = saved.digest.to_string();
    let tokenizer_digest = tokenizer_digest.to_string();
    let generator = Generator {
        model: &model,
        tokenizer: &tokenizer,
        device: &device,
        model_digest: &checkpoint_digest,
        tokenizer_digest: &tokenizer_digest,
    };
    let evidence =
        synthetic::recorded_depth(&saved.path, &manifest).expect("read native depth evidence");
    let recipe: Recipe = toml::from_str("loop_counts = [1, 4]\nmax_new_tokens = 3\nseed = 19")
        .expect("bounded recipe");
    recipe.validate().expect("valid syntax");
    recipe.check_model(&config).expect("both depths supported");
    let mut permits = 0;
    let report = sweep(
        &generator,
        manifest.checkpoint_id,
        &recipe,
        evidence,
        || {
            permits += 1;
            Ok(())
        },
        || false,
    )
    .expect("complete CPU sweep");
    let evaluated: Vec<_> = report.depths.iter().map(|depth| depth.loop_count).collect();
    assert_eq!(
        evaluated,
        [Some(1), Some(4)],
        "report every declared depth exactly once in order",
    );

    let mut expected_permits = 0;
    for depth in &report.depths {
        let loop_count = depth.loop_count.expect("recurrent model depth");
        assert_eq!(
            depth.logical_depth,
            loop_count + 2,
            "count prelude and coda as well as recurrent steps",
        );
        assert_eq!(
            depth.trained_depth_support,
            DepthSupport::NoCommittedUpdates,
            "configured training depth is not evidence of a committed update",
        );
        assert_eq!(
            depth.quality.overall.examples, report.baseline.overall.examples,
            "model and baseline must use identical denominators",
        );
        for (task, score) in &report.baseline.by_task {
            assert_eq!(
                depth.quality.by_task[task].examples, score.examples,
                "same held-out task coverage at every depth",
            );
        }
        let mut positions = 0;
        let mut pairs = 0;
        let mut forwards = 0;
        for (result, case) in depth.results.iter().zip(&report.examples) {
            assert_eq!(result.id, case.id, "same case order at every depth");
            let length = case.prompt.len() as u64 + 1; // byte tokenizer plus BOS
            let sampled = result.sampled_tokens.get();
            assert_eq!(
                result.prompt_tokens.get(),
                length,
                "the encoded prompt must not be truncated or altered",
            );
            assert!(
                (1..=3).contains(&sampled),
                "both depths must obey the same completion cap",
            );
            positions += sampled * length + (sampled * (sampled - 1)) / 2;
            pairs += (length..length + sampled).map(|p| p * p).sum::<u64>();
            forwards += sampled;
        }
        assert_eq!(
            depth.compute.forwarded_positions.get(),
            positions,
            "count the entire active prefix at each forward",
        );
        assert_eq!(
            depth.compute.forward_calls, forwards,
            "selected EOS still costs a forward",
        );
        // Q and O are 8×8, K and V are 8×4, the MLP has two 8×12
        // projections, and the head is 8×263. One MAC costs two FLOPs.
        let layers = u64::from(loop_count + 2);
        let projection_flops = 2 * positions * (layers * 384 + 2104);
        let attention_flops = 4 * pairs * 8 * layers;
        assert_eq!(
            depth.compute.estimated_forward_flops,
            (projection_flops + attention_flops) as f64,
            "nominal forward work includes the square attention at each actual prefix",
        );
        expected_permits += forwards;
    }
    assert_eq!(
        permits, expected_permits,
        "obtain one permit, not two, per synchronous forward/readback",
    );
}

#[test]
fn short_context_and_denied_permit_cannot_turn_into_bad_scores() {
    let device = Device::flex();
    let tokenizer = byte_tokenizer();
    let recipe: Recipe = toml::from_str("loop_counts = [1]").expect("bounded recipe");
    for (context, permit_count, expected_error) in [
        (16, 0, "synthetic context too short"),
        (64, 1, "fixture denied permit"),
    ] {
        let model = Model::new(&architecture(context), &InitConfig::default(), &device)
            .expect("create CPU model");
        let generator = generator(&model, &tokenizer, &device);
        let mut permits = 0;
        let result = sweep(
            &generator,
            Uuid::nil(),
            &recipe,
            DepthEvidence::NotApplicable,
            || {
                permits += 1;
                Err(invalid("fixture denied permit"))
            },
            || false,
        );
        assert_eq!(
            permits, permit_count,
            "reject an invalid context before any forward and never retry a denied permit",
        );
        let error = result.err().expect("cannot report a partial sweep");
        assert!(
            error.to_string().starts_with(expected_error),
            "the worker must fail explicitly instead of dropping a case or reporting a model failure: {error}",
        );
    }
}

#[test]
fn cancelling_after_readback_aborts_the_entire_sweep() {
    let device = Device::flex();
    let model =
        Model::new(&architecture(64), &InitConfig::default(), &device).expect("create CPU model");
    let tokenizer = byte_tokenizer();
    let generator = generator(&model, &tokenizer, &device);
    let recipe: Recipe = toml::from_str("loop_counts = [1, 4]").expect("bounded recipe");
    let permits = Cell::new(0);
    let result = sweep(
        &generator,
        Uuid::nil(),
        &recipe,
        DepthEvidence::NotApplicable,
        || {
            permits.set(permits.get() + 1);
            Ok(())
        },
        || permits.get() == 1,
    );
    assert_eq!(
        permits.get(),
        1,
        "no further forward after cancellation at readback"
    );
    let error = result.err().expect("cannot report a partial sweep");
    assert!(
        matches!(
            error.downcast_ref::<WorkerError>(),
            Some(WorkerError::Stopped)
        ),
        "cancelled depth must not be published as a degraded score",
    );
}

#[test]
fn dry_run_rejects_duplicate_out_of_order_or_unbounded_depths() {
    for input in [
        "loop_counts = [1, 1]",
        "loop_counts = [3, 1]",
        "loop_counts = [0]",
        "loop_counts = [65]",
        "max_new_tokens = 0",
        "max_new_tokens = 2",
        "max_new_tokens = 17",
    ] {
        let recipe: Recipe = toml::from_str(input).expect("valid TOML with invalid bounds");
        assert!(
            recipe.validate().is_err(),
            "invalid dry run was accepted: {input}",
        );
    }
    let recipe: Recipe = toml::from_str("loop_counts = [1, 5]").expect("valid TOML");
    assert!(
        recipe.validate().is_ok(),
        "a global valid cap needs the actual model check",
    );
    assert!(
        recipe.check_model(&architecture(64)).is_err(),
        "selected architecture has a lower cap",
    );
}
