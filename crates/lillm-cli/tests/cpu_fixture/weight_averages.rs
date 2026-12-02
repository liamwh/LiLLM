use std::fs;
use std::num::NonZeroU64;
use std::path::Path;

use burn::prelude::Device;
use lillm_core::units::OptimizerStep;
use lillm_data::dataset::Split;
use lillm_inference::bundle::VerifiedBundle;
use lillm_registry::{CheckpointRecord, Db, Page, RunRecord};
use lillm_telemetry::events::{EventKind, ValidationPayload};
use lillm_train::averaging::{EmaConfig, EmaDecay, EmaStart};
use lillm_train::config::TrainConfig;
use serde_json::{Value, json};

use super::{
    Fixture, attempt_events, evaluation_plans, exercise_training, oracle, oracle_model,
    validated_export,
};

#[tokio::test]
async fn ema_and_tail_export_and_evaluate_through_cpu_worker() {
    exercise_training(Fixture::WeightAverages).await;
}

pub(super) fn configure(recipe: &mut TrainConfig) {
    recipe.ema = Some(EmaConfig {
        start: EmaStart::Steps {
            step: OptimizerStep::new(1),
        },
        decay: EmaDecay::Steps { half_life: 2.0 },
    });
    recipe.checkpoint_every = NonZeroU64::new(2);
    recipe.limits.max_steps = OptimizerStep::new(4);
}

pub(super) async fn verify(home: &Path, db: &Db, run: &RunRecord, anchor: &CheckpointRecord) {
    let earlier = db
        .registry()
        .list_checkpoints(Page::default())
        .await
        .unwrap()
        .into_iter()
        .find(|cp| cp.run_id == run.id && cp.optimizer_step == 2)
        .unwrap();
    let earlier_id = earlier.id.to_string();
    let plan = evaluation_plans::freeze(home, anchor.id,
        json!({"kind": "weight_averaging", "earlier_checkpoints": [earlier.id], "weights": [1.0, 3.0]})).await;
    assert_eq!(
        plan["earlier_cut"][0]["manifest_sha256"], earlier.path_digest,
        "source lineage includes the exact earlier manifest"
    );
    let raw = evaluation_plans::submit(home, &plan, 0);
    let expected = oracle(home, run, anchor, Split::Validation, None);
    let raw = validation_metric(home, &raw);
    assert_eq!(
        raw.raw_coverage.unwrap().sha256,
        expected.raw_coverage,
        "raw arm scores the frozen held-out prefix"
    );
    assert!(
        (raw.ce_nats - expected.nll / expected.tokens as f64).abs() < 1e-5,
        "raw job loads ordinary weights"
    );
    let protected = home.join("checkpoints").join(&anchor.path_digest);
    let snapshot = ["model.bpk", "ema.bpk", "optimizer.bpk"]
        .map(|name| fs::read(protected.join(name)).unwrap());
    for (name, flags, index) in [
        ("ema", vec!["--ema"], 1),
        (
            "tail",
            vec!["--average-with", &earlier_id, "--average-weights", "1,3"],
            2,
        ),
    ] {
        let (_, bundle) = validated_export(
            home,
            anchor,
            &[
                &["model", "export", "--format", "safetensors"],
                flags.as_slice(),
            ]
            .concat(),
        );
        let bundle = VerifiedBundle::open(bundle).unwrap();
        let proof = bundle.manifest().source.weight_average.as_ref().unwrap();
        assert_eq!(
            proof["variant"]["kind"], name,
            "the bundle identifies its exact weight variant"
        );
        if name == "tail" {
            assert_eq!(
                proof["variant"]["sources"][0]["checkpoint"]["checkpoint_id"], earlier_id,
                "the earlier source is retained"
            );
            assert_eq!(
                proof["variant"]["sources"][1]["weight"], 0.75,
                "normalised coefficient is recorded"
            );
        } else {
            assert_eq!(
                proof["variant"]["source"]["checkpoint_id"],
                anchor.id.to_string(),
                "same-step EMA source"
            );
        }
        let model = bundle.load_model(&Device::flex()).unwrap();
        let expected = oracle_model(home, run, &model, Split::Validation, None);
        assert_eq!(
            plan["jobs"][index]["arm"], name,
            "plan labels the executable weight selection"
        );
        let completed = evaluation_plans::submit(home, &plan, index);
        let actual = validation_metric(home, &completed);
        assert_eq!(
            actual.n_valid_tokens, expected.tokens,
            "same held-out targets"
        );
        assert_eq!(
            actual.raw_coverage.unwrap().sha256,
            expected.raw_coverage,
            "same raw byte coverage"
        );
        assert!(
            (actual.ce_nats - expected.nll / expected.tokens as f64).abs() < 1e-5,
            "proposed evaluation and independent SafeTensors readback score the same variant"
        );
    }
    let after = ["model.bpk", "ema.bpk", "optimizer.bpk"]
        .map(|name| fs::read(protected.join(name)).unwrap());
    assert_eq!(
        after, snapshot,
        "evaluation and export cannot mutate exact native resume state"
    );
}

fn validation_metric(home: &Path, job: &lillm_registry::JobRecord) -> ValidationPayload {
    let metric: Value = attempt_events(home, job, "metrics")
        .into_iter()
        .find(|row| row.kind == EventKind::Validation)
        .unwrap()
        .payload;
    serde_json::from_value(metric).unwrap()
}
