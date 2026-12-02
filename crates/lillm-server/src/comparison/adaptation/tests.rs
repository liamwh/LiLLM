#![allow(clippy::unwrap_used)]

use std::path::Path;

use jiff::Timestamp;
use lillm_telemetry::events::{RawEvaluationCoverage, RetentionEvidence, StreamId, StreamKind};
use lillm_telemetry::jsonl::{EventClock, JsonlLog};
use lillm_telemetry::ledger::{ValidationBoundary, VerifiedBound};
use serde_json::json;

use super::*;

fn validation(split: &str, phase: RetentionPhase, step: u64, bpb: f64) -> ValidationPayload {
    ValidationPayload {
        optimizer_step: step,
        split: split.into(),
        ce_nats: 2.0,
        perplexity: None,
        bpb: Some(bpb),
        n_valid_tokens: 16,
        raw_bytes: Some(12),
        raw_coverage: Some(RawEvaluationCoverage {
            sha256: Sha256Digest::of(b"frozen bytes").to_string(),
            policy: ByteCoveragePolicy::ScoredNaturalTargetsV1,
        }),
        retention: Some(RetentionEvidence {
            phase,
            text_sum_nll: Some(bpb * (std::f64::consts::LN_2 * 12.0)),
            loop_count: None,
        }),
        training_progress: None,
        exposure: None,
        documents: None,
        coverage_pct: None,
        samples_per_second: None,
    }
}

fn curve(
    dir: &Path,
    origin: Uuid,
    objective: Objective,
    trained_bpb: f64,
    elapsed_ms: u64,
) -> (Manifest, JsonlLog) {
    let run = Uuid::now_v7();
    let attempt = Uuid::now_v7();
    let job = Uuid::now_v7();
    let head = Uuid::now_v7();
    let initial = Uuid::now_v7();
    let stream = StreamId::new(run, attempt, StreamKind::Metrics);
    let path = dir
        .join("runs")
        .join(run.to_string())
        .join("attempts")
        .join(attempt.to_string());
    let (mut log, _) = JsonlLog::open(&path, &stream).unwrap();
    let clock = EventClock::new(Timestamp::now());
    let mut cuts = Vec::new();
    let mut receipts = Vec::new();
    let reservation_id = Uuid::now_v7();
    let mut append = |checkpoint, payload: &ValidationPayload, resources: Option<(u64, u64)>| {
        let (event, event_sha256) = log
            .append_durable_with_digest(EventKind::Validation, payload, &clock)
            .unwrap();
        if let (Some(checkpoint), Some((elapsed, joules))) = (checkpoint, resources) {
            cuts.push(Cut {
                checkpoint,
                attempt,
                sequence: event.sequence,
                step: payload.optimizer_step,
                gap_before: false,
                phase: payload.retention.unwrap().phase,
            });
            receipts.push(ValidationReceipt {
                boundary: ValidationBoundary {
                    sequence: event.sequence,
                    optimizer_step: payload.optimizer_step,
                    event_sha256,
                },
                job_id: job,
                reservation_id,
                charge_entry_id: Some(Uuid::now_v7()),
                elapsed_ms: Some(elapsed),
                bound: Some(VerifiedBound {
                    watts_milli: 20_000,
                    tariff_micro_eur_per_kwh: 400_000,
                    joules,
                    cost_micro_eur: joules as i64,
                }),
            });
        }
        event.sequence
    };
    append(
        Some(initial),
        &validation("validation", RetentionPhase::Unchanged, 0, 3.0),
        Some((5, 1)),
    );
    append(
        None,
        &validation("test", RetentionPhase::Trained, 1, 0.125),
        None,
    );
    append(
        None,
        &validation("train", RetentionPhase::Trained, 1, 0.25),
        None,
    );
    let mut ordinary = validation("validation", RetentionPhase::Trained, 1, 0.5);
    ordinary.retention = None;
    append(None, &ordinary, None);
    let watermark = append(
        Some(head),
        &validation("validation", RetentionPhase::Trained, 1, trained_bpb),
        Some((elapsed_ms, elapsed_ms / 5)),
    );
    (
        Manifest {
            run,
            head,
            objective,
            origin,
            validation: DataIdentity {
                dataset: Sha256Digest::of(b"held-out validation"),
                tokenizer: Sha256Digest::of(b"common tokenizer"),
            },
            loop_count: None,
            cuts,
            boundaries: vec![Boundary {
                attempt,
                watermark,
                job,
                step: 1,
            }],
            receipts: vec![receipts],
        },
        log,
    )
}

#[test]
fn retention_censors_without_using_test_training_or_uncommitted_events() {
    let dir = tempfile::tempdir().unwrap();
    let root = Root::open(dir.path()).unwrap();
    let (manifest, mut log) = curve(dir.path(), Uuid::now_v7(), Objective::Dpo, 2.0, 50);
    let last = manifest.cuts.last().unwrap().sequence;
    log.append_durable_with_digest(
        EventKind::Validation,
        &validation("validation", RetentionPhase::Trained, 2, 0.01),
        &EventClock::new(Timestamp::now()),
    )
    .unwrap();
    let mut bytes_remaining = MAX_TOTAL_BYTES;
    let (_, proof) = read_curve(&root, manifest, 1.0, &mut bytes_remaining).unwrap();
    let proof = serde_json::to_value(proof).unwrap();
    assert_eq!(
        proof["outcome"]["status"], "censored",
        "only pinned original-text validation may satisfy the target"
    );
    assert_eq!(
        proof["outcome"]["last_observed"]["sequence"], last,
        "censoring names the last comparable evaluation"
    );
    assert_eq!(
        proof["observations"][1]["bpb"], 2.0,
        "proof includes the measured BPB rather than a threshold or test score"
    );
    assert_eq!(
        proof["observations"][1]["raw_bytes"], 12,
        "proof carries the exact denominator"
    );
}

fn paired_report(dir: &Path, threshold: f64) -> serde_json::Value {
    let root = Root::open(dir).unwrap();
    let origin = Uuid::now_v7();
    let (baseline, _left_log) = curve(dir, origin, Objective::Dpo, 1.0, 50);
    let (candidate, _right_log) = curve(dir, origin, Objective::Grpo, 1.25, 25);
    let query = ComparisonQuery {
        baseline: baseline.run,
        candidate: candidate.run,
        baseline_head: Some(baseline.head),
        candidate_head: Some(candidate.head),
        threshold_bpb: threshold,
        rule: super::super::MatchRule::Observed,
    };
    let mut bytes_remaining = MAX_TOTAL_BYTES;
    let (baseline, baseline_retention) =
        read_curve(&root, baseline, threshold, &mut bytes_remaining).unwrap();
    let (candidate, candidate_retention) =
        read_curve(&root, candidate, threshold, &mut bytes_remaining).unwrap();
    let sufficient_at_start = shared_start_sufficient(&baseline, &candidate, threshold).unwrap();
    let report = compare_trajectories(baseline, candidate, query)
        .unwrap()
        .with_adaptation(
            AdaptationEvidence {
                shared_start: SharedStart {
                    run_id: Uuid::now_v7(),
                    checkpoint_id: origin,
                    checkpoint_manifest_sha256: Sha256Digest::of(b"common start").to_string(),
                    resources: SharedResources::Unavailable {
                        reason: SharedResourceReason::NoComparableCheckpointCut,
                    },
                },
                retention_validation: [baseline_retention, candidate_retention],
            },
            sufficient_at_start,
        );
    serde_json::to_value(report).unwrap()
}

fn axis<'a>(report: &'a serde_json::Value, resource: &str) -> &'a serde_json::Value {
    report["axes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["resource"] == resource)
        .unwrap()
}

#[test]
fn retention_compares_exact_incremental_receipts_separately_from_the_shared_start() {
    let dir = tempfile::tempdir().unwrap();
    let report = paired_report(dir.path(), 1.5);
    assert_eq!(
        report["adaptation"]["shared_start"]["resources"],
        json!({"status": "unavailable", "reason": "no_comparable_checkpoint_cut"}),
        "upstream resource accounting is not substituted with zero"
    );
    assert_eq!(
        report["adaptation"]["retention_validation"][1]["outcome"]["status"], "sufficient",
        "the candidate met the threshold on its pinned validation cut"
    );
    for (resource, expected) in [
        ("elapsed_ms", 25),
        ("wall_joules", 5),
        ("cost_micro_eur", 5),
    ] {
        let row = axis(&report, resource);
        assert_eq!(
            row["candidate"]["value"].as_f64(),
            Some(f64::from(expected)),
            "use the actual cumulative cut rather than adding the shared source or subtracting startup"
        );
        assert_eq!(
            row["efficiency_gain"], 2.0,
            "the baseline spent twice as much incremental {resource}"
        );
    }
    assert_eq!(
        axis(&report, "valid_tokens")["baseline"]["reason"],
        "missing_resource",
        "DPO targets and GRPO sampled actions are not the same valid-training-token measure"
    );
}

#[test]
fn unchanged_sufficiency_does_not_turn_validation_setup_into_an_adaptation_gain() {
    let dir = tempfile::tempdir().unwrap();
    let report = paired_report(dir.path(), 3.0);
    let proof = &report["adaptation"]["retention_validation"][0];
    assert_eq!(
        proof["outcome"]["first_observed"], proof["observations"][0]["evaluation"],
        "equality at the threshold is proven without updating the shared starting weights"
    );
    let elapsed = axis(&report, "elapsed_ms");
    assert_eq!(
        elapsed["candidate"]["reason"], "already_sufficient_at_shared_start",
        "validation elapsed time is not adaptation work when the source already qualifies"
    );
    assert!(
        elapsed["efficiency_gain"].is_null(),
        "there is no resource-to-quality ratio for already-sufficient weights"
    );
}

#[test]
fn checkpoint_pinned_retention_rejects_test_splits_and_invalid_bpb_arithmetic() {
    let cut = Cut {
        checkpoint: Uuid::now_v7(),
        attempt: Uuid::now_v7(),
        sequence: 4,
        gap_before: false,
        step: 1,
        phase: RetentionPhase::Trained,
    };
    let stream = StreamId::new(Uuid::now_v7(), cut.attempt, StreamKind::Metrics);
    let envelope = |payload| {
        RawEvent::new(
            stream,
            cut.sequence,
            Timestamp::now(),
            0,
            EventKind::Validation,
            serde_json::to_value(payload).unwrap(),
        )
    };
    let event_sha256 = Sha256Digest::of(b"event\n");
    let test = validation("test", cut.phase, cut.step, 1.0);
    assert!(
        read_observation(cut, envelope(test), event_sha256, None).is_err(),
        "even a checkpoint pointer cannot make test BPB eligible"
    );
    let mut dishonest = validation("validation", cut.phase, cut.step, 1.0);
    dishonest.raw_bytes = Some(6);
    assert!(
        read_observation(cut, envelope(dishonest), event_sha256, None).is_err(),
        "an inconsistent raw denominator cannot prove sufficiency"
    );
}
