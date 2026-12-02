//! Read-only matched-quality comparisons from checkpoint-committed metrics.

mod adaptation;
pub(crate) mod energy_match;
pub(crate) mod screening;
pub(crate) mod selection;
mod wire;

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use axum::{Json, extract::State};
use lillm_core::units::OptimizerStep;
use lillm_registry::{CheckpointRecord, Db, JobKind, RunRecord};
use lillm_telemetry::events::{
    ByteCoveragePolicy, EventKind, RawEvent, StreamId, StreamKind, ValidationPayload,
};
use lillm_telemetry::jsonl::visit_checkpoint_prefix_hashed;
use lillm_telemetry::ledger::ValidationReceipt;
use lillm_telemetry::units::{Joules, MicroEuros};
use lillm_train::config::{Sha256Digest, TrainConfig};
use lillm_train::matched_quality::{self, Basis, Curve, EvaluationId, Observation, Resources};
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Params};
use crate::files::Root;

use wire::{BoundEvidence, ReceiptEvidence, RunEvidence, StreamEvidence};
pub use wire::{ComparisonQuery, ComparisonReport, MatchRule};

const MAX_CHECKPOINTS: usize = 8192;
const MAX_STREAMS: usize = 64;
const MAX_STREAM_BYTES: u64 = 64 << 20;
const MAX_TOTAL_BYTES: u64 = 128 << 20;
const MAX_OBSERVATIONS: usize = 8192;

#[utoipa::path(get, path = "/experiments/matched-quality", params(ComparisonQuery),
    responses((status = 200, body = ComparisonReport), (status = 400, body = ErrorBody),
        (status = 404, body = ErrorBody), (status = 409, body = ErrorBody),
        (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn matched_quality(
    State(state): State<crate::State>,
    Params(query): Params<ComparisonQuery>,
) -> ApiResult<Json<ComparisonReport>> {
    let slot = state.io.clone().try_acquire_owned().map_err(|_| {
        ApiError::unavailable("comparison_busy", "Too many concurrent storage reads")
    })?;
    compare(&state.db, state.root.clone(), query, Some(slot))
        .await
        .map(Json)
}

/// Shared CLI reader for the same matched-quality contract as the HTTP API.
pub async fn compare_runs(
    db: &Db,
    home: &Path,
    query: ComparisonQuery,
) -> Result<ComparisonReport, crate::AdmissionError> {
    compare(
        db,
        Root::open(home).map_err(ApiError::internal)?,
        query,
        None,
    )
    .await
}

async fn compare(
    db: &Db,
    root: Root,
    query: ComparisonQuery,
    slot: Option<tokio::sync::OwnedSemaphorePermit>,
) -> ApiResult<ComparisonReport> {
    if query.baseline == query.candidate
        || !query.threshold_bpb.is_finite()
        || query.threshold_bpb < 0.0
    {
        return Err(ApiError::invalid(
            "Use distinct runs and a finite nonnegative threshold BPB",
        ));
    }
    let baseline = comparison_run(db, query.baseline).await?;
    let candidate = comparison_run(db, query.candidate).await?;
    let pretrain = match (baseline.kind, candidate.kind) {
        (JobKind::Pretrain, JobKind::Pretrain) => [
            pretrain_manifest(db, baseline, query.baseline_head).await?,
            pretrain_manifest(db, candidate, query.candidate_head).await?,
        ],
        (JobKind::Dpo, JobKind::Grpo) | (JobKind::Grpo, JobKind::Dpo) => {
            return adaptation::compare(db, root, query, baseline, candidate, slot).await;
        }
        _ => {
            return Err(ApiError::invalid(
                "Compare two native pretraining runs or a DPO and GRPO pair from the same SFT checkpoint",
            ));
        }
    };
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let mut bytes_remaining = MAX_TOTAL_BYTES;
        let [baseline, candidate] = pretrain;
        let baseline = read_curve(&root, baseline, &mut bytes_remaining)?;
        let candidate = read_curve(&root, candidate, &mut bytes_remaining)?;
        compare_trajectories(baseline, candidate, query)
    })
    .await
    .map_err(ApiError::internal)?
}

fn compare_trajectories(
    baseline: Trajectory,
    candidate: Trajectory,
    query: ComparisonQuery,
) -> ApiResult<ComparisonReport> {
    let result = matched_quality::compare(
        baseline.curve(),
        candidate.curve(),
        query.threshold_bpb,
        query.rule.into(),
    )
    .map_err(|_| {
        evidence_conflict("Validation observations are not a valid cumulative trajectory")
    })?;
    Ok(ComparisonReport::new(
        result,
        query.rule,
        [baseline.evidence, candidate.evidence],
    ))
}

struct Manifest {
    run: Uuid,
    head: Uuid,
    tokenizer: Sha256Digest,
    validation_interval: u64,
    boundaries: Vec<Boundary>,
    receipts: Vec<Vec<ValidationReceipt>>,
}

#[derive(Clone, Copy)]
struct Boundary {
    attempt: Uuid,
    watermark: u64,
    job: Uuid,
    step: u64,
}

async fn comparison_run(db: &Db, id: Uuid) -> ApiResult<RunRecord> {
    db.registry()
        .get_run(id)
        .await?
        .ok_or_else(|| ApiError::missing("Comparison run not found"))
}

async fn manifest(db: &Db, id: Uuid, head: Option<Uuid>) -> ApiResult<Manifest> {
    pretrain_manifest(db, comparison_run(db, id).await?, head).await
}

async fn pretrain_manifest(db: &Db, run: RunRecord, head: Option<Uuid>) -> ApiResult<Manifest> {
    if run.kind != JobKind::Pretrain
        || run.parent_run_id.is_some()
        || run.base_checkpoint_id.is_some()
    {
        return Err(ApiError::invalid(
            "This comparison requires native pretraining runs with no parent checkpoint",
        ));
    }
    let recipe: TrainConfig = toml::from_str(&run.config_toml)
        .map_err(|_| evidence_conflict("Registered training recipe could not be decoded"))?;
    let validation = recipe
        .validation
        .ok_or_else(|| evidence_conflict("Run has no frozen validation recipe"))?;
    let head = comparison_head(&run, head)?;
    let boundaries = committed_lineage(db, run.id, head, None, |_, _| Ok(())).await?;
    let receipts = committed_receipts(db, run.id, &boundaries).await?;
    Ok(Manifest {
        run: run.id,
        head,
        tokenizer: validation.data.tokenizer,
        validation_interval: validation.every_steps.get(),
        boundaries,
        receipts,
    })
}

fn comparison_head(run: &RunRecord, requested: Option<Uuid>) -> ApiResult<Uuid> {
    requested
        .or(run.last_checkpoint_id)
        .ok_or_else(|| evidence_conflict("Run has no verified checkpoint"))
}

// Walk only the pinned surviving lineage. Superseded attempts may contribute
// to supervisor receipts, but their observations cannot contribute quality.
async fn committed_lineage(
    db: &Db,
    run: Uuid,
    head: Uuid,
    origin: Option<Uuid>,
    mut visit: impl FnMut(&CheckpointRecord, Boundary) -> ApiResult<()>,
) -> ApiResult<Vec<Boundary>> {
    let registry = db.registry();
    let mut current = Some(head);
    let mut boundaries: Vec<Boundary> = Vec::new();
    let mut seen = HashSet::new();
    let mut seen_attempts = HashSet::new();
    let mut previous: Option<Boundary> = None;
    while current != origin {
        let id = current.ok_or_else(|| {
            evidence_conflict("Comparison lineage does not reach the declared starting checkpoint")
        })?;
        if seen.len() == MAX_CHECKPOINTS {
            return Err(ApiError::invalid(
                "Comparison checkpoint lineage exceeds its read limit",
            ));
        }
        if !seen.insert(id) {
            return Err(evidence_conflict("Checkpoint lineage contains a cycle"));
        }
        let checkpoint = registry
            .get_checkpoint(id)
            .await?
            .ok_or_else(|| ApiError::missing("Comparison checkpoint not found"))?;
        let boundary = boundary(&checkpoint)?;
        if checkpoint.run_id != run
            || !checkpoint.verified
            || previous.is_some_and(|last| {
                boundary.step > last.step
                    || (last.attempt == boundary.attempt
                        && (boundary.job != last.job || boundary.watermark > last.watermark))
            })
        {
            return Err(evidence_conflict(
                "Checkpoint is not verified for this surviving run lineage",
            ));
        }
        if previous.is_none_or(|last| last.attempt != boundary.attempt) {
            if boundaries.len() == MAX_STREAMS {
                return Err(ApiError::invalid(
                    "Comparison attempt count exceeds its read limit",
                ));
            }
            if !seen_attempts.insert(checkpoint.attempt_id) {
                return Err(evidence_conflict(
                    "Checkpoint lineage repeats an attempt after a resume",
                ));
            }
            boundaries.push(boundary);
        }
        visit(&checkpoint, boundary)?;
        previous = Some(boundary);
        current = checkpoint.parent_checkpoint_id;
    }
    if previous.is_none_or(|first| first.step != 0) {
        return Err(evidence_conflict(
            "Comparison lineage has no verified starting checkpoint",
        ));
    }
    boundaries.reverse();
    Ok(boundaries)
}

async fn committed_receipts(
    db: &Db,
    run: Uuid,
    boundaries: &[Boundary],
) -> ApiResult<Vec<Vec<ValidationReceipt>>> {
    let mut remaining = MAX_OBSERVATIONS;
    let mut receipts = Vec::with_capacity(boundaries.len());
    for boundary in boundaries {
        let rows = db
            .validation_receipts(
                run,
                boundary.attempt,
                boundary.watermark,
                (remaining + 1) as u32,
            )
            .await
            .map_err(ApiError::internal)?;
        remaining = remaining.checked_sub(rows.len()).ok_or_else(|| {
            ApiError::invalid("Comparison resource receipts exceed the read limit")
        })?;
        receipts.push(rows);
    }
    Ok(receipts)
}

fn boundary(checkpoint: &CheckpointRecord) -> ApiResult<Boundary> {
    let watermark = checkpoint
        .metrics_json
        .get("metrics_sequence")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| evidence_conflict("Checkpoint has no committed metric sequence"))?;
    Ok(Boundary {
        attempt: checkpoint.attempt_id,
        job: checkpoint.job_id,
        watermark,
        step: checkpoint.optimizer_step,
    })
}

fn evidence_conflict(message: &'static str) -> ApiError {
    ApiError::conflict("comparison_evidence", message)
}

struct Trajectory {
    basis: Basis,
    evidence: RunEvidence,
    observations: Vec<Observation>,
}

impl Trajectory {
    fn curve(&self) -> Curve<'_> {
        Curve {
            run_id: self.evidence.run_id,
            basis: self.basis,
            observations: &self.observations,
        }
    }
}

fn read_metrics_prefix(
    root: &Root,
    run: Uuid,
    boundary: Boundary,
    bytes_remaining: &mut u64,
    visit: impl FnMut(RawEvent, &[u8]),
) -> ApiResult<String> {
    let stream = StreamId::new(run, boundary.attempt, StreamKind::Metrics);
    let path = PathBuf::from("runs")
        .join(run.to_string())
        .join("attempts")
        .join(boundary.attempt.to_string())
        .join(stream.stream.file_name());
    let file = root.file(&path).map_err(|_| {
        evidence_conflict("Committed metrics stream is missing or not a regular file")
    })?;
    let length = file.metadata().map_err(ApiError::internal)?.len();
    let cap = (*bytes_remaining).min(MAX_STREAM_BYTES);
    if length > cap {
        return Err(ApiError::invalid(
            "Comparison metrics exceed the read byte limit",
        ));
    }
    *bytes_remaining -= length;
    let digest =
        visit_checkpoint_prefix_hashed(file, &path, stream, boundary.watermark, length, visit)
            .map_err(|_| evidence_conflict("Checkpoint metric prefix failed integrity checks"))?;
    Ok(Sha256Digest::from(digest).to_string())
}

fn read_curve(root: &Root, manifest: Manifest, bytes_remaining: &mut u64) -> ApiResult<Trajectory> {
    let mut observations = Vec::new();
    let mut sources = Vec::with_capacity(manifest.boundaries.len());
    let mut raw = None;
    let mut previous_step = 0;
    let mut bound_policy = None;
    for (boundary, receipts) in manifest.boundaries.into_iter().zip(manifest.receipts) {
        let mut receipts = receipts.into_iter().peekable();
        let mut used_receipts = Vec::new();
        let mut payload_error = None;
        let digest = read_metrics_prefix(
            root,
            manifest.run,
            boundary,
            bytes_remaining,
            |event, line| {
                if payload_error.is_some() {
                    return;
                }
                let receipt = receipts.next_if(|row| row.boundary.sequence == event.sequence);
                if event.kind != EventKind::Validation {
                    if receipt.is_some() {
                        payload_error = Some(evidence_conflict(
                            "Resource receipt does not identify a validation record",
                        ));
                    }
                    return;
                }
                let result = (|| {
                    let payload: ValidationPayload = serde_json::from_value(event.payload)
                        .map_err(|_| evidence_conflict("Malformed validation record"))?;
                    if payload.split != "validation" || payload.retention.is_some() {
                        if receipt.is_some() {
                            return Err(evidence_conflict(
                                "Resource receipt is not for held-out validation",
                            ));
                        }
                        return Ok(());
                    }
                    let step = payload.optimizer_step;
                    if step > boundary.step || step < previous_step {
                        return Err(evidence_conflict(
                            "Validation step is outside its committed checkpoint lineage",
                        ));
                    }
                    if observations.len() == MAX_OBSERVATIONS {
                        return Err(ApiError::invalid(
                            "Comparison validation observations exceed the read limit",
                        ));
                    }
                    let bpb = match payload.raw_coverage {
                        Some(coverage) => {
                            let key: Sha256Digest = coverage.sha256.parse().map_err(|_| {
                                evidence_conflict("Invalid validation byte coverage digest")
                            })?;
                            let policy = match coverage.policy {
                                ByteCoveragePolicy::ScoredNaturalTargetsV1 => {
                                    Sha256Digest::of(b"scored_natural_targets_v1")
                                }
                            };
                            let evidence = (key, policy);
                            if raw.is_some_and(|earlier| earlier != evidence) {
                                return Err(evidence_conflict(
                                    "Frozen validation coverage changed during this run",
                                ));
                            }
                            raw = Some(evidence);
                            payload.bpb
                        }
                        None => None,
                    };
                    let mut resources = Resources::default();
                    if let Some(progress) = payload.training_progress {
                        resources.valid_tokens = Some(progress.valid_tokens.into());
                        resources.model_flops = Some(progress.estimated_model_flops);
                    }
                    if let Some(receipt) = receipt {
                        let evidence = apply_receipt(
                            boundary,
                            event.sequence,
                            step,
                            Sha256Digest::of(line),
                            receipt,
                            &mut resources,
                            &mut bound_policy,
                        )?;
                        used_receipts.push(evidence);
                    }
                    let interval = manifest.validation_interval;
                    let gap_before =
                        step > previous_step && (step - 1) / interval > previous_step / interval;
                    observations.push(Observation {
                        id: EvaluationId {
                            attempt_id: boundary.attempt,
                            sequence: event.sequence,
                        },
                        step: OptimizerStep::new(step),
                        bpb,
                        gap_before,
                        resources,
                    });
                    previous_step = step;
                    Ok(())
                })();
                if let Err(error) = result {
                    payload_error = Some(error);
                }
            },
        )?;
        if let Some(error) = payload_error {
            return Err(error);
        }
        if receipts.next().is_some() {
            return Err(evidence_conflict(
                "Resource receipt does not identify a committed event",
            ));
        }
        sources.push(StreamEvidence {
            attempt_id: boundary.attempt,
            inclusive_watermark: boundary.watermark,
            prefix_sha256: digest,
            validation_receipts: used_receipts,
        });
    }
    let (raw_coverage, evaluation_policy) = raw.ok_or_else(|| {
        ApiError::conflict(
            "comparison_unscored",
            "Run has no validation observation with verified raw byte coverage",
        )
    })?;
    let basis = Basis {
        raw_coverage,
        evaluation_policy,
        starting_checkpoint: None,
        tokenizer: manifest.tokenizer,
        wall_energy: bound_policy.map(BoundEvidence::energy_policy),
        charged_cost: bound_policy.map(BoundEvidence::cost_policy),
    };
    let evidence = RunEvidence {
        run_id: manifest.run,
        checkpoint_id: manifest.head,
        raw_coverage_sha256: raw_coverage.to_string(),
        evaluation_policy_sha256: evaluation_policy.to_string(),
        tokenizer_sha256: manifest.tokenizer.to_string(),
        conservative_bound: bound_policy,
        streams: sources,
    };
    Ok(Trajectory {
        basis,
        evidence,
        observations,
    })
}

fn apply_receipt(
    boundary: Boundary,
    sequence: u64,
    step: u64,
    digest: Sha256Digest,
    receipt: ValidationReceipt,
    resources: &mut Resources,
    bound_policy: &mut Option<BoundEvidence>,
) -> ApiResult<ReceiptEvidence> {
    if receipt.boundary.sequence != sequence
        || receipt.job_id != boundary.job
        || receipt.boundary.optimizer_step != step
        || Sha256Digest::from(receipt.boundary.event_sha256) != digest
    {
        return Err(evidence_conflict(
            "Resource receipt does not match the committed validation bytes",
        ));
    }
    resources.elapsed_ms = receipt.elapsed_ms;
    if let Some(bound) = receipt.bound {
        let policy = BoundEvidence::new(bound);
        if bound_policy.is_some_and(|earlier| earlier != policy) {
            return Err(evidence_conflict(
                "Cumulative conservative resource policy changed",
            ));
        }
        *bound_policy = Some(policy);
        resources.wall_joules = Some(Joules::new(bound.joules).map_err(ApiError::internal)?);
        resources.cost_micro_eur =
            Some(MicroEuros::new(bound.cost_micro_eur).map_err(ApiError::internal)?);
    }
    Ok(ReceiptEvidence {
        sequence,
        optimizer_step: step,
        event_sha256: digest.to_string(),
        reservation_id: receipt.reservation_id,
        charge_entry_id: receipt.charge_entry_id,
        active_elapsed_ms: receipt.elapsed_ms,
        conservative_wall_joules: receipt.bound.map(|bound| bound.joules),
        conservative_cost_micro_eur: receipt.bound.map(|bound| bound.cost_micro_eur),
    })
}

#[cfg(test)]
mod tests {
    use lillm_telemetry::ledger::ValidationBoundary;
    use sha2::{Digest, Sha256};

    use super::*;

    #[test]
    fn receipt_cannot_be_applied_to_reformatted_event_or_different_step() {
        let line = b"{\"optimizer_step\":17}\n";
        let boundary = Boundary {
            attempt: Uuid::now_v7(),
            watermark: 9,
            job: Uuid::now_v7(),
            step: 17,
        };
        let receipt = ValidationReceipt {
            boundary: ValidationBoundary {
                sequence: 9,
                optimizer_step: 17,
                event_sha256: Sha256::digest(line).into(),
            },
            job_id: boundary.job,
            reservation_id: Uuid::now_v7(),
            charge_entry_id: None,
            elapsed_ms: Some(5),
            bound: None,
        };
        let mut resources = Resources::default();
        let mut policy = None;
        assert!(
            apply_receipt(
                boundary,
                9,
                17,
                Sha256Digest::of(b"{\"optimizer_step\": 17}\n"),
                receipt,
                &mut resources,
                &mut policy,
            )
            .is_err(),
            "an equivalent JSON value with different bytes cannot borrow a receipt"
        );
        assert!(
            apply_receipt(
                boundary,
                9,
                16,
                Sha256Digest::of(line),
                receipt,
                &mut resources,
                &mut policy
            )
            .is_err(),
            "a receipt is not transferable to a different step"
        );
        assert_eq!(
            resources.elapsed_ms, None,
            "invalid receipts attach no resources"
        );
        assert!(
            apply_receipt(
                boundary,
                9,
                17,
                Sha256Digest::of(line),
                receipt,
                &mut resources,
                &mut policy
            )
            .is_ok(),
            "the exact committed bytes accept their own receipt"
        );
        assert_eq!(
            resources.elapsed_ms,
            Some(5),
            "an exact receipt supplies time"
        );
        assert_eq!(
            resources.wall_joules, None,
            "elapsed time cannot imply wall energy"
        );
    }
}
