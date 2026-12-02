use std::io::Read;
use std::path::PathBuf;

use lillm_core::units::OptimizerStep;
use lillm_registry::{CheckpointRecord, Db, JobKind, RunRecord};
use lillm_telemetry::events::{
    ByteCoveragePolicy, EventKind, RawEvent, RetentionPhase, ValidationPayload,
};
use lillm_telemetry::ledger::ValidationReceipt;
use lillm_train::checkpoint::{self, CheckpointKind, Parent, Stage};
use lillm_train::config::{DataIdentity, Sha256Digest};
use lillm_train::matched_quality::{Basis, EvaluationId, Observation, Resources};
use lillm_train::posttrain::StageOptimisation;
use lillm_train::pretrain::StopReason;
use serde::Deserialize;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult};
use crate::files::Root;

use super::wire::{
    AdaptationEvidence, BoundEvidence, Objective, RetentionObservation, RetentionOutcome,
    RetentionTrajectory, RetentionWeights, RunEvidence, SharedResourceReason, SharedResources,
    SharedStart, StreamEvidence,
};
use super::{
    Boundary, ComparisonQuery, ComparisonReport, MAX_TOTAL_BYTES, Trajectory, apply_receipt,
    committed_lineage, committed_receipts, compare_trajectories, comparison_head, comparison_run,
    evidence_conflict, read_metrics_prefix,
};

const MAX_MANIFEST_BYTES: u64 = 16 << 20;

// Read only the provenance relevant to retention. Objective data, test data,
// and mutable run summaries do not participate in this comparison.
#[derive(Deserialize)]
struct Branch {
    parent: Parent,
    base_manifest: Sha256Digest,
    retention: FrozenRetention,
}

#[derive(Deserialize)]
struct FrozenRetention {
    validation: DataIdentity,
}

#[derive(Deserialize)]
struct Recipe {
    #[serde(default)]
    optimisation: StageOptimisation,
}

struct Manifest {
    run: Uuid,
    head: Uuid,
    objective: Objective,
    origin: Uuid,
    validation: DataIdentity,
    loop_count: Option<u32>,
    cuts: Vec<Cut>,
    boundaries: Vec<Boundary>,
    receipts: Vec<Vec<ValidationReceipt>>,
}

#[derive(Clone, Copy)]
struct Cut {
    checkpoint: Uuid,
    attempt: Uuid,
    sequence: u64,
    gap_before: bool,
    step: u64,
    phase: RetentionPhase,
}

pub(super) async fn compare(
    db: &Db,
    root: Root,
    query: ComparisonQuery,
    baseline: RunRecord,
    candidate: RunRecord,
    slot: Option<tokio::sync::OwnedSemaphorePermit>,
) -> ApiResult<ComparisonReport> {
    let left = branch(&baseline)?;
    let right = branch(&candidate)?;
    if left.parent != right.parent || left.base_manifest != right.base_manifest {
        return Err(ApiError::invalid(
            "Adaptation objectives must start from the same verified SFT checkpoint",
        ));
    }
    let source = comparison_run(db, left.parent.run_id).await?;
    let shared = db
        .registry()
        .get_checkpoint(left.parent.checkpoint_id)
        .await?
        .ok_or_else(|| ApiError::missing("Shared starting checkpoint not found"))?;
    if !shared.verified
        || shared.run_id != source.id
        || shared.optimizer_step == 0
        || shared.kind != "final"
        || source.kind != JobKind::Sft
        || shared.path_digest != left.base_manifest.to_string()
        || [&baseline, &candidate].into_iter().any(|run| {
            run.config_digest != source.config_digest
                || run.dataset_id != source.dataset_id
                || run.tokenizer_id != source.tokenizer_id
        })
    {
        return Err(evidence_conflict(
            "Shared start is not a verified terminal checkpoint of the source SFT run",
        ));
    }
    let source_digest = left.base_manifest;
    let baseline = manifest(db, baseline, query.baseline_head, left).await?;
    let candidate = manifest(db, candidate, query.candidate_head, right).await?;
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let mut bytes_remaining = MAX_TOTAL_BYTES;
        let start = verify_shared_start(&root, &source, &shared, source_digest)?;
        if [baseline.validation, candidate.validation]
            .into_iter()
            .any(|data| data.tokenizer != start.metadata.data.tokenizer)
        {
            return Err(evidence_conflict(
                "Retention tokenizer differs from the verified shared checkpoint",
            ));
        }
        let (baseline, baseline_retention) =
            read_curve(&root, baseline, query.threshold_bpb, &mut bytes_remaining)?;
        let (candidate, candidate_retention) =
            read_curve(&root, candidate, query.threshold_bpb, &mut bytes_remaining)?;
        let already_sufficient =
            shared_start_sufficient(&baseline, &candidate, query.threshold_bpb)?;
        let report = compare_trajectories(baseline, candidate, query)?;
        Ok(report.with_adaptation(
            AdaptationEvidence {
                shared_start: SharedStart {
                    run_id: shared.run_id,
                    checkpoint_id: shared.id,
                    checkpoint_manifest_sha256: shared.path_digest,
                    resources: SharedResources::Unavailable {
                        reason: SharedResourceReason::NoComparableCheckpointCut,
                    },
                },
                retention_validation: [baseline_retention, candidate_retention],
            },
            already_sufficient,
        ))
    })
    .await
    .map_err(ApiError::internal)?
}

fn branch(run: &RunRecord) -> ApiResult<Branch> {
    let branch = Branch::deserialize(&run.lineage_json)
        .map_err(|_| evidence_conflict("Adaptation run has no frozen retention lineage"))?;
    if run.base_checkpoint_id != Some(branch.parent.checkpoint_id)
        || run.parent_run_id != Some(branch.parent.run_id)
    {
        return Err(evidence_conflict(
            "Adaptation run disagrees with its registered source checkpoint",
        ));
    }
    Ok(branch)
}

// The registry already verified the full artefact. Recheck the content-addressed
// manifest without loading weights or following paths outside the data root.
fn verify_shared_start(
    root: &Root,
    run: &RunRecord,
    record: &CheckpointRecord,
    digest: Sha256Digest,
) -> ApiResult<checkpoint::Manifest> {
    let invalid = || evidence_conflict("Shared checkpoint manifest failed verification");
    let path = PathBuf::from("checkpoints")
        .join(digest.to_string())
        .join("manifest.json");
    let file = root.file(&path).map_err(|_| invalid())?;
    let mut bytes = Vec::new();
    file.take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(ApiError::internal)?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES || Sha256Digest::of(&bytes) != digest {
        return Err(invalid());
    }
    let manifest: checkpoint::Manifest = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
    let metadata = &manifest.metadata;
    if manifest.checkpoint_id != record.id
        || manifest.architecture_digest != run.config_digest
        || metadata.lineage.run_id != record.run_id
        || metadata.lineage.job_id != record.job_id
        || metadata.stage != Stage::Sft
        || metadata.step.get() != record.optimizer_step
        || !matches!(
            metadata.kind,
            CheckpointKind::Terminal {
                reason: StopReason::StepLimit
            }
        )
    {
        return Err(invalid());
    }
    Ok(manifest)
}

async fn manifest(
    db: &Db,
    run: RunRecord,
    head: Option<Uuid>,
    branch: Branch,
) -> ApiResult<Manifest> {
    let head = comparison_head(&run, head)?;
    let origin = branch.parent.checkpoint_id;
    let recipe: Recipe = toml::from_str(&run.config_toml)
        .map_err(|_| evidence_conflict("Registered adaptation recipe could not be decoded"))?;
    let objective = match run.kind {
        JobKind::Dpo => Objective::Dpo,
        JobKind::Grpo => Objective::Grpo,
        _ => return Err(ApiError::invalid("Unsupported retention objective")),
    };
    let mut cuts: Vec<Cut> = Vec::new();
    let boundaries = committed_lineage(db, run.id, head, Some(origin), |checkpoint, boundary| {
        if cuts.last().is_some_and(|newer| {
            newer.attempt == boundary.attempt && newer.sequence <= boundary.watermark
        }) {
            return Err(evidence_conflict(
                "Retention event is already included by an earlier checkpoint",
            ));
        }
        if let Some(cut) = checkpoint_cut(checkpoint, boundary, origin)? {
            cuts.push(cut);
        } else if checkpoint.kind == "final"
            && let Some(later) = cuts.last_mut()
        {
            // A legacy terminal checkpoint may have no canonical quality cut.
            // Never estimate across it, even when both endpoint receipts exist.
            later.gap_before = true;
        }
        Ok(())
    })
    .await?;
    cuts.reverse();
    if cuts
        .first()
        .is_none_or(|cut| cut.phase != RetentionPhase::Unchanged)
    {
        return Err(unscored(
            "Run has no checkpoint-pinned unchanged retention validation",
        ));
    }
    let receipts = committed_receipts(db, run.id, &boundaries).await?;
    Ok(Manifest {
        run: run.id,
        head,
        objective,
        origin,
        validation: branch.retention.validation,
        loop_count: recipe.optimisation.loop_count,
        cuts,
        boundaries,
        receipts,
    })
}

fn checkpoint_cut(
    checkpoint: &CheckpointRecord,
    boundary: Boundary,
    origin: Uuid,
) -> ApiResult<Option<Cut>> {
    let phase = match (
        checkpoint.kind.as_str(),
        checkpoint.parent_checkpoint_id == Some(origin),
    ) {
        ("initial", true) => Some(RetentionPhase::Unchanged),
        ("periodic", false) => None,
        ("final", false) => Some(RetentionPhase::Trained),
        _ => {
            return Err(evidence_conflict(
                "Adaptation checkpoints do not form a native branch",
            ));
        }
    };
    let Some(value) = checkpoint.metrics_json.get("retention_validation_sequence") else {
        return Ok(None);
    };
    let (Some(phase), Some(sequence)) = (phase, value.as_u64()) else {
        return Err(evidence_conflict(
            "Invalid checkpoint retention validation pointer",
        ));
    };
    if sequence == 0 || sequence > boundary.watermark {
        return Err(evidence_conflict(
            "Retention validation pointer is outside its committed checkpoint prefix",
        ));
    }
    Ok(Some(Cut {
        checkpoint: checkpoint.id,
        attempt: boundary.attempt,
        sequence,
        step: boundary.step,
        gap_before: false,
        phase,
    }))
}

fn read_curve(
    root: &Root,
    manifest: Manifest,
    threshold_bpb: f64,
    bytes_remaining: &mut u64,
) -> ApiResult<(Trajectory, RetentionTrajectory)> {
    let mut observations = Vec::with_capacity(manifest.cuts.len());
    let mut proof = Vec::with_capacity(manifest.cuts.len());
    let mut streams = Vec::with_capacity(manifest.boundaries.len());
    let mut cuts = manifest.cuts.into_iter().peekable();
    let mut raw = None;
    let mut bound_policy = None;
    for (boundary, receipts) in manifest.boundaries.into_iter().zip(manifest.receipts) {
        let mut receipts = receipts.into_iter().peekable();
        let mut used_receipts = Vec::new();
        let mut error = None;
        let prefix_sha256 = read_metrics_prefix(
            root,
            manifest.run,
            boundary,
            bytes_remaining,
            |event, line| {
                if error.is_some() {
                    return;
                }
                let receipt = receipts.next_if(|row| row.boundary.sequence == event.sequence);
                let Some(cut) = cuts.next_if(|cut| {
                    cut.attempt == boundary.attempt && cut.sequence == event.sequence
                }) else {
                    if receipt.is_some() {
                        error = Some(evidence_conflict(
                            "Receipt does not identify a checkpoint-pinned retention evaluation",
                        ));
                    }
                    return;
                };
                let result = (|| {
                    let digest = Sha256Digest::of(line);
                    let (row, coverage) =
                        read_observation(cut, event, digest, manifest.loop_count)?;
                    if raw.is_some_and(|previous| previous != coverage) {
                        return Err(evidence_conflict(
                            "Frozen retention byte coverage changed during this run",
                        ));
                    }
                    raw = Some(coverage);
                    let mut resources = Resources::default();
                    if let Some(receipt) = receipt {
                        used_receipts.push(apply_receipt(
                            boundary,
                            cut.sequence,
                            cut.step,
                            digest,
                            receipt,
                            &mut resources,
                            &mut bound_policy,
                        )?);
                    }
                    observations.push(Observation {
                        id: EvaluationId {
                            attempt_id: cut.attempt,
                            sequence: cut.sequence,
                        },
                        step: OptimizerStep::new(cut.step),
                        bpb: Some(row.bpb),
                        gap_before: cut.gap_before,
                        resources,
                    });
                    proof.push(row);
                    Ok(())
                })();
                if let Err(failure) = result {
                    error = Some(failure);
                }
            },
        )?;
        if let Some(error) = error {
            return Err(error);
        }
        if receipts.next().is_some()
            || cuts
                .peek()
                .is_some_and(|cut| cut.attempt == boundary.attempt)
        {
            return Err(evidence_conflict(
                "Retention evidence does not identify a committed event",
            ));
        }
        streams.push(StreamEvidence {
            attempt_id: boundary.attempt,
            inclusive_watermark: boundary.watermark,
            prefix_sha256,
            validation_receipts: used_receipts,
        });
    }
    let (raw_coverage, raw_bytes) =
        raw.ok_or_else(|| unscored("No exact retention validation BPB"))?;
    let evaluation_policy = evaluation_policy(manifest.validation, manifest.loop_count, raw_bytes);
    let basis = Basis {
        raw_coverage,
        evaluation_policy,
        starting_checkpoint: Some(manifest.origin),
        tokenizer: manifest.validation.tokenizer,
        wall_energy: bound_policy.map(BoundEvidence::energy_policy),
        charged_cost: bound_policy.map(BoundEvidence::cost_policy),
    };
    let evidence = RunEvidence {
        run_id: manifest.run,
        checkpoint_id: manifest.head,
        raw_coverage_sha256: raw_coverage.to_string(),
        evaluation_policy_sha256: evaluation_policy.to_string(),
        tokenizer_sha256: basis.tokenizer.to_string(),
        conservative_bound: bound_policy,
        streams,
    };
    let retention = RetentionTrajectory {
        objective: manifest.objective,
        validation_data_sha256: manifest.validation.dataset.to_string(),
        loop_count: manifest.loop_count,
        outcome: outcome(&proof, threshold_bpb)?,
        observations: proof,
    };
    Ok((
        Trajectory {
            basis,
            evidence,
            observations,
        },
        retention,
    ))
}

fn read_observation(
    cut: Cut,
    event: RawEvent,
    event_digest: Sha256Digest,
    loop_count: Option<u32>,
) -> ApiResult<(RetentionObservation, (Sha256Digest, u64))> {
    if event.kind != EventKind::Validation {
        return Err(evidence_conflict(
            "Checkpoint retention pointer is not a validation event",
        ));
    }
    let payload: ValidationPayload = serde_json::from_value(event.payload)
        .map_err(|_| evidence_conflict("Malformed retention validation event"))?;
    let retention = payload.retention.ok_or_else(|| {
        evidence_conflict(
            "Checkpoint retention pointer is not an original-text retention evaluation",
        )
    })?;
    if payload.split != "validation"
        || payload.optimizer_step != cut.step
        || retention.phase != cut.phase
        || retention.loop_count != loop_count
    {
        return Err(evidence_conflict(
            "Retention evaluation disagrees with its validation checkpoint or recipe",
        ));
    }
    let (Some(bpb), Some(raw_bytes), Some(text_sum_nll), Some(coverage)) = (
        payload.bpb,
        payload.raw_bytes,
        retention.text_sum_nll,
        payload.raw_coverage,
    ) else {
        return Err(unscored(
            "Retention validation lacks its exact raw-byte BPB proof",
        ));
    };
    let ByteCoveragePolicy::ScoredNaturalTargetsV1 = coverage.policy;
    let digest = coverage
        .sha256
        .parse()
        .map_err(|_| evidence_conflict("Invalid retention byte coverage digest"))?;
    // BPB = NLL(raw natural targets) / (ln 2 × scored raw UTF-8 bytes).
    // JSON's decimal to f64 conversion can round either operand by an ULP.
    let expected = text_sum_nll / (std::f64::consts::LN_2 * raw_bytes as f64);
    if raw_bytes == 0
        || bpb < 0.0
        || text_sum_nll < 0.0
        || !bpb.is_finite()
        || !expected.is_finite()
        || (expected - bpb).abs() > 4.0 * f64::EPSILON * expected.max(bpb)
    {
        return Err(evidence_conflict(
            "Retention BPB disagrees with its exact numerator and denominator",
        ));
    }
    Ok((
        RetentionObservation {
            evaluation: EvaluationId {
                attempt_id: cut.attempt,
                sequence: cut.sequence,
            }
            .into(),
            checkpoint_id: cut.checkpoint,
            optimizer_step: cut.step,
            weights: match cut.phase {
                RetentionPhase::Unchanged => RetentionWeights::Unchanged,
                RetentionPhase::Trained => RetentionWeights::Trained,
            },
            event_sha256: event_digest.to_string(),
            bpb,
            text_sum_nll,
            raw_bytes,
        },
        (digest, raw_bytes),
    ))
}

fn evaluation_policy(
    validation: DataIdentity,
    loop_count: Option<u32>,
    raw_bytes: u64,
) -> Sha256Digest {
    Sha256Digest::of(
        format!(
            "original_text_retention_v1:scored_natural_targets_v1:one_batch_one_row:{}:{loop_count:?}:{raw_bytes}",
            validation.dataset,
        )
        .as_bytes(),
    )
}

fn outcome(proof: &[RetentionObservation], threshold: f64) -> ApiResult<RetentionOutcome> {
    if let Some(first) = proof.iter().find(|row| row.bpb <= threshold) {
        return Ok(RetentionOutcome::Sufficient {
            first_observed: first.evaluation,
        });
    }
    let last = proof
        .last()
        .ok_or_else(|| unscored("No exact retention validation BPB"))?;
    Ok(RetentionOutcome::Censored {
        last_observed: last.evaluation,
    })
}

fn shared_start_sufficient(
    baseline: &Trajectory,
    candidate: &Trajectory,
    threshold: f64,
) -> ApiResult<bool> {
    if baseline.basis.evaluation_policy != candidate.basis.evaluation_policy
        || baseline.basis.raw_coverage != candidate.basis.raw_coverage
    {
        return Ok(false);
    }
    let left = baseline.observations.first().and_then(|row| row.bpb);
    let right = candidate.observations.first().and_then(|row| row.bpb);
    if left.map(f64::to_bits) != right.map(f64::to_bits) {
        return Err(evidence_conflict(
            "Unchanged retention evaluations disagree for the same source checkpoint",
        ));
    }
    Ok(left.is_some_and(|bpb| bpb <= threshold))
}

fn unscored(reason: &'static str) -> ApiError {
    ApiError::conflict("comparison_unscored", reason)
}

#[cfg(test)]
mod tests;
