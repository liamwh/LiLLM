use serde::Deserialize;
use sqlx::{Sqlite, Transaction};
use uuid::Uuid;

use super::{LedgerError, ReserveRequest};

#[derive(sqlx::FromRow)]
struct ScreenedRun {
    run_id: String,
    experiment_id: String,
    config_digest: String,
    config_toml: String,
    dataset_id: String,
    tokenizer_id: String,
    seed: String,
    config_json: String,
    allocated_cost_micro_eur: i64,
}

#[derive(Deserialize)]
struct Plan {
    candidates: Vec<Candidate>,
}

#[derive(Deserialize)]
struct Candidate {
    model_config_digest: String,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    seed: String,
    recipe_toml: Option<String>,
    cost_cap_micro_eur: i64,
}

/// Restrict an already authorised reservation to its frozen experiment allocation.
/// The identity, history and subsequent hold insertion share the writer lock.
pub(super) async fn admit(
    tx: &mut Transaction<'_, Sqlite>,
    request: &ReserveRequest,
) -> Result<Option<Uuid>, LedgerError> {
    // Standalone ledgers are supported. Check the registry migration in this
    // transaction rather than caching whether it was installed at ledger open.
    let has_registry: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM schema_migrations WHERE version = 1001 AND namespace = 'registry')",
    )
    .fetch_one(&mut **tx)
    .await?;
    if !has_registry {
        return Ok(None);
    }

    let run: Option<ScreenedRun> = sqlx::query_as(
        "SELECT r.id AS run_id, e.id AS experiment_id, r.config_digest, r.config_toml,
                r.dataset_id, r.tokenizer_id, r.seed, e.config_json, e.allocated_cost_micro_eur
         FROM jobs j JOIN runs r ON r.id = j.run_id JOIN experiments e ON e.id = r.experiment_id
         WHERE j.id = ?1 AND j.kind = 'pretrain' AND r.kind = 'pretrain'
            AND (json_type(e.config_json, '$.screening') <> 'null'
                 OR json_type(e.config_json, '$.protocol') <> 'null')",
    )
    .bind(request.job_id.to_string())
    .fetch_optional(&mut **tx)
    .await?;
    let Some(run) = run else {
        return Ok(None);
    };
    let run_id = run.run_id.parse().map_err(|_| LedgerError::CorruptState)?;
    let dataset = run
        .dataset_id
        .parse::<Uuid>()
        .map_err(|_| LedgerError::CorruptState)?;
    let tokenizer = run
        .tokenizer_id
        .parse::<Uuid>()
        .map_err(|_| LedgerError::CorruptState)?;
    let seed: u64 = run.seed.parse().map_err(|_| LedgerError::CorruptState)?;
    let plan: Plan = serde_json::from_str(&run.config_json)
        .map_err(|_| LedgerError::Invalid("invalid frozen screening candidates"))?;
    let mut matched = plan.candidates.iter().filter(|candidate| {
        candidate.model_config_digest == run.config_digest
            && candidate.dataset_id == dataset
            && candidate.tokenizer_id == tokenizer
            && candidate.seed.parse::<u64>() == Ok(seed)
            && candidate
                .recipe_toml
                .as_ref()
                .is_none_or(|recipe| recipe == &run.config_toml)
    });
    let candidate =
        matched
            .next()
            .filter(|_| matched.next().is_none())
            .ok_or(LedgerError::Invalid(
                "screened pretrain run must match exactly one frozen candidate",
            ))?;
    let requested = i128::from(request.max_micro_eur);
    let mut candidate_left = i128::from(candidate.cost_cap_micro_eur) - requested;
    let mut experiment_left = i128::from(run.allocated_cost_micro_eur) - requested;
    if candidate_left < 0 || experiment_left < 0 {
        return Err(LedgerError::InsufficientBudget);
    }

    // Join each reservation back to its durable job and run, not to the run ID
    // copied into its audit rows. Multiple jobs or runs can share one candidate.
    // The registry stores UUIDs and the full u64 seed as canonical text.
    let usage: Vec<(bool, i64, i64, i64)> = sqlx::query_as(
        "SELECT (j.kind = 'pretrain' AND r.kind = 'pretrain' AND r.config_digest = ?2
                 AND r.dataset_id = ?3 AND r.tokenizer_id = ?4 AND r.seed = ?5
                 AND (?6 IS NULL OR r.config_toml = ?6)),
                er.remaining_micro_eur, er.unbooked_micro_eur,
                (SELECT coalesce(sum(e.cost_micro_eur), 0) FROM energy_entries e
                 WHERE e.reservation_id = er.id AND e.reason IN ('charge', 'reconcile', 'correction'))
         FROM runs r JOIN jobs j ON j.run_id = r.id JOIN energy_reservations er ON er.job_id = j.id
         WHERE r.experiment_id = ?1",
    )
    .bind(&run.experiment_id)
    .bind(&run.config_digest)
    .bind(&run.dataset_id)
    .bind(&run.tokenizer_id)
    .bind(&run.seed)
    .bind(candidate.recipe_toml.as_deref())
    .fetch_all(&mut **tx)
    .await?;
    for (same_candidate, remaining, debt, booked) in usage {
        // Released rows have no remaining hold or debt. Booking and settling
        // convert held funds or debt to charges without charging either twice.
        let committed = i128::from(booked) + i128::from(remaining) + i128::from(debt);
        experiment_left -= committed;
        if same_candidate {
            candidate_left -= committed;
        }
        if candidate_left < 0 || experiment_left < 0 {
            return Err(LedgerError::InsufficientBudget);
        }
    }
    Ok(Some(run_id))
}
