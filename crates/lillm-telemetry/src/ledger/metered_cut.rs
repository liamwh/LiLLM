//! Settled whole-job energy at a terminal pretraining checkpoint. This is
//! distinct from the in-flight conservative validation receipt.

use sqlx::SqlitePool;
use uuid::Uuid;

use super::LedgerError;
use crate::units::{Joules, MicroEuros};

/// Supervised run energy through the checkpoint's own attempt and shutdown.
/// No board energy, apportioned intervals, estimates or reconciliation enter it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeteredRunCut {
    /// Immutable approval sharing the meter, tariff and attribution policy.
    pub approval_id: Uuid,
    /// Reservation belonging to the checkpoint's terminal attempt.
    pub endpoint_reservation_id: Uuid,
    /// Final charge for the endpoint reservation, after reaping the child.
    pub final_charge_entry_id: Uuid,
    /// Contiguously measured whole-host energy across admitted pretraining attempts.
    pub wall_joules: Joules,
    /// Booked cost across those attempts, including shutdown.
    pub cost_micro_eur: MicroEuros,
}

/// Use the endpoint's durable admission order, not clock order, and include
/// charges for failed attempts before it. Every admitted attempt must have
/// a complete non-fixture measured counter interval through verified shutdown.
/// A later resume cannot alter the earlier cut.
pub async fn terminal_pretrain_wall_cut(
    pool: &SqlitePool,
    run: Uuid,
    endpoint_job: Uuid,
    endpoint_attempt: Uuid,
) -> Result<Option<MeteredRunCut>, LedgerError> {
    #[derive(sqlx::FromRow)]
    struct Cut {
        approval_id: String,
        endpoint_reservation_id: String,
        final_charge_entry_id: String,
        wall_joules: i64,
        cost_micro_eur: i64,
    }
    let cut = sqlx::query_as::<_, Cut>(
        "WITH endpoint AS (
            SELECT r.id, a.seq
            FROM energy_reservations r
            JOIN jobs j ON j.id = r.job_id AND j.run_id = r.run_id
            JOIN energy_entries a ON a.reservation_id = r.id AND a.reason = 'reservation'
            JOIN energy_attempt_times t ON t.reservation_id = r.id AND t.attempt_id = ?3
            WHERE r.run_id = ?1 AND r.job_id = ?2 AND j.kind = 'pretrain'
                AND j.status IN ('completed', 'budget_stopped')
                AND r.release_reason IN ('job_completed', 'budget_stopped')
         ), attempts AS (
            SELECT r.* FROM energy_reservations r
            JOIN jobs j ON j.id = r.job_id AND j.run_id = r.run_id
            JOIN energy_entries a ON a.reservation_id = r.id AND a.reason = 'reservation'
            WHERE r.run_id = ?1 AND j.kind = 'pretrain' AND a.seq <= (SELECT seq FROM endpoint)
         ), spending AS (
            SELECT r.approval_id, e.*,
                lag(json_extract(e.provenance, '$.measurement.end_cumulative_joules'), 1, r.baseline_joules)
                    OVER (PARTITION BY r.id ORDER BY e.seq) AS expected_start_joules
            FROM attempts r JOIN energy_entries e ON e.reservation_id = r.id
            WHERE e.reason = 'charge' OR (e.reason IN ('reconcile', 'correction')
                AND (e.energy_joules IS NOT NULL OR e.cost_micro_eur != 0))
         )
         SELECT min(s.approval_id) AS approval_id, p.id AS endpoint_reservation_id,
             max(CASE WHEN s.reservation_id = p.id AND json_extract(s.provenance, '$.final_interval') = 1
                 THEN s.id END) AS final_charge_entry_id,
             sum(s.energy_joules) AS wall_joules, sum(s.cost_micro_eur) AS cost_micro_eur
         FROM endpoint p CROSS JOIN spending s
         WHERE NOT EXISTS (
            SELECT 1 FROM attempts r
            WHERE r.status != 'released' OR r.finalized != 1 OR r.baseline_joules IS NULL
                OR r.fixture != 0 OR r.release_reason IN ('owner_forced', 'reconciled')
                OR (SELECT count(*) FROM spending f WHERE f.reservation_id = r.id
                    AND json_extract(f.provenance, '$.final_interval') = 1 AND f.end_utc = r.last_end_utc) != 1
         )
         GROUP BY p.id
         HAVING count(DISTINCT s.approval_id) = 1 AND count(*) = count(CASE WHEN
             s.reason = 'charge' AND s.fixture = 0 AND s.source_kind = 'wall_meter_feed'
             AND s.is_estimate = 0 AND s.is_bound = 0 AND s.reconciliation_status = 'ok'
             AND s.energy_joules > 0 AND s.elapsed_ms > 0
             AND s.cost_micro_eur = json_extract(s.provenance, '$.requested_cost_micro_eur')
             AND json_extract(s.provenance, '$.measurement.source_kind') = 'wall_meter_feed'
             AND json_type(s.provenance, '$.measurement.start_cumulative_joules') = 'integer'
             AND json_type(s.provenance, '$.measurement.end_cumulative_joules') = 'integer'
             AND json_extract(s.provenance, '$.measurement.start_cumulative_joules') = s.expected_start_joules
             AND json_extract(s.provenance, '$.measurement.end_cumulative_joules')
                 - json_extract(s.provenance, '$.measurement.start_cumulative_joules') = s.energy_joules
             THEN 1 END)",
    )
    .bind(run.to_string())
    .bind(endpoint_job.to_string())
    .bind(endpoint_attempt.to_string())
    .fetch_optional(pool)
    .await?;
    cut.map(|cut| {
        let uuid = |value: &str| Uuid::parse_str(value).map_err(|_| LedgerError::CorruptState);
        Ok(MeteredRunCut {
            approval_id: uuid(&cut.approval_id)?,
            endpoint_reservation_id: uuid(&cut.endpoint_reservation_id)?,
            final_charge_entry_id: uuid(&cut.final_charge_entry_id)?,
            wall_joules: Joules::new(
                u64::try_from(cut.wall_joules).map_err(|_| LedgerError::CorruptState)?,
            )?,
            cost_micro_eur: MicroEuros::new(cut.cost_micro_eur)?,
        })
    })
    .transpose()
}
