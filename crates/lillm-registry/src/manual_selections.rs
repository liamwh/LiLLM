//! Owner decisions are separate from the queue and have no spending authority.

use jiff::Timestamp;
use lillm_telemetry::ledger::Owner;
use serde::Serialize;
use serde_json::Value;
use sqlx::sqlite::SqliteRow;
use sqlx::types::Json;
use uuid::Uuid;

use crate::db::Column;
use crate::{Db, Page, RegistryError};

/// One immutable owner decision and its pinned validation evidence.
#[derive(Debug, Clone, Serialize)]
pub struct ManualSelectionRecord {
    /// Request identity reused on retry.
    pub id: Uuid,
    /// Exact experiment version.
    pub experiment_id: Uuid,
    /// Authenticated caller identity.
    pub owner: String,
    /// Exact normalised request (selection, pinned heads and explanation).
    pub input_json: Value,
    /// Immutable selection policy and checkpoint-committed validation proof.
    pub evidence_json: Value,
    /// Creation time.
    pub created_at: Timestamp,
}

impl sqlx::FromRow<'_, SqliteRow> for ManualSelectionRecord {
    fn from_row(row: &SqliteRow) -> Result<Self, sqlx::Error> {
        use sqlx::Row as _;
        Ok(Self {
            id: Column::decode(row, "id")?,
            experiment_id: Column::decode(row, "experiment_id")?,
            owner: Column::decode(row, "owner")?,
            input_json: row.try_get::<Json<Value>, _>("input_json")?.0,
            evidence_json: row.try_get::<Json<Value>, _>("evidence_json")?.0,
            created_at: Column::decode(row, "created_at")?,
        })
    }
}

impl ManualSelectionRecord {
    /// Validate a duplicate request without reconstructing the evidence.
    pub fn matches_request(&self, experiment: Uuid, owner: &Owner, input: &Value) -> bool {
        self.experiment_id == experiment
            && self.owner == owner.as_str()
            && self.input_json == *input
    }
}

impl Db {
    /// Load a single owner decision, if present.
    pub async fn manual_selection(
        &self,
        id: Uuid,
    ) -> Result<Option<ManualSelectionRecord>, RegistryError> {
        Ok(
            sqlx::query_as("SELECT * FROM manual_selections WHERE id = ?1")
                .bind(id.encode())
                .fetch_optional(self.pool())
                .await?,
        )
    }

    /// List immutable decisions in time/ID order for one experiment version.
    pub async fn manual_selections(
        &self,
        experiment: Uuid,
        page: Page,
    ) -> Result<Vec<ManualSelectionRecord>, RegistryError> {
        let (limit, offset) = page.bounds()?;
        Ok(sqlx::query_as("SELECT * FROM manual_selections WHERE experiment_id = ?1 ORDER BY created_at, id LIMIT ?2 OFFSET ?3")
            .bind(experiment.encode()).bind(limit).bind(offset).fetch_all(self.pool()).await?)
    }

    /// Append the owner decision, or replay the exact same request. `None`
    /// means the request ID already belongs to a different decision. The
    /// insertion and replay check share the registry's writer transaction.
    pub async fn append_manual_selection(
        &self,
        id: Uuid,
        experiment: Uuid,
        owner: &Owner,
        input: &Value,
        evidence: &Value,
    ) -> Result<Option<ManualSelectionRecord>, RegistryError> {
        let mut tx = self.begin_write().await?;
        let existing: Option<ManualSelectionRecord> =
            sqlx::query_as("SELECT * FROM manual_selections WHERE id = ?1")
                .bind(id.encode())
                .fetch_optional(&mut *tx)
                .await?;
        let row = if let Some(record) = existing {
            record
                .matches_request(experiment, owner, input)
                .then_some(record)
        } else {
            let created_at = Timestamp::now();
            Some(sqlx::query_as("INSERT INTO manual_selections (id, experiment_id, owner, input_json, evidence_json, created_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6) RETURNING *")
                .bind(id.encode()).bind(experiment.encode()).bind(owner.as_str())
                .bind(Json(input)).bind(Json(evidence)).bind(created_at.encode())
                .fetch_one(&mut *tx).await?)
        };
        tx.commit().await?;
        Ok(row)
    }
}
