//! Whole-system energy sources and the worker's accounting session.

mod session;
mod sources;

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub use crate::ledger::ApprovalRecord;
pub use session::AccountingSession;
pub use sources::{ConservativeBoundSource, FakeSource, FileFeedSource, UnavailableSource};

/// A whole-system accounting source; GPU board energy is deliberately separate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergySourceKind {
    /// Cumulative reading written by a trusted wall-meter adapter.
    WallMeterFeed,
    /// Whole-system conservative bound approved by the project owner.
    ConservativeBound,
    /// Simulation-only deterministic source.
    FixtureFake,
    /// No usable wall-energy source.
    Unavailable,
}

impl EnergySourceKind {
    /// Stable label used in JSON and ledger records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WallMeterFeed => "wall_meter_feed",
            Self::ConservativeBound => "conservative_bound",
            Self::FixtureFake => "fixture_fake",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Quality of an energy or hardware reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quality {
    /// Observed by supported hardware.
    Measured,
    /// Estimated or simulated, not measured.
    Estimated,
    /// No usable hardware metrics.
    Unavailable,
}

/// Cumulative whole-system reading with UTC provenance and a local monotonic clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnergyReading {
    /// Cumulative integer joules since the meter's own origin.
    pub cumulative_joules: u64,
    /// Local monotonic observation time used for interval accounting.
    pub monotonic: Instant,
    /// UTC timestamp of the reading.
    pub utc: Timestamp,
    /// Whether the reading was measured or estimated.
    pub quality: Quality,
}

/// Health of the wall-energy source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceHealth {
    /// Current reading passed validation.
    Ok,
    /// The adapter did not publish fresh data.
    Stale {
        /// Milliseconds since the adapter's reading.
        age_ms: u64,
    },
    /// The last reading was malformed or its continuity is unknown.
    Invalid {
        /// Explanation suitable for an operator.
        reason: String,
    },
    /// No source is providing a reading.
    Unavailable {
        /// Explanation suitable for an operator.
        reason: String,
    },
}

/// An accounting source error; callers must stop rather than charge fabricated zero.
#[derive(Debug, thiserror::Error)]
pub enum EnergyError {
    /// A reading is too old to permit work.
    #[error("wall reading is stale ({age_ms} ms old)")]
    Stale {
        /// Milliseconds since the reading.
        age_ms: u64,
    },
    /// A malformed or discontinuous reading.
    #[error("invalid electricity reading: {0}")]
    Invalid(String),
    /// No source is providing a reading.
    #[error("electricity source unavailable: {0}")]
    Unavailable(String),
    /// A bound or the configured source could not be verified against the approval.
    #[error("electricity source does not match an active approval")]
    ApprovalRequired,
    /// The meter has not yet advanced far enough to account for an interval.
    #[error("no new positive-energy reading")]
    NoNewReading,
    /// The next step would not fit or could not be safely authorised.
    #[error("budget does not authorise another step")]
    BudgetStopped,
    /// A charge exhausted its commitment before all electricity could be booked.
    #[error("electricity exceeded the reservation and requires reconciliation")]
    Overshoot,
    /// A ledger operation failed.
    #[error(transparent)]
    Ledger(#[from] crate::ledger::LedgerError),
}

/// Validated cumulative whole-system electricity readings.
pub trait EnergySource: Send {
    /// Stable source classification.
    fn kind(&self) -> EnergySourceKind;
    /// Current health without assuming a missing reading is zero.
    fn health(&self) -> SourceHealth;
    /// Returns the current cumulative reading.
    fn read(&self) -> Result<EnergyReading, EnergyError>;
    /// True when the source must only be used with a fixture ledger.
    fn is_fixture(&self) -> bool;
    /// Approval to which an owner-authorised bound is tied, if applicable.
    fn approval_id(&self) -> Option<crate::ledger::ApprovalId> {
        None
    }
    /// Energy across two consecutive observations. Sources with fractional
    /// counters may add a quantisation allowance before pricing the interval.
    fn interval_joules(
        &self,
        start: EnergyReading,
        end: EnergyReading,
    ) -> Result<u64, EnergyError> {
        counter_delta(start, end)
    }
}

fn counter_delta(start: EnergyReading, end: EnergyReading) -> Result<u64, EnergyError> {
    end.cumulative_joules
        .checked_sub(start.cumulative_joules)
        .ok_or_else(|| EnergyError::Invalid("energy counter reset".to_owned()))
}

/// Energy event for canonical JSONL and the derived Parquet export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnergyReferenceEvent {
    /// UTC time of the final reading.
    pub ts: Timestamp,
    /// Monotonic milliseconds since session baseline.
    pub elapsed_ms: u64,
    /// Whole-system source, not GPU board telemetry.
    pub source_kind: EnergySourceKind,
    /// Joules charged for the interval.
    pub interval_joules: u64,
    /// Monotonic interval length in milliseconds.
    pub interval_ms: u64,
    /// Cumulative source reading, in joules.
    pub cumulative_joules: u64,
    /// Booked interval cost, in micro-euros.
    pub cost_micro_eur: i64,
    /// Whether interval energy was estimated.
    pub is_estimate: bool,
    /// Original job reservation, in micro-euros.
    pub reservation_micro_eur: i64,
    /// Job reservation remaining after the charge.
    pub remaining_micro_eur: i64,
    /// Project allowance not held or locked.
    pub budget_remaining_micro_eur: i64,
    /// Measurement or estimate classification.
    pub quality: Quality,
}
