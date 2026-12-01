use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{
    energy::EnergySourceKind,
    units::{Joules, MicroEurosPerKwh, MilliWatts, UnitError},
};

/// A persisted owner approval ID.
pub type ApprovalId = Uuid;
/// A persisted reservation ID.
pub type ReservationId = Uuid;
/// An immutable audit entry ID.
pub type EntryId = Uuid;

/// Conversion from euros to integer micro-euros.
pub const MICRO_EUR_PER_EUR: i64 = 1_000_000;
/// Hard revision-2 project cap, including locked reserve.
pub const PROJECT_CAP_MICRO_EUR: i64 = 15_000_000;
/// Revision-2 initial planned allowance.
pub const PLANNED_MICRO_EUR: i64 = 12_000_000;
/// Revision-2 initially locked reserve.
pub const LOCKED_RESERVE_MICRO_EUR: i64 = 3_000_000;

/// A trusted caller's authenticated owner identity. Authentication is a caller responsibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Owner(String);

impl Owner {
    /// Wraps a nonempty authenticated identity for owner-only operations.
    pub fn new(identity: impl Into<String>) -> Result<Self, LedgerError> {
        let identity = identity.into();
        nonempty(&identity, "owner identity")?;
        Ok(Self(identity))
    }

    /// The identity written to audit history.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Identity responsible for a reservation release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Actor {
    /// Project owner acting through an authenticated control plane.
    Owner(Owner),
    /// Worker or supervisor identity.
    Worker(String),
}

impl Actor {
    pub(super) fn identity(&self) -> &str {
        match self {
            Self::Owner(owner) => owner.as_str(),
            Self::Worker(identity) => identity,
        }
    }

    pub(super) fn role(&self) -> &'static str {
        match self {
            Self::Owner(_) => "owner",
            Self::Worker(_) => "worker",
        }
    }
}

/// The owner's approval for a specific meter or verified bound and tariff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewApproval {
    /// Authorised wall-energy source.
    pub source_kind: EnergySourceKind,
    /// Actual tariff in micro-euros per kWh.
    pub tariff_micro_eur_per_kwh: i64,
    /// Approved whole-system upper power bound in milli-watts, bound mode only.
    pub bound_watts_milli: Option<u64>,
    /// Authenticated project owner who approved this policy.
    pub approved_by: Owner,
    /// Evidence for the tariff, source configuration, attribution and uncertainty.
    pub provenance: Value,
    /// Inclusive start of authorisation.
    pub valid_from: Timestamp,
    /// Exclusive end of authorisation.
    pub valid_until: Timestamp,
    /// Authorises use of unlocked reserve as well as the EUR 12 base allowance.
    pub allow_reserve: bool,
    /// Approval is for a simulation-only database.
    pub is_fixture: bool,
}

/// A recorded electricity approval, including its optional immutable revocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Approval {
    /// Stable approval ID.
    pub id: ApprovalId,
    /// Approved terms.
    pub terms: NewApproval,
    /// Revocation time, if revoked; revoked approvals cannot be used for new work.
    pub revoked_at: Option<Timestamp>,
}

impl Approval {
    /// Returns whether the approval permits work at this time.
    pub fn is_active_at(&self, at: Timestamp) -> bool {
        self.revoked_at.is_none() && (self.terms.valid_from..self.terms.valid_until).contains(&at)
    }
}

/// Recorded owner authorisation required by a conservative wall-power source.
pub type ApprovalRecord = Approval;

/// A job's request to commit a fixed amount before execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReserveRequest {
    /// Unique job ID. Duplicate submissions may not create a second reservation.
    pub job_id: Uuid,
    /// Run ID when assigned.
    pub run_id: Option<Uuid>,
    /// Exact owner approval the worker intends to use.
    pub approval_id: ApprovalId,
    /// Maximum cost held for the job, including shutdown.
    pub max_micro_eur: i64,
    /// Cost held back for safe stop, checkpoint and shutdown.
    pub shutdown_margin_micro_eur: i64,
}

/// A snapshot of a job's reservation. The ledger revalidates it on writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reservation {
    /// Stable ID for charges and release.
    pub id: ReservationId,
    /// Unique owning job.
    pub job_id: Uuid,
    /// Associated run, if known.
    pub run_id: Option<Uuid>,
    /// Time the reservation was committed.
    pub reserved_at: Timestamp,
    /// Maximum cost originally committed.
    pub max_micro_eur: i64,
    /// Amount of the commitment not yet charged.
    pub remaining_micro_eur: i64,
    /// Minimum allowance for a safe shutdown.
    pub shutdown_margin_micro_eur: i64,
    /// Immutable terms and current revocation of the underlying approval.
    pub approval: Approval,
    pub(super) status: ReservationStatus,
    pub(super) last_end_utc: Option<Timestamp>,
    pub(super) baseline_joules: Option<u64>,
    pub(super) finalized: bool,
    pub(super) unbooked_micro_eur: i64,
    pub(super) released_micro_eur: i64,
}

impl Reservation {
    /// Last accounted measurement endpoint, or the reservation start for recovery.
    pub fn reconciliation_start(&self) -> Timestamp {
        self.last_end_utc.unwrap_or(self.reserved_at)
    }

    /// Initial whole-system meter reading if recorded before the job started.
    /// Subsequent cumulative readings are kept in charge provenance.
    pub fn baseline_joules(&self) -> Option<u64> {
        self.baseline_joules
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReservationStatus {
    Held,
    Reconciling,
    Released,
}

/// A whole-system measurement, never GPU board energy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntervalMeasurement {
    /// UTC timestamp corresponding to the initial reading.
    pub start_utc: Timestamp,
    /// UTC timestamp corresponding to the final reading.
    pub end_utc: Timestamp,
    /// Elapsed monotonic time, in milliseconds rounded up. On restart, use a
    /// conservative elapsed bound backed by evidence instead of a prior Instant.
    pub elapsed_ms: u64,
    /// Interval energy, in integer joules. `None` is valid only in bound mode.
    pub energy_joules: Option<u64>,
    /// Whether the energy is estimated rather than measured.
    pub is_estimate: bool,
    /// Meter or bound evidence for the interval.
    pub provenance: Value,
    /// The worker has finished execution and shutdown; no more work may run.
    pub final_interval: bool,
}

/// Result of settling one interval inside a reservation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChargeOutcome {
    /// Charge audit entry ID (unchanged when replaying an identical last interval).
    pub entry_id: EntryId,
    /// Cost actually booked against the reservation.
    pub cost_micro_eur: i64,
    /// Reservation remainder after charging.
    pub remaining_micro_eur: i64,
    /// Project capacity after committed and locked funds.
    pub budget_remaining_micro_eur: i64,
    /// True when part of the interval cost could not be booked.
    pub overshoot: bool,
    /// Energy used to price the interval.
    pub energy_joules: u64,
    /// True for estimates, including every conservative bound.
    pub is_estimate: bool,
}

/// Why a job's verified unspent balance is being released.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReleaseReason {
    /// Job completed normally.
    JobCompleted,
    /// Job failed but shutdown was accounted for.
    JobFailed,
    /// Job was cancelled and stopped safely.
    Cancelled,
    /// Job stopped to preserve its shutdown margin.
    BudgetStopped,
    /// Owner intervention after final accounting. The reason is mandatory.
    OwnerForced {
        /// Owner's rationale for intervening.
        reason: String,
    },
    /// Supervisor settled a previously unaccounted gap.
    Reconciled,
}

impl ReleaseReason {
    pub(super) fn as_str(&self) -> &'static str {
        match self {
            Self::JobCompleted => "job_completed",
            Self::JobFailed => "job_failed",
            Self::Cancelled => "cancelled",
            Self::BudgetStopped => "budget_stopped",
            Self::OwnerForced { .. } => "owner_forced",
            Self::Reconciled => "reconciled",
        }
    }
}

/// Verification and release of the balance remaining after the final charge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReleaseOutcome {
    /// Amount returned to the unheld pool.
    pub released_micro_eur: i64,
    /// False on the original release, true when returning its persisted result.
    pub already_released: bool,
}

/// Owner-reported energy or actual cost not charged through a job reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalAmount {
    /// Energy and tariff to price with the same upward rounding as worker charges.
    Energy {
        /// Interval energy, in integer joules.
        joules: u64,
        /// Actual tariff, in micro-euros per kWh.
        tariff_micro_eur_per_kwh: i64,
    },
    /// Known invoiced or conservatively estimated cost in micro-euros.
    Cost(i64),
}

/// Owner manual entry for measured or estimated project electricity outside a job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalEntry {
    /// Authenticated owner booking the entry.
    pub by: Owner,
    /// UTC start of the activity.
    pub start_utc: Timestamp,
    /// UTC end of the activity.
    pub end_utc: Timestamp,
    /// Elapsed time if known; zero indicates duration was not reported.
    pub elapsed_ms: u64,
    /// Reported energy or cost.
    pub amount: ExternalAmount,
    /// Whether the amount is estimated.
    pub is_estimate: bool,
    /// Evidence and attribution for the amount.
    pub provenance: Value,
}

/// Persisted owner decision increasing the spendable allowance within the cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReserveRelease {
    /// Stable owner-decision ID.
    pub id: Uuid,
    /// Corresponding immutable ledger entry.
    pub entry_id: EntryId,
    /// Amount moved from locked to planned, in micro-euros.
    pub amount_micro_eur: i64,
    /// Owner's rationale.
    pub reason: String,
    /// Owner identity.
    pub by: Owner,
    /// Time the decision was recorded.
    pub released_at: Timestamp,
}

/// Current aggregate project balances, in integer micro-euros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LedgerStatus {
    /// Hard project ceiling.
    pub cap_micro_eur: i64,
    /// Planned allowance, including explicitly released reserve.
    pub planned_micro_eur: i64,
    /// Sum of net booked interval and manual charges.
    pub charged_micro_eur: i64,
    /// Sum of open production reservations and permanent bootstrap holds.
    pub held_micro_eur: i64,
    /// Reserve still locked by the owner.
    pub locked_reserve_micro_eur: i64,
    /// Unheld, unlocked amount within the cap.
    pub budget_remaining_micro_eur: i64,
    /// Number of unresolved production gaps and permanent bootstrap holds.
    pub pending_unreconciled: u64,
    /// Current ledger policy revision.
    pub revision: u32,
    /// Whether migration found inconsistent historical state.
    pub migration_blocked: bool,
    /// Whether this database accounts for simulated electricity only.
    pub is_fixture: bool,
}

/// Cursor pagination over the append-only history in insertion order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Page {
    /// Row sequence to start strictly after, or zero for the beginning.
    pub after: i64,
    /// Maximum entries to return, in `1..=1000`.
    pub limit: u32,
}

impl Default for Page {
    fn default() -> Self {
        Self {
            after: 0,
            limit: 100,
        }
    }
}

/// Reason recorded by an immutable audit entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryReason {
    /// Job commitment before execution.
    Reservation,
    /// Interval charge within a reservation.
    Charge,
    /// Return of unspent reserved funds.
    Release,
    /// Overshoot, uncovered interval, or corrective accounting.
    Correction,
    /// Owner-reported electricity outside a worker job.
    OwnerExternal,
    /// Gap settled after a job stopped reporting.
    Reconcile,
    /// Owner decision to unlock reserve, or force an audited release.
    ReserveRelease,
    /// Audited policy migration.
    Migration,
}

/// Whether an entry is normal, records a gap, or resolves one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconciliationStatus {
    /// No known measurement gap.
    Ok,
    /// Missing data or unbooked electricity requires follow-up.
    Pending,
    /// Recorded during reconciliation.
    Reconciled,
}

/// Immutable record returned by [`super::Ledger::history`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LedgerEntry {
    /// Insertion cursor.
    pub sequence: i64,
    /// Stable ID.
    pub id: EntryId,
    /// Owning job, if any.
    pub job_id: Option<Uuid>,
    /// Owning run, if any.
    pub run_id: Option<Uuid>,
    /// Associated reservation, if any.
    pub reservation_id: Option<ReservationId>,
    /// Source label, including `owner_external` for manual entries.
    pub source_kind: Option<String>,
    /// Start time in UTC.
    pub start_utc: Timestamp,
    /// End time in UTC.
    pub end_utc: Timestamp,
    /// Elapsed milliseconds, or zero for a point event.
    pub elapsed_ms: u64,
    /// Interval energy if measured or estimated.
    pub energy_joules: Option<u64>,
    /// Booked cost, or zero for non-spend events.
    pub cost_micro_eur: i64,
    /// Tariff when energy was priced, in micro-euros per kWh.
    pub tariff_micro_eur_per_kwh: Option<i64>,
    /// Whether interval energy or cost is estimated.
    pub is_estimate: bool,
    /// Whether the estimate is an approved wall-power bound.
    pub is_bound: bool,
    /// Event type.
    pub reason: EntryReason,
    /// Structured evidence and operation details.
    pub provenance: Value,
    /// Whether this entry recorded or settled a gap.
    pub reconciliation_status: ReconciliationStatus,
    /// Whether this entry is simulated.
    pub fixture: bool,
}

/// Errors that prevent authorisation, booking, or release.
#[derive(Debug, thiserror::Error)]
pub enum LedgerError {
    /// Database open or migration failed.
    #[error(transparent)]
    Migration(#[from] crate::migration::MigrationError),
    /// SQLite rejected a read or write.
    #[error(transparent)]
    Sql(#[from] sqlx::Error),
    /// CSV output failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// CSV encoding failed.
    #[error(transparent)]
    Csv(#[from] csv::Error),
    /// Checked electricity arithmetic rejected a quantity.
    #[error(transparent)]
    Unit(#[from] UnitError),
    /// Caller-supplied data is invalid.
    #[error("invalid ledger input: {0}")]
    Invalid(&'static str),
    /// State cannot be preserved under the revised budget.
    #[error("budget migration is blocked by inconsistent historical state")]
    MigrationBlocked,
    /// I/O on a canonical bootstrap, registry or lease path failed.
    #[error("cannot access {path}: {source}")]
    BootstrapIo {
        /// Filesystem path involved in cutover.
        path: std::path::PathBuf,
        /// Underlying filesystem error.
        source: std::io::Error,
    },
    /// A cooperating process already holds the GPU flock.
    #[error("GPU lease is busy; cannot activate production accounting")]
    BootstrapLeaseBusy,
    /// A prior bootstrap run has not been proved stopped.
    #[error("bootstrap-energy.active exists; resolve the managed run before cutover")]
    BootstrapStillActive,
    /// The frozen bootstrap snapshot differs from the original cutover input.
    #[error("bootstrap history differs from the frozen cutover snapshot")]
    BootstrapChanged,
    /// The SQLite database bound to the permanent retirement marker is unavailable.
    #[error("retired bootstrap home requires its original registry.sqlite3")]
    BootstrapRegistryChanged,
    /// A TSV record is torn or violates bootstrap accounting rules.
    #[error("invalid bootstrap history at TSV line {line}")]
    BootstrapInvalid {
        /// First offending line, starting at one.
        line: usize,
    },
    /// The legacy balance does not fit under the current global cap.
    #[error("bootstrap charges and holds exceed the remaining global budget")]
    BootstrapExceedsBudget,
    /// Accounting is not active in the canonical production database.
    #[error("canonical ledger is not active; complete the bootstrap cutover first")]
    BootstrapNotImported,
    /// Persisted state violates the budget invariant.
    #[error("inconsistent ledger balances")]
    CorruptState,
    /// Mixing production and simulation was attempted.
    #[error("cannot mix fixture and production electricity accounting")]
    FixtureIsolation,
    /// Approval is missing, revoked, expired or not yet valid.
    #[error("no active matching electricity approval")]
    NoActiveApproval,
    /// New spending would exceed the available project allowance.
    #[error("insufficient budget")]
    InsufficientBudget,
    /// Spending beyond the base plan was not explicitly approved.
    #[error("reservation exceeds the planned budget without reserve authorisation")]
    ExceedsPlanned,
    /// The requested commitment cannot cover shutdown.
    #[error("reservation is smaller than its shutdown margin")]
    ShutdownMargin,
    /// The job already has a reservation, including released reservations.
    #[error("job already has a reservation: {0}")]
    DuplicateJob(Uuid),
    /// The supplied reservation ID or job has no reservation.
    #[error("reservation not found: {0}")]
    ReservationNotFound(Uuid),
    /// The reservation cannot be charged or released in its current state.
    #[error("reservation is not held and open for this operation")]
    ReservationState,
    /// A previously unaccounted gap prevents new execution.
    #[error("electricity accounting requires reconciliation")]
    PendingReconciliation,
    /// Reconciliation booked what it could and left the balance pending.
    #[error("{0} micro-euros of electricity remain unbooked after reconciliation")]
    OutstandingOvershoot(i64),
    /// Release would give up funds before final accounting.
    #[error("release requires a final accounted interval")]
    FinalChargeRequired,
    /// An owner-only operation was requested by a worker.
    #[error("operation requires the project owner")]
    OwnerRequired,
}

pub(super) fn nonempty(text: &str, field: &'static str) -> Result<(), LedgerError> {
    if text.trim().is_empty() {
        return Err(LedgerError::Invalid(field));
    }
    Ok(())
}

pub(super) fn require_provenance(value: &Value) -> Result<(), LedgerError> {
    let provided = match value {
        Value::String(text) => !text.trim().is_empty(),
        Value::Object(object) => !object.is_empty(),
        Value::Array(evidence) => !evidence.is_empty(),
        _ => false,
    };
    if !provided {
        return Err(LedgerError::Invalid("provenance must contain evidence"));
    }
    Ok(())
}

/// Prices energy using `ceil(joules * tariff_micro_eur_per_kwh / 3_600_000)`.
///
/// The product is widened before dividing so neither large counters nor low
/// tariffs lose precision. One kWh is 3,600,000 J.
pub fn cost_micro_eur(joules: u64, tariff_micro_eur_per_kwh: i64) -> Result<i64, LedgerError> {
    if tariff_micro_eur_per_kwh <= 0 {
        return Err(LedgerError::Invalid("tariff must be positive"));
    }
    Ok(Joules::new(joules)?
        .cost(MicroEurosPerKwh::new(tariff_micro_eur_per_kwh)?)?
        .get())
}

/// Computes `ceil(milliwatts * milliseconds / 1_000_000)` integer joules.
/// This upper bound includes elapsed gaps rather than treating them as zero.
pub fn bound_joules(watts_milli: u64, elapsed_ms: u64) -> Result<u64, LedgerError> {
    Ok(MilliWatts::new(watts_milli)?
        .energy_bound(elapsed_ms)?
        .get())
}
