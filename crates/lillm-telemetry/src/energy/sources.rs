use std::{
    cell::Cell,
    fs::File,
    io::{ErrorKind, Read},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use jiff::{SignedDuration, Timestamp};
use serde::Deserialize;

use super::{
    ApprovalRecord, EnergyError, EnergyReading, EnergySource, EnergySourceKind, Quality,
    SourceHealth,
};
use crate::ledger::ApprovalId;

fn health(read: Result<EnergyReading, EnergyError>) -> SourceHealth {
    match read {
        Ok(_) => SourceHealth::Ok,
        Err(EnergyError::Stale { age_ms }) => SourceHealth::Stale { age_ms },
        Err(EnergyError::Unavailable(reason)) => SourceHealth::Unavailable { reason },
        Err(error) => SourceHealth::Invalid {
            reason: error.to_string(),
        },
    }
}

fn range_error() -> EnergyError {
    EnergyError::Invalid("energy clock or counter out of range".to_owned())
}

/// A manually advanced fixture clock. Reading it never advances simulated time.
/// Clones share the clock and can be used to drive an active fixture session.
#[derive(Clone)]
pub struct FakeSource {
    joules_per_second: u64,
    instant: Instant,
    utc: Timestamp,
    elapsed: Arc<Mutex<Duration>>,
}

impl FakeSource {
    /// Starts a deterministic clock at zero elapsed time and zero joules.
    pub fn new(joules_per_second: u64) -> Result<Self, EnergyError> {
        Self::with_origin(joules_per_second, Instant::now(), Timestamp::now())
    }

    /// Starts the clock at explicit origins for reproducible timestamps.
    pub fn with_origin(
        joules_per_second: u64,
        instant: Instant,
        utc: Timestamp,
    ) -> Result<Self, EnergyError> {
        if joules_per_second == 0 {
            return Err(EnergyError::Invalid(
                "fixture wattage must be positive".to_owned(),
            ));
        }
        Ok(Self {
            joules_per_second,
            instant,
            utc,
            elapsed: Arc::new(Mutex::new(Duration::ZERO)),
        })
    }

    /// Advances simulated elapsed time without sleeping or measuring hardware.
    pub fn advance(&self, elapsed: Duration) -> Result<(), EnergyError> {
        let mut clock = self.elapsed.lock().map_err(|_| range_error())?;
        *clock = clock.checked_add(elapsed).ok_or_else(range_error)?;
        Ok(())
    }
}

impl EnergySource for FakeSource {
    fn kind(&self) -> EnergySourceKind {
        EnergySourceKind::FixtureFake
    }
    fn is_fixture(&self) -> bool {
        true
    }
    fn health(&self) -> SourceHealth {
        health(self.read())
    }

    fn read(&self) -> Result<EnergyReading, EnergyError> {
        let elapsed = *self.elapsed.lock().map_err(|_| range_error())?;
        let joules = u128::from(self.joules_per_second)
            .checked_mul(elapsed.as_nanos())
            .ok_or_else(range_error)?
            / 1_000_000_000;
        Ok(EnergyReading {
            cumulative_joules: u64::try_from(joules).map_err(|_| range_error())?,
            monotonic: self.instant.checked_add(elapsed).ok_or_else(range_error)?,
            utc: add_duration(self.utc, elapsed)?,
            quality: Quality::Estimated,
        })
    }
}

fn add_duration(utc: Timestamp, elapsed: Duration) -> Result<Timestamp, EnergyError> {
    let offset = SignedDuration::try_from(elapsed).map_err(|_| range_error())?;
    utc.checked_add(offset).map_err(|_| range_error())
}

/// The local JSON interface to a trusted wall-meter adapter.
///
/// The adapter should atomically replace one small UTF-8 JSON file per reading.
/// The caller must establish sensor identity, accuracy and attribution outside
/// this decoder. A confirmed reset invalidates this source until reopened.
pub struct FileFeedSource {
    path: PathBuf,
    max_age: Duration,
    last: Cell<Option<FeedReading>>,
    discontinuous: Cell<bool>,
}

impl FileFeedSource {
    /// Configures the file and local maximum age. Optional `max_age_ms` in the
    /// feed can make the local freshness policy stricter, never more lenient.
    pub fn new(path: impl Into<PathBuf>, max_age: Duration) -> Result<Self, EnergyError> {
        if max_age.is_zero() {
            return Err(EnergyError::Invalid(
                "meter age limit must be positive".to_owned(),
            ));
        }
        Ok(Self {
            path: path.into(),
            max_age,
            last: Cell::new(None),
            discontinuous: Cell::new(false),
        })
    }

    #[cfg(test)]
    fn read_at(
        &self,
        utc_now: Timestamp,
        monotonic_now: Instant,
    ) -> Result<EnergyReading, EnergyError> {
        self.read_with_clock(|| (utc_now, monotonic_now))
    }

    fn read_with_clock(
        &self,
        now: impl FnOnce() -> (Timestamp, Instant),
    ) -> Result<EnergyReading, EnergyError> {
        const MAX_FEED_BYTES: u64 = 16 * 1024;
        if self.discontinuous.get() {
            return Err(EnergyError::Invalid(
                "meter continuity lost; reopen after reconciliation".to_owned(),
            ));
        }
        let file = File::open(&self.path).map_err(|error| {
            let description = format!("{}: {error}", self.path.display());
            if error.kind() == ErrorKind::NotFound {
                EnergyError::Unavailable(description)
            } else {
                EnergyError::Invalid(description)
            }
        })?;
        let mut bytes = Vec::new();
        file.take(MAX_FEED_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| {
                EnergyError::Unavailable(format!("{}: {error}", self.path.display()))
            })?;
        if bytes.len() as u64 > MAX_FEED_BYTES {
            return Err(EnergyError::Invalid("meter JSON exceeds 16 KiB".to_owned()));
        }
        let raw: FeedDocument = serde_json::from_slice(&bytes)
            .map_err(|error| EnergyError::Invalid(format!("invalid meter JSON: {error}")))?;
        // Timestamp reception after decoding. The trusted adapter may have
        // atomically replaced the file since this call began.
        let (utc_now, monotonic_now) = now();
        let age_ns = utc_now.as_nanosecond() - raw.timestamp.as_nanosecond();
        if age_ns < 0 {
            return Err(EnergyError::Invalid(
                "meter timestamp is in the future".to_owned(),
            ));
        }
        let max_age = match raw.max_age_ms {
            Some(0) => {
                return Err(EnergyError::Invalid(
                    "max_age_ms must be positive".to_owned(),
                ));
            }
            Some(ms) => self.max_age.min(Duration::from_millis(ms)),
            None => self.max_age,
        };
        if age_ns as u128 > max_age.as_nanos() {
            return Err(EnergyError::Stale {
                age_ms: u64::try_from((age_ns as u128).div_ceil(1_000_000)).unwrap_or(u64::MAX),
            });
        }
        if self.last.get().is_some()
            && (matches!((raw.unit.as_str(), raw.cumulative_joules), ("J", Some(0)))
                || matches!((raw.unit.as_str(), raw.cumulative_wh), ("Wh", Some(wh)) if wh == 0.0))
        {
            self.discontinuous.set(true);
            return Err(EnergyError::Invalid(
                "meter counter reset to zero".to_owned(),
            ));
        }
        let (counter, joules) = match (raw.unit.as_str(), raw.cumulative_joules, raw.cumulative_wh)
        {
            ("J", Some(joules), None) if joules > 0 => (Counter::Joules(joules), joules),
            ("Wh", None, Some(wh)) if wh.is_finite() && wh > 0.0 => {
                let joules = (wh * 3600.0).ceil();
                if joules >= u64::MAX as f64 {
                    return Err(range_error());
                }
                (Counter::WattHours(wh), joules as u64)
            }
            _ => {
                return Err(EnergyError::Invalid(
                    "expected a positive cumulative counter matching unit J or Wh".to_owned(),
                ));
            }
        };
        if let Some(last) = self.last.get() {
            if raw.timestamp < last.reading.utc
                || !counter.continues(last.counter)
                || (raw.timestamp == last.reading.utc && counter != last.counter)
                || monotonic_now < last.reading.monotonic
            {
                self.discontinuous.set(true);
                return Err(EnergyError::Invalid(
                    "meter timestamp or cumulative counter reset".to_owned(),
                ));
            }
            if raw.timestamp == last.reading.utc {
                return Ok(last.reading);
            }
        }
        let reading = EnergyReading {
            cumulative_joules: joules,
            monotonic: monotonic_now,
            utc: raw.timestamp,
            quality: Quality::Measured,
        };
        self.last.set(Some(FeedReading { reading, counter }));
        Ok(reading)
    }
}

impl EnergySource for FileFeedSource {
    fn kind(&self) -> EnergySourceKind {
        EnergySourceKind::WallMeterFeed
    }
    fn is_fixture(&self) -> bool {
        false
    }
    fn health(&self) -> SourceHealth {
        health(self.read())
    }
    fn read(&self) -> Result<EnergyReading, EnergyError> {
        self.read_with_clock(|| (Timestamp::now(), Instant::now()))
    }

    fn interval_joules(
        &self,
        start: EnergyReading,
        end: EnergyReading,
    ) -> Result<u64, EnergyError> {
        let delta = super::counter_delta(start, end)?;
        if delta > 0
            && self
                .last
                .get()
                .is_some_and(|last| matches!(last.counter, Counter::WattHours(_)))
        {
            // The difference of two upward-rounded counters can round down by
            // a fraction of a joule. Reserve one joule for that uncertainty.
            delta.checked_add(1).ok_or_else(range_error)
        } else {
            Ok(delta)
        }
    }
}

#[derive(Deserialize)]
struct FeedDocument {
    cumulative_joules: Option<u64>,
    cumulative_wh: Option<f64>,
    unit: String,
    timestamp: Timestamp,
    max_age_ms: Option<u64>,
}

#[derive(Clone, Copy)]
struct FeedReading {
    reading: EnergyReading,
    counter: Counter,
}

#[derive(Clone, Copy, PartialEq)]
enum Counter {
    Joules(u64),
    WattHours(f64),
}

impl Counter {
    fn continues(self, previous: Self) -> bool {
        match (self, previous) {
            (Self::Joules(new), Self::Joules(old)) => new >= old,
            (Self::WattHours(new), Self::WattHours(old)) => new >= old,
            _ => false,
        }
    }
}

/// A whole-system bound tied to a recorded owner approval.
/// It does not read a wall meter or claim an observed wattage.
pub struct ConservativeBoundSource {
    approval_id: ApprovalId,
    watts_milli: u64,
    fixture: bool,
    instant: Instant,
    utc: Timestamp,
}

impl ConservativeBoundSource {
    /// Creates a bound source from an active approval with the configured upper
    /// power bound and tariff. The ledger checks revocation before each work step.
    pub fn new(approval: &ApprovalRecord) -> Result<Self, EnergyError> {
        let utc = Timestamp::now();
        let watts_milli = approval
            .terms
            .bound_watts_milli
            .filter(|watts| *watts > 0)
            .ok_or(EnergyError::ApprovalRequired)?;
        if !approval.is_active_at(utc)
            || approval.terms.source_kind != EnergySourceKind::ConservativeBound
            || approval.terms.tariff_micro_eur_per_kwh <= 0
        {
            return Err(EnergyError::ApprovalRequired);
        }
        Ok(Self {
            approval_id: approval.id,
            watts_milli,
            fixture: approval.terms.is_fixture,
            instant: Instant::now(),
            utc,
        })
    }
}

impl EnergySource for ConservativeBoundSource {
    fn kind(&self) -> EnergySourceKind {
        EnergySourceKind::ConservativeBound
    }
    fn is_fixture(&self) -> bool {
        self.fixture
    }
    fn approval_id(&self) -> Option<ApprovalId> {
        Some(self.approval_id)
    }
    fn health(&self) -> SourceHealth {
        health(self.read())
    }

    fn read(&self) -> Result<EnergyReading, EnergyError> {
        let monotonic = Instant::now();
        let elapsed = monotonic
            .checked_duration_since(self.instant)
            .ok_or_else(range_error)?;
        // mW × ns / 10^12 = J. The ledger prices individual intervals using
        // ceil(mW × elapsed_ms / 10^6), not differences of these rounded totals.
        let product = u128::from(self.watts_milli)
            .checked_mul(elapsed.as_nanos())
            .ok_or_else(range_error)?;
        Ok(EnergyReading {
            cumulative_joules: u64::try_from(product.div_ceil(1_000_000_000_000))
                .map_err(|_| range_error())?,
            monotonic,
            utc: add_duration(self.utc, elapsed)?,
            quality: Quality::Estimated,
        })
    }
}

/// Explicitly unavailable wall-energy source. It never returns a zero reading.
pub struct UnavailableSource {
    reason: String,
}

impl UnavailableSource {
    /// Creates an unavailable source with a diagnostic for the operator.
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl Default for UnavailableSource {
    fn default() -> Self {
        Self::new("no validated wall-energy meter or approved bound")
    }
}

impl EnergySource for UnavailableSource {
    fn kind(&self) -> EnergySourceKind {
        EnergySourceKind::Unavailable
    }
    fn is_fixture(&self) -> bool {
        false
    }
    fn health(&self) -> SourceHealth {
        SourceHealth::Unavailable {
            reason: self.reason.clone(),
        }
    }
    fn read(&self) -> Result<EnergyReading, EnergyError> {
        Err(EnergyError::Unavailable(self.reason.clone()))
    }
}

#[cfg(test)]
mod tests;
