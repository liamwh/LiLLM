//! GPU-board diagnostics (ADR-005, [R19]), never wall electricity accounting.

#[cfg(feature = "nvml")]
mod probe;

use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    sync::mpsc::{self, RecvTimeoutError, Sender},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use jiff::Timestamp;
use serde::{Deserialize, Serialize};

use crate::energy::Quality;

#[cfg(feature = "nvml")]
pub use probe::NvmlProbe;

/// Normal independent sampling cadence.
pub const DEFAULT_PERIOD: Duration = Duration::from_secs(1);

/// A competing process reported by the device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuProcess {
    /// Operating-system process ID.
    pub pid: u32,
    /// Process name if permitted and still alive.
    pub name: Option<String>,
    /// Reported device memory use, in bytes.
    pub used_vram_bytes: Option<u64>,
}

/// One GPU sample. Absence of a metric does not imply a zero reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareSample {
    /// UTC provenance, never used for energy integration.
    pub ts: Timestamp,
    /// Actual elapsed monotonic milliseconds from the sampling origin.
    pub elapsed_ms: u64,
    /// Driver device index, for diagnostics only.
    pub gpu_index: Option<u32>,
    /// Stable device UUID.
    pub gpu_uuid: String,
    /// GPU core utilisation percent.
    pub util_gpu_pct: Option<f32>,
    /// Memory controller utilisation percent, not VRAM occupancy.
    pub util_mem_pct: Option<f32>,
    /// VRAM used, in bytes.
    pub vram_used_bytes: Option<u64>,
    /// Installed VRAM, in bytes.
    pub vram_total_bytes: Option<u64>,
    /// Sensor temperature in Celsius.
    pub temp_c: Option<f32>,
    /// Reported board power in milli-watts.
    pub power_mw: Option<u32>,
    /// Configured board power limit in milli-watts.
    pub power_limit_mw: Option<u32>,
    /// Streaming multiprocessor clock in MHz.
    pub sm_clock_mhz: Option<u32>,
    /// Memory clock in MHz.
    pub mem_clock_mhz: Option<u32>,
    /// Performance state, with zero at maximum performance.
    pub pstate: Option<u32>,
    /// Active limiter names. See capabilities to distinguish unsupported flags.
    pub throttle_reasons: Vec<String>,
    /// Cumulative board energy in integer joules when the counter is supported.
    pub energy_counter_j: Option<u64>,
    /// Board energy since the previous contiguous sample, in integer joules.
    pub energy_delta_j: Option<u64>,
    /// Other compute processes if NVML can enumerate them.
    pub competing_processes: Option<Vec<GpuProcess>>,
    /// The sample cannot support integration across either neighbouring interval.
    pub stale: bool,
    /// Whether the sample represents hardware, a simulation, or no reading.
    pub quality: Quality,
}

impl HardwareSample {
    /// Constructs an unavailable sample or the starting point for a fixture.
    pub fn unavailable(ts: Timestamp, elapsed_ms: u64, gpu_uuid: impl Into<String>) -> Self {
        Self {
            ts,
            elapsed_ms,
            gpu_uuid: gpu_uuid.into(),
            gpu_index: None,
            util_gpu_pct: None,
            util_mem_pct: None,
            vram_used_bytes: None,
            vram_total_bytes: None,
            temp_c: None,
            power_mw: None,
            power_limit_mw: None,
            sm_clock_mhz: None,
            mem_clock_mhz: None,
            pstate: None,
            throttle_reasons: Vec::new(),
            energy_counter_j: None,
            energy_delta_j: None,
            competing_processes: None,
            stale: false,
            quality: Quality::Unavailable,
        }
    }
}

/// Device and NVML capabilities as observed with the current driver permissions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCapabilities {
    /// Instantaneous board power.
    pub power_mw: bool,
    /// Cumulative board energy counter.
    pub energy_counter: bool,
    /// GPU core utilisation.
    pub utilization: bool,
    /// Memory controller utilisation.
    pub memory_utilization: bool,
    /// GPU sensor temperature.
    pub temperature: bool,
    /// Streaming multiprocessor and memory clocks.
    pub clocks: bool,
    /// Active clock limiter reasons.
    pub throttle_reasons: bool,
    /// Running compute processes.
    pub processes: bool,
}

/// Identity and sampling capabilities of one configured GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    /// Stable GPU UUID.
    pub uuid: String,
    /// Driver-reported name or null if unavailable.
    pub name: Option<String>,
    /// Installed VRAM in bytes, when reported.
    pub vram_total_bytes: Option<u64>,
    /// NVIDIA driver version, when reported.
    pub driver_version: Option<String>,
    /// NVML library version, when reported.
    pub nvml_version: Option<String>,
    /// Probed capabilities.
    pub capabilities: GpuCapabilities,
}

/// Integrated diagnostics. A zero total with zero coverage is not a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoardEnergy {
    /// Observed or estimated joules over covered intervals only.
    pub joules: u64,
    /// True if using trapezoids, fixtures or incomplete coverage.
    pub is_estimate: bool,
    /// Covered monotonic milliseconds divided by elapsed milliseconds, in percent.
    pub coverage_pct: f32,
    /// Number of intervals rejected as missing or discontinuous.
    pub gaps: u32,
}

/// The probe or independent sampling thread could not perform its operation.
#[derive(Debug, thiserror::Error)]
pub enum TelemetryError {
    /// NVML or the configured device is unavailable.
    #[error("GPU telemetry unavailable: {0}")]
    Unavailable(String),
    /// Configuration cannot be used for GPU sampling.
    #[error("invalid GPU telemetry configuration: {0}")]
    Invalid(&'static str),
    /// Failed to start the sampling thread.
    #[error("starting GPU sampling thread: {0}")]
    Spawn(#[source] std::io::Error),
    /// The callback or probe unwound in the sampling thread.
    #[error("GPU sampling thread panicked")]
    SamplerPanicked,
}

/// GPU-board probe, independent of the wall-energy budget.
pub trait GpuTelemetry: Send {
    /// Returns the next sample, `None` if no sample is available, or a probe error.
    fn sample(&self) -> Result<Option<HardwareSample>, TelemetryError>;
    /// Probes identity and capability without synchronising a CUDA workload.
    fn describe(&self) -> Result<GpuInfo, TelemetryError>;
    /// Integrates recorded board energy. Custom cadences should use
    /// [`integrate_board_energy`] with their actual configured period.
    fn integrate(&self, samples: &[HardwareSample]) -> BoardEnergy {
        integrate_board_energy(samples, DEFAULT_PERIOD)
    }
}

struct BoardInterval {
    numerator: u128,
    estimated: bool,
}

// A shared integer denominator retains sub-joule power integrals between
// intervals: sum(power in mW) × duration in ms / (2 × 10^6) = joules.
const BOARD_JOULE: u128 = 2_000_000;

fn board_interval(
    previous: &HardwareSample,
    next: &HardwareSample,
    max_gap_ms: u128,
) -> Option<BoardInterval> {
    let elapsed = next.elapsed_ms.checked_sub(previous.elapsed_ms)?;
    if elapsed == 0
        || u128::from(elapsed) > max_gap_ms
        || previous.stale
        || next.stale
        || previous.gpu_uuid.is_empty()
        || previous.gpu_uuid != next.gpu_uuid
        || previous.quality == Quality::Unavailable
        || next.quality == Quality::Unavailable
    {
        return None;
    }
    if let (Some(start), Some(end)) = (previous.energy_counter_j, next.energy_counter_j) {
        // A decreasing counter invalidates the whole interval, even if two
        // power readings happened to survive a device reset or wrap.
        return Some(BoardInterval {
            numerator: u128::from(end.checked_sub(start)?) * BOARD_JOULE,
            estimated: previous.quality != Quality::Measured || next.quality != Quality::Measured,
        });
    }
    let power_sum = u64::from(previous.power_mw?) + u64::from(next.power_mw?);
    Some(BoardInterval {
        numerator: u128::from(power_sum) * u128::from(elapsed),
        estimated: true,
    })
}

/// Integrates board telemetry using the cumulative counter where both endpoints
/// have one, else trapezoidal power over actual monotonic intervals [R19].
/// Intervals longer than three nominal periods, resets, missing endpoints and
/// device discontinuities contribute to gaps and never contribute energy.
pub fn integrate_board_energy(samples: &[HardwareSample], period: Duration) -> BoardEnergy {
    let max_gap_ms = period.as_nanos().saturating_mul(3).div_ceil(1_000_000);
    let mut total = 0u128;
    let mut covered = 0u128;
    let mut numerator = 0u128;
    let mut gaps = 0u32;
    let mut estimated = false;
    for pair in samples.windows(2) {
        let [previous, next] = pair else { continue };
        let elapsed = u128::from(next.elapsed_ms.saturating_sub(previous.elapsed_ms));
        total += elapsed;
        if let Some(interval) = board_interval(previous, next, max_gap_ms) {
            covered += elapsed;
            numerator = numerator.saturating_add(interval.numerator);
            estimated |= interval.estimated;
        } else {
            gaps = gaps.saturating_add(1);
        }
    }
    let joules = numerator / BOARD_JOULE;
    BoardEnergy {
        joules: u64::try_from(joules).unwrap_or(u64::MAX),
        is_estimate: estimated || gaps != 0 || covered == 0 || joules > u128::from(u64::MAX),
        coverage_pct: if total == 0 {
            0.0
        } else {
            (100.0 * covered as f64 / total as f64) as f32
        },
        gaps,
    }
}

/// An ordered sample, missing reading or outage in a deterministic fixture.
#[derive(Debug, Clone)]
pub enum FakeSample {
    /// Scripted telemetry, including optional metrics, resets or stale data.
    Reading(Box<HardwareSample>),
    /// No sample available at this time.
    Missing,
    /// Probe reports an outage.
    Outage(String),
}

impl From<HardwareSample> for FakeSample {
    fn from(sample: HardwareSample) -> Self {
        Self::Reading(Box::new(sample))
    }
}

/// CPU-only probe replaying a script once. An exhausted script returns `None`.
pub struct FakeGpu {
    info: GpuInfo,
    script: RefCell<VecDeque<FakeSample>>,
    interrupted: Cell<bool>,
    period: Duration,
}

impl FakeGpu {
    /// Constructs a scripted device with a one-second nominal period.
    pub fn new(info: GpuInfo, script: impl IntoIterator<Item = FakeSample>) -> Self {
        Self {
            info,
            script: RefCell::new(script.into_iter().collect()),
            interrupted: Cell::new(false),
            period: DEFAULT_PERIOD,
        }
    }

    /// Sets the nominal interval for detecting gaps in fixture integration.
    pub fn with_period(mut self, period: Duration) -> Result<Self, TelemetryError> {
        ensure_period(period)?;
        self.period = period;
        Ok(self)
    }
}

impl GpuTelemetry for FakeGpu {
    fn sample(&self) -> Result<Option<HardwareSample>, TelemetryError> {
        match self.script.borrow_mut().pop_front() {
            Some(FakeSample::Reading(mut sample)) => {
                sample.stale |= self.interrupted.replace(false);
                Ok(Some(*sample))
            }
            Some(FakeSample::Outage(reason)) => {
                self.interrupted.set(true);
                Err(TelemetryError::Unavailable(reason))
            }
            Some(FakeSample::Missing) | None => {
                self.interrupted.set(true);
                Ok(None)
            }
        }
    }

    fn describe(&self) -> Result<GpuInfo, TelemetryError> {
        Ok(self.info.clone())
    }

    fn integrate(&self, samples: &[HardwareSample]) -> BoardEnergy {
        integrate_board_energy(samples, self.period)
    }
}

/// Owns a cooperative stop signal for an independent board sampling thread.
/// This thread invokes the callback directly; use a nonblocking callback.
pub struct GpuSampler {
    stop: Sender<()>,
    thread: Option<JoinHandle<()>>,
}

impl GpuSampler {
    /// Samples at the given cadence. Missed periods are skipped, never replayed
    /// as fake samples. A lost reading breaks continuity even if the next probe
    /// succeeds within three periods.
    pub fn spawn<T, F>(
        telemetry: T,
        period: Duration,
        mut callback: F,
    ) -> Result<Self, TelemetryError>
    where
        T: GpuTelemetry + 'static,
        F: FnMut(Result<Option<HardwareSample>, TelemetryError>) + Send + 'static,
    {
        ensure_period(period)?;
        let (stop, receiver) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("lillm-gpu-sampler".to_owned())
            .spawn(move || {
                let origin = Instant::now();
                let mut anchor =
                    HardwareSample::unavailable(Timestamp::UNIX_EPOCH, 0, String::new());
                let mut have_anchor = false;
                let mut interrupted = false;
                let max_gap_ms = period.as_nanos().saturating_mul(3).div_ceil(1_000_000);
                loop {
                    let started = Instant::now();
                    let mut result = telemetry.sample();
                    if let Ok(Some(sample)) = &mut result {
                        sample.elapsed_ms =
                            u64::try_from(started.duration_since(origin).as_millis())
                                .unwrap_or(u64::MAX);
                        sample.stale |= interrupted;
                        sample.energy_delta_j = have_anchor
                            .then(|| board_interval(&anchor, sample, max_gap_ms))
                            .flatten()
                            .and_then(|value| u64::try_from(value.numerator / BOARD_JOULE).ok());
                        interrupted = false;
                        // Keep just the integration fields and reuse the UUID
                        // buffer across samples.
                        anchor.gpu_uuid.clone_from(&sample.gpu_uuid);
                        anchor.elapsed_ms = sample.elapsed_ms;
                        anchor.power_mw = sample.power_mw;
                        anchor.energy_counter_j = sample.energy_counter_j;
                        anchor.stale = sample.stale;
                        anchor.quality = sample.quality;
                        have_anchor = true;
                    } else {
                        interrupted = true;
                        have_anchor = false;
                    }
                    callback(result);
                    let wait = period.saturating_sub(started.elapsed());
                    if receiver.recv_timeout(wait) != Err(RecvTimeoutError::Timeout) {
                        break;
                    }
                }
            })
            .map_err(TelemetryError::Spawn)?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }

    /// Signals the sampler and joins its thread, reporting a callback failure.
    pub fn stop(mut self) -> Result<(), TelemetryError> {
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take() {
            thread.join().map_err(|_| TelemetryError::SamplerPanicked)?;
        }
        Ok(())
    }
}

impl Drop for GpuSampler {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        // Do not silently hang the caller on an unresponsive driver/callback.
        // Call `stop` to explicitly wait for clean termination.
    }
}

fn ensure_period(period: Duration) -> Result<(), TelemetryError> {
    if period < Duration::from_millis(1) || Instant::now().checked_add(period).is_none() {
        return Err(TelemetryError::Invalid(
            "sampling period outside monotonic clock range",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
