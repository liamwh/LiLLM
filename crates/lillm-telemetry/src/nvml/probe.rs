use std::{
    cell::Cell,
    time::{Duration, Instant},
};

use jiff::Timestamp;
use nvml_wrapper::{
    Device, Nvml,
    enum_wrappers::device::{Clock, PerformanceState, TemperatureSensor},
    enums::device::UsedGpuMemory,
    error::NvmlError,
};

use super::{
    BoardEnergy, DEFAULT_PERIOD, GpuCapabilities, GpuInfo, GpuProcess, GpuTelemetry,
    HardwareSample, Quality, TelemetryError, ensure_period, integrate_board_energy,
};

/// NVIDIA board monitoring selected by UUID through NVML [R19].
/// Does not launch work, synchronise CUDA, or change power or clock settings.
pub struct NvmlProbe {
    nvml: Nvml,
    uuid: String,
    origin: Instant,
    period: Duration,
    last_counter_mj: Cell<Option<u64>>,
    interrupted: Cell<bool>,
}

impl NvmlProbe {
    /// Initialise NVML and resolve one GPU by stable UUID, never by index.
    pub fn new(uuid: impl Into<String>) -> Result<Self, TelemetryError> {
        let uuid = uuid.into();
        if !uuid.starts_with("GPU-") || uuid.len() == 4 {
            return Err(TelemetryError::Invalid("expected a stable NVML GPU UUID"));
        }
        let nvml = Nvml::init().map_err(|error| unavailable("initialising NVML", error))?;
        let uuid = nvml
            .device_by_uuid(uuid.as_str())
            .and_then(|device| device.uuid())
            .map_err(|error| unavailable("resolving GPU UUID", error))?;
        Ok(Self {
            nvml,
            uuid,
            origin: Instant::now(),
            period: DEFAULT_PERIOD,
            last_counter_mj: Cell::new(None),
            interrupted: Cell::new(false),
        })
    }

    /// Sets the nominal period used to classify gaps during integration.
    pub fn with_period(mut self, period: Duration) -> Result<Self, TelemetryError> {
        ensure_period(period)?;
        self.period = period;
        Ok(self)
    }

    fn device(&self) -> Result<Device<'_>, TelemetryError> {
        self.nvml
            .device_by_uuid(self.uuid.as_str())
            .map_err(|error| unavailable("looking up GPU UUID", error))
    }
}

impl GpuTelemetry for NvmlProbe {
    fn sample(&self) -> Result<Option<HardwareSample>, TelemetryError> {
        let ts = Timestamp::now();
        let elapsed_ms = u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX);
        let device = self.device().inspect_err(|_| {
            self.interrupted.set(true);
            self.last_counter_mj.set(None);
        })?;
        let mut sample = HardwareSample::unavailable(ts, elapsed_ms, self.uuid.clone());
        sample.gpu_index = device.index().ok();
        if let Ok(util) = device.utilization_rates() {
            sample.util_gpu_pct = percent(util.gpu);
            sample.util_mem_pct = percent(util.memory);
        }
        if let Ok(memory) = device.memory_info() {
            sample.vram_used_bytes = Some(memory.used);
            sample.vram_total_bytes = Some(memory.total);
        }
        sample.temp_c = device
            .temperature(TemperatureSensor::Gpu)
            .ok()
            .map(|value| value as f32);
        sample.power_mw = device.power_usage().ok();
        sample.power_limit_mw = device.power_management_limit().ok();
        sample.sm_clock_mhz = device.clock_info(Clock::SM).ok();
        sample.mem_clock_mhz = device.clock_info(Clock::Memory).ok();
        sample.pstate = device
            .performance_state()
            .ok()
            .filter(|state| *state != PerformanceState::Unknown)
            .map(|state| state as u32);
        let throttle = device.current_throttle_reasons().ok();
        if let Some(reasons) = throttle {
            sample.throttle_reasons = reasons
                .iter_names()
                .map(|(name, _)| name.to_ascii_lowercase())
                .collect();
        }
        let raw_counter = device.total_energy_consumption().ok();
        // NVML returns mJ. Detect decreases before truncating to joules, or a
        // reset between tiny readings could disappear during quantisation.
        let previous = self.last_counter_mj.replace(raw_counter);
        sample.energy_counter_j = raw_counter.map(|value| value / 1000);
        sample.stale = self.interrupted.replace(false)
            || matches!((previous, raw_counter), (Some(old), Some(new)) if new < old && new / 1000 == old / 1000);
        sample.competing_processes = device.running_compute_processes().ok().map(|processes| {
            let ours = std::process::id();
            processes
                .into_iter()
                .filter(|info| info.pid != ours)
                .map(|info| GpuProcess {
                    pid: info.pid,
                    name: self.nvml.sys_process_name(info.pid, 1024).ok(),
                    used_vram_bytes: match info.used_gpu_memory {
                        UsedGpuMemory::Used(bytes) => Some(bytes),
                        UsedGpuMemory::Unavailable => None,
                    },
                })
                .collect()
        });
        if sample.util_gpu_pct.is_some()
            || sample.util_mem_pct.is_some()
            || sample.vram_total_bytes.is_some()
            || sample.temp_c.is_some()
            || sample.power_mw.is_some()
            || sample.power_limit_mw.is_some()
            || sample.sm_clock_mhz.is_some()
            || sample.mem_clock_mhz.is_some()
            || sample.pstate.is_some()
            || sample.energy_counter_j.is_some()
            || throttle.is_some()
            || sample.competing_processes.is_some()
        {
            sample.quality = Quality::Measured;
        }
        Ok(Some(sample))
    }

    fn describe(&self) -> Result<GpuInfo, TelemetryError> {
        let device = self.device()?;
        let utilization = device.utilization_rates().ok();
        Ok(GpuInfo {
            uuid: self.uuid.clone(),
            name: device.name().ok(),
            vram_total_bytes: device.memory_info().ok().map(|memory| memory.total),
            driver_version: self.nvml.sys_driver_version().ok(),
            nvml_version: self.nvml.sys_nvml_version().ok(),
            capabilities: GpuCapabilities {
                power_mw: device.power_usage().is_ok(),
                energy_counter: device.total_energy_consumption().is_ok(),
                utilization: utilization
                    .as_ref()
                    .is_some_and(|rates| percent(rates.gpu).is_some()),
                memory_utilization: utilization
                    .as_ref()
                    .is_some_and(|rates| percent(rates.memory).is_some()),
                temperature: device.temperature(TemperatureSensor::Gpu).is_ok(),
                clocks: device.clock_info(Clock::SM).is_ok()
                    && device.clock_info(Clock::Memory).is_ok(),
                throttle_reasons: device.current_throttle_reasons().is_ok(),
                processes: device.running_compute_processes().is_ok(),
            },
        })
    }

    fn integrate(&self, samples: &[HardwareSample]) -> BoardEnergy {
        integrate_board_energy(samples, self.period)
    }
}

fn unavailable(operation: &str, error: NvmlError) -> TelemetryError {
    TelemetryError::Unavailable(format!("{operation}: {error}"))
}

fn percent(value: u32) -> Option<f32> {
    (value <= 100).then_some(value as f32)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn nvml_or_nonexistent_device_is_unavailable_without_gpu_work() {
        let missing = "GPU-00000000-0000-0000-0000-000000000000";
        assert!(matches!(
            NvmlProbe::new(missing),
            Err(TelemetryError::Unavailable(_))
        ));
    }

    #[test]
    #[ignore = "read-only NVIDIA NVML target check; set LILLM_NVML_TEST_GPU_UUID"]
    fn nvml_target_identifies_and_samples_configured_board() {
        let uuid = std::env::var("LILLM_NVML_TEST_GPU_UUID")
            .expect("set the UUID of the board to inspect");
        let probe = NvmlProbe::new(&uuid).expect("resolve the configured GPU through NVML");
        let info = probe.describe().expect("query board capabilities");
        let sample = probe
            .sample()
            .expect("query a board sample")
            .expect("expected one sample");
        assert_eq!(info.uuid, uuid, "NVML resolved the configured board");
        assert_eq!(
            sample.gpu_uuid, uuid,
            "sample provenance identifies that board"
        );
        assert_eq!(
            sample.quality,
            Quality::Measured,
            "at least one NVML field was available"
        );
        assert_eq!(
            sample.vram_total_bytes, info.vram_total_bytes,
            "both queries describe the same memory capacity"
        );
        assert_eq!(
            sample.energy_delta_j, None,
            "one board sample cannot quantify an interval"
        );
        eprintln!(
            "{}",
            serde_json::to_string(&info).expect("encode observed NVML capabilities")
        );
    }
}
