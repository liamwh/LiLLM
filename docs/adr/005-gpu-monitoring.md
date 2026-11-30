# ADR-005: GPU monitoring

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

GPU telemetry and wall electricity are distinct measurements.

## Decision

Use NVML via nvml-wrapper, sampling independently at about 1 Hz. Identify device by UUID; prefer cumulative energy where available, else integrate timestamped power. Record utilisation, VRAM, temperatures, clocks, power limits and competing processes. Distinguish board energy, estimated wall energy and measured wall energy.

## Alternatives considered

nvidia-smi subprocesses are easy but add parsing/overhead; DCGM targets larger deployments; CUPTI is for deeper profiling; hwmon is less comprehensive.

## Consequences and trade-offs

NVIDIA-specific, some metrics unsupported. No missing reading becomes zero. Wall metering or a verified conservative bound is required for strict budget enforcement.

## Validation / evidence still needed

Probe RTX 3090 capabilities, missing data, resets, sampling overhead and wall meter calibration.

## References

- [NVIDIA NVML API reference](https://docs.nvidia.com/deploy/nvml-api/)
