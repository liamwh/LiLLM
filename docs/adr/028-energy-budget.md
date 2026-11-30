# ADR-028: Energy budget

- **Status:** Accepted — qualification required
- **Decision date:** 2026-11-30

## Context

Total project electricity expenditure must not exceed EUR 10.

## Decision

Plan EUR 8, reserve EUR 2; enforce project-wide ledger for preparation, testing, training, evaluation and checkpointing, including failures. One GPU-intensive job at a time; stop/checkpoint before limits, reserve shutdown energy. Require measured wall consumption or verified conservative upper bound and actual tariff before paid runs.

## Alternatives considered

NVML alone undercounts system power; runtime-only estimate without validated bound cannot guarantee cap.

## Consequences and trade-offs

Define attribution on shared machine before execution; fail closed if measurement unavailable and no verified bound. No spending authorised by scaffold.

## Validation / evidence still needed

Test ledger across restarts, counter resets, concurrent reservations, missing telemetry and emergency stop.

## References

- [NVIDIA NVML API reference](https://docs.nvidia.com/deploy/nvml-api/)
