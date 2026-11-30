# ADR-006: Metrics and metadata storage

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

A single small research project needs streaming and portable logs, not a data warehouse.

## Decision

JSONL is canonical for training metrics and hardware telemetry; version records, use single writers and recover truncated tails. SQLite stores run registry, job lifecycle and transactional energy ledger. TOML stores configuration; filesystem stores artefacts.

## Alternatives considered

Parquet offers compact column scans but is awkward for live appends; SQLite could store all metrics but is less readily inspectable.

## Consequences and trade-offs

No dual-write JSONL/Parquet; optional derived Parquet export later. Upstream dataset Parquet is unrelated. Define event ordering and durability.

## Validation / evidence still needed

Test crash tails, replay, schema versions and concurrent readers; check SQLite transaction recovery.

## References

No external research claim; local engineering trade-off.
