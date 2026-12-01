//! Telemetry: the versioned event envelope and append-only JSONL logs, the derived
//! Parquet analytics export, the NVML capability probe, the energy source
//! abstraction and the persistent, fail-closed electricity ledger.
//!
//! Modules are owned as follows: `events`, `jsonl` and `parquet_export` deal with
//! metrics; `energy`, `nvml` and `ledger` deal with electricity accounting.

#![forbid(unsafe_code)]

pub mod energy;
pub mod events;
pub mod jsonl;
pub mod ledger;
pub mod migration;
pub mod nvml;
pub mod parquet_export;
pub mod units;
