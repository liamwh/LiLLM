# ADR-032: Dependency selection and governance

- **Status:** Accepted (owner amendments, 2026-11-30 and 2026-12-02)
- **Decision date:** 2026-11-30

## Context

Specification revision 2 delegated "routine dependency selection" but left several
choices ambiguous (SQLite access library, HTTP client for dataset downloads,
file locking, property-testing and numerical-assertion crates, frontend component
and test tooling). The owner issued a dependency-governance amendment on
2026-11-30 that supersedes the ambiguous wording. This record lists the approved
stack, the responsibility of every direct dependency, the alternatives that were
rejected and the exceptions that remain.

## Decision

### Rules

1. Shared dependencies and their feature selections live in the Cargo workspace
   manifest (`[workspace.dependencies]`); member crates inherit them with
   `dep.workspace = true`. No inline dependency in a member crate.
2. Versions are pinned compatibly and `Cargo.lock` is committed. Minimal feature
   sets: no unrelated database engines, GPU backends or runtime capabilities.
   Already qualified versions are preserved unless a concrete compatibility,
   correctness, security or performance reason exists; dependencies are **not**
   upgraded to the newest release automatically.
3. Every dependency must have an actual responsibility; appearing in the
   approved list is not a reason to add it.
4. Advisories, licences, duplicated major versions and feature compatibility are
   checked with `cargo-deny` (`deny.toml`); tests run with `cargo-nextest`.
5. Material deviations from the approved stack require documentation and owner
   approval (an ADR amendment).

### Approved Rust dependencies and their responsibility

| Area | Crate (pinned by `Cargo.lock`) | Responsibility | Used by |
|---|---|---|---|
| ML | `burn` 0.22.1, `burn-pack` 0.22.1, CubeCL 0.11.4 through Burn | tensors, autodiff, devices (flex CPU, optional CUDA), burnpack records, optimiser parity references | core, train, inference |
| ML export | `burn-onnx` 0.22.0 (optional) | evaluation of Burn's experimental ONNX capture as a candidate exporter | inference |
| Database | `sqlx` 0.9.1 (`runtime-tokio`, `sqlite-bundled`, `migrate`, `uuid`, `json`, `macros`) | all SQLite access: registry, job queue, energy ledger; embedded migrations; compile-time checked queries with committed offline metadata | telemetry, registry, train, server, cli |
| HTTP | `axum` 0.8.9, `tower` 0.5, `tower-http` 0.7, `utoipa` 6.0.0 (`axum_extras`, `uuid`, `preserve_order`), `utoipa-axum` 0.3.0 | REST/SSE control plane, middleware, OpenAPI contract and router | server |
| Async | `tokio` 1.54, `tokio-stream` 0.1, `tokio-util` 0.7 (`CancellationToken`) | runtime, SSE streams, cancellation | telemetry, registry, train, server, cli |
| CLI | `clap` 4.6 (`derive`, `cargo`, `wrap_help`) | the `lillm` binary | cli |
| Errors | `thiserror` 2 (typed library errors), `color-eyre` 0.6 (application-level reporting in the binary) | error types, CLI reports | all / cli |
| Serialisation | `serde` 1, `serde_json` 1 (`preserve_order`), `toml` 1.2.3 | configs, manifests, payloads | all |
| Time | `jiff` 1.0.3 | UTC timestamps (RFC 3339) | telemetry, registry, train, server, cli, data |
| Monotonic time | `std::time::Instant` | elapsed measurements | all |
| IDs | `uuid` 1 (`v7`, `serde`) | time-ordered stable identifiers | all |
| Observability | `tracing` 0.1, `tracing-subscriber` 0.3 (`env-filter`, `fmt`, `json`) | structured logs to stderr | all |
| Randomness | `rand` 0.9, `rand_chacha` 0.9 with the explicitly selected `ChaCha20Rng`, `rand_distr` 0.9 | seeded deterministic streams for shuffling, sampling, post-training | core, data, train, inference, telemetry |
| Dataset download | `hf-hub` 1.0.0 (`rustls-tls`) | official Hugging Face client: pinned revisions, cache, resumable byte-range downloads, file metadata with LFS sha256 | data |
| Data processing | `arrow` 60.2, `parquet` 60.2, `rayon` 1.10, `memmap2` 0.9.12, `tokenizers` 0.23.2, `regex` 1.13, `fancy-regex` 0.20 | derived Parquet analytics, parallel document processing where needed, memory-mapped shards (ADR-031), independent BPE reference, pre-tokenisation | data, telemetry |
| Tabular export | `csv` 1.3 | ledger CSV export | telemetry |
| Artefacts | `safetensors` 0.8.0, `ort` 2.0.0-rc.15 (`std`, `ndarray`, `load-dynamic`), `prost` 0.14 | canonical weight bundle, independent ONNX Runtime validation, protobuf decoding of ONNX graphs in tests | inference |
| Integrity | `sha2` 0.10, `hex` 0.4 | content digests and checksums | all |
| OS interfaces | `rustix` 1 (`std`, `fs`, `process`) | descriptor-relative no-follow opens, `statvfs`, atomic publication without replacement, Linux-sealed shard snapshots, and worker process-group controls | data, registry, train, server, inference |
| GPU telemetry | `nvml-wrapper` 0.13.0 (feature `nvml`) | board telemetry and capability probe | telemetry |
| Fixtures | `tempfile` 3 | atomic temp-write + rename primitives and isolated test directories | all |

Development-only: `proptest` 1 (property-based tests: ledger, tokenizer,
quantisation, sampling, binary parsing, parameter identity), `approx` 0.5
(numerical tolerance assertions), `wiremock` 0.6 (HTTP tests), `assert_cmd` 2 and
`predicates` 3 (CLI tests), `criterion` 0.7 (microbenchmarks). Development
tools in the Nix shell: `cargo-nextest`, `cargo-deny`, `sqlx-cli`.

### Storage and concurrency

SQLite through SQLx with WAL journaling, `FULL` synchronous durability, foreign
keys, a bounded busy timeout (5 s) and small connection pools (5). Transactions
are short; budget and job reservations use `BEGIN IMMEDIATE` transactions or
atomic conditional updates. Static SQL uses the compile-time checked
`sqlx::query!`/`query_as!` macros with committed offline metadata (`.sqlx/`).
Database access and migrations are centralised in one shared persistence
boundary, `lillm_telemetry::migration` (pool opening, namespaced migrations),
reused by `lillm_registry`; the ledger tables belong to `lillm-telemetry`, the
registry tables to `lillm-registry`, and no second storage abstraction exists.
Monetary amounts, energy, power, token counts, parameter counts and optimiser
steps are checked integer newtypes with conservative rounding and `i128`
intermediates in ledger arithmetic. Budget: EUR 15 global, EUR 12 planned,
EUR 3 reserve.

### Frontend

SvelteKit, Svelte 5, strict TypeScript, TailwindCSS v4, Effect TS (v4 APIs
only; HTTP lives at `effect/http`), Effect Schema, Apache ECharts, Bun;
shadcn-svelte and Lucide icons for components; `openapi-typescript` for
contract generation, Effect Schema for runtime validation, Vitest for unit
tests and Playwright for browser integration tests. Owner amendment
(2026-12-02): `@tanstack/svelte-query`, `@tanstack/svelte-table` and
`@tanstack/svelte-virtual` are the preferred libraries wherever remote-state
caching, headless table state or list virtualisation arise. They sit above the
typed Effect services, which keep transport, decoding, retries, SSE and typed
failures; Effect Schema stays the only validator and ECharts the only charting
library. No other competing validation, charting, HTTP or asynchronous
state-management framework without a documented architectural justification.

## Alternatives considered and rejected

- `rusqlite` (used briefly before this amendment): synchronous API would force
  blocking calls inside async handlers and a second storage abstraction; replaced
  by SQLx everywhere.
- `fs4`/`fs2` file locking: replaced by the standard library's
  `File::try_lock()` which provides the required exclusive advisory lock.
- `ureq` for dataset downloads: replaced by the official `hf-hub` client after
  qualifying revision pinning, endpoint override, range downloads and sha256
  metadata.
- `futures` and `base64` as direct dependencies: removed (tokio combinators and
  hex/raw bytes cover the needs).
- `chrono`/`time` (banned by repository policy), `anyhow` (library errors are
  typed), `once_cell` (standard library `OnceLock`/`LazyLock`).
- SeaORM, Diesel: not approved and unnecessary for the small schema.

## Exceptions

- `fancy-regex` in addition to `regex`: the Qwen2/GPT-2 pre-tokeniser patterns
  contain a lookahead (`\s+(?!\S)`) that `regex` cannot express.
- `memmap2` introduces the single audited `unsafe` boundary (ADR-031).
- `rustix` (approved by the owner during implementation, 2026-12-01): every
  call it replaces would otherwise be handwritten `unsafe` `libc`, which
  ADR-031 forbids outside the single mapping boundary. It is used only for
  the safe OS interfaces listed above and introduces no `unsafe` in this
  repository.
- `prost` is used only to decode ONNX protobuf in validation tests; the graph
  itself is written by an explicit encoder.
- `burn-onnx` is an optional evaluation dependency; it is never on the required
  export path.

## Consequences and trade-offs

One storage abstraction, one HTTP stack, one async runtime and one charting
library. Compile-time checked SQL trades a prepare step (`cargo sqlx prepare`)
for query safety. The explicit `ChaCha20Rng` choice fixes the stream cipher
variant so that seeded streams are reproducible across platforms.

## Validation / evidence still needed

`cargo deny check` passes (advisories, licences, bans); `.sqlx/` metadata is
committed and `cargo check` succeeds offline (`SQLX_OFFLINE=true`); the audit of
direct dependencies against this table is recorded in
`docs/implementation-status.md`.

## References

- [SQLx](https://docs.rs/sqlx/) 0.9.1, [utoipa-axum](https://docs.rs/utoipa-axum/) 0.3.0
- [hf-hub](https://docs.rs/hf-hub/) 1.0.0
- [cargo-deny](https://embarkstudios.github.io/cargo-deny/), [cargo-nextest](https://nexte.st/)
