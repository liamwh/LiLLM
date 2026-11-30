# Rust guidelines

Adapted from the Evidia repository's Rust rules for LiLLM. Read this before
writing or reviewing Rust code. `AGENTS.md` stays the entry point; this file is
the detail. Where a rule conflicts with an accepted ADR, the ADR wins.

## Crate and module structure

- Preserve the existing workspace boundaries (`lillm-core`, `-data`, `-train`,
  `-inference`, `-telemetry`, `-registry`, `-server`, `-cli`). Add a new crate
  only for a concrete architectural reason (a distinct lifecycle, a hard
  dependency boundary, an independently testable interface) — not by default.
- Use Cargo `[dev-dependencies]` for test-only crates so they never enter the
  runtime dependency set.

## Types and domain modelling

- Use types to model the domain, not `String`/`i32` everywhere:
  - Newtypes for IDs and units: `RunId`, `JobId`, `ModelId`, `MicroEur`,
    `MicroJoule`, `TokensPerSecond`.
  - Enums for state machines and variants instead of flags or strings.
  - Prefer `NonZeroUsize`, `Duration`, `PathBuf`, `Url` over primitives.
- Avoid primitive obsession: never use raw `String`/`&str` for IDs, statuses,
  tokens, paths or other values with distinct meaning. Define a newtype, enum
  or validated domain type; convert free-form input into domain types as early
  as possible.
- Model multi-valued state as enums, not boolean/`Option` combinations beside a
  status field; shapes like `{ approved: bool, rejection_reason: Option<_> }`
  can represent nonsense.
- String-compared statuses (`state != "running"`) are defects. Use a typed
  enum with `#[serde(rename_all = "snake_case")]` when persistence is
  string-backed.
- Prefer `TryFrom`/`From` trait implementations over ad-hoc mapper or
  conversion functions.
- `unsafe` is forbidden in every crate (`#![forbid(unsafe_code)]`) except the
  single audited memory-mapping boundary in `lillm-data` (ADR-031): that crate
  uses `#![deny(unsafe_code)]` with exactly one `#[allow(unsafe_code)]`
  function (`dataset/fsutil.rs`, `Mmap::map`) carrying documented invariants.
  Never relax the lint in another crate. `unsafe` is for memory/thread safety,
  never for domain validity: a newtype constructor that skips validation is
  not a soundness hazard and must not be `unsafe fn`. Every `unsafe` block
  carries a `// SAFETY:` comment stating the invariant that makes it sound.

## API wire types

- Types exposed via API endpoints derive `utoipa::ToSchema` so the OpenAPI
  document generates the TypeScript contract consumed by LiLLM Studio.
- Keep wire types in `crates/lillm-server`; domain-to-wire mapping lives in
  server mappers, never in domain crates. Validate the payloads again at the
  TypeScript boundary with Effect Schema (AGENTS.md).

## Documentation

- Document crates, modules, functions, structs, enums, fields and other public
  items per Rust best practice (`missing_docs` warns workspace-wide).
- Keep the mathematical documentation required by `AGENTS.md` above significant
  functions: equations, dimensions, assumptions, source references, numerical
  stability considerations.

## Observability

- Instrument functions with `tracing`'s `#[instrument]`, level chosen by the
  function's purpose. Use `err` when the function can fail; use `ret` when the
  result is small enough to log.
- When a parameter carries an id (`RunId`, `JobId`, ...), record it in the
  macro's field attributes so every span carries the run/job identity.

## Control flow and imports

- Return early for error conditions; keep happy-path code at minimal
  indentation.
- Prefer fully qualified import paths.
- Prefer idempotency: cancel/stop/delete operations from the application layer
  must be idempotent — re-cancelling a cancelled run is a no-op, not an error.

## Configuration and secrets

- Secrets (API tokens, Hugging Face tokens, tariff credentials) come from
  environment variables, never from config files or source. Non-sensitive
  configuration goes in the TOML config files under `configs/`; config files
  reference environment variable names only.
- Validate all required configuration and environment variables at startup and
  exit with a clear message. Never come online in a broken state.
- Prefer failing early: no fallback code for missing required configuration.
- Carry credentials as `secrecy::SecretString` and unwrap only at the narrowest
  consuming boundary; never log, format or serialise the unwrapped value.
  Structs that may be logged (config, DTOs, error context) redact sensitive
  fields in `Debug` output (e.g. `veil`); no manual `Debug`/`Display` that
  prints secret fields.

## Error handling

- `thiserror` for library-crate error types; `anyhow` is banned (AGENTS.md).
  Binary crates use `color-eyre` when a report handler is needed.
- Never write `let _ =` on a fallible write (ledger insert, registry update,
  checkpoint flush, job ack). If the write is genuinely best-effort, log the
  error with `tracing::error!` including the affected run/job ids; otherwise
  propagate with `?`. A silently lost energy-ledger write hides budget state.
- In error paths, a secondary bookkeeping write (e.g. marking a run `failed`)
  must not mask the primary error: return the primary error, log the secondary
  failure with ids.
- When mapping errors to HTTP status codes, log the underlying error first
  (`tracing::error!(error = %e, ...)`); never `.map_err(|_| ...)` it away
  silently. The response may hide the cause; the logs must not.

## Data access

- SQLite access is SQLx only (ADR-032; rusqlite/SeaORM/Diesel are banned in
  `deny.toml`). SQL must be parameterised (`sqlx::query!`/`query_as!` bind
  parameters, `?N` placeholders). Never interpolate values — including ids
  that look internal — into SQL strings with `format!`.
- Shared read-mostly caches (parsed configs, tokenizer vocabularies, model
  metadata) store `Arc<T>` internally so readers clone the pointer, not the
  data.

## Security

- Signature/token comparisons are constant-time (`subtle::ConstantTimeEq` or
  `hmac::verify_slice`), never `==` on secrets or MACs.

## Testing

- Test everything: all functionality is unit- or property-tested, whichever
  fits. Critical numerical algorithms (optimisers, RoPE, softmax, loss,
  quantisation round-trips, energy accounting) get property tests with
  `proptest` in addition to fixed-vector tests.
- Every `assert!`/`assert_eq!`/`assert_ne!` in a test carries a message.
- CPU tests must pass without CUDA (AGENTS.md). CUDA tests run only through
  `scripts/gpu-run.sh` within the autonomous development allowance (ADR-028).

## Commands

- `cargo nextest run` (never `cargo test`), `cargo clippy -D warnings`,
  `cargo fmt` (AGENTS.md).
- `cargo check -q` — always the quiet flag.
- Ask before running `cargo clean`.
- Resolve all compiler errors and warnings before concluding work.

## Cargo.toml

- Always use workspace dependencies in non-root `Cargo.toml` files. If a
  dependency is missing from the workspace root, look up the latest published
  version first, then add it to the root (ADR-032).
- Edition 2024.
- Version style: `~MAJOR.MINOR` (e.g. `serde = "~1.2"`) for ordinary
  dependencies; exact `=` pins for crates under hardware/framework
  qualification (Burn, `ort`, `burn-onnx`) per ADR-029.
- First-party bans (AGENTS.md, ADR-032): never add `chrono`, `time`, `anyhow`
  or `once_cell` as a direct dependency. Use `jiff` for timestamps, dates and
  time zones, `std::time::Instant`/`Duration` for monotonic measurement,
  `thiserror`/`color-eyre` for errors, `std::sync::OnceLock`/`LazyLock` for
  lazy statics. These crates may appear transitively in the graph; the bans
  target first-party use, enforced by `clippy.toml` (`disallowed-types`/
  `disallowed-methods`) and the global OMP rules, not by failing on
  transitive presence.

## Language

- British English throughout: code, comments, docs, identifiers
  ("optimisation", "artefact", "normalise").
