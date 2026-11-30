# Working on LiLLM

This repository implements `spec.md` (LiLLM — Little model. Large lessons.). Read `README.md`, `docs/adr/README.md` and the applicable ADRs before changing code. `docs/implementation-status.md` is the authoritative traceability matrix; update it when behaviour or evidence changes.

Read `docs/rust-guidelines.md` before writing or reviewing Rust. `scripts/check.sh` is the CPU-only gate (rustfmt, clippy `-D warnings`, `cargo deny`, nextest, plus advisory markdownlint and file-size reports); it never runs GPU tests. Project OMP rules live in `.omp/rules/`.

- Treat accepted decisions as constraints; document proposed changes in an ADR before proceeding.
- ML application code must be Rust (Burn 0.22.1 for tensors, autodiff and devices). Frontend uses SvelteKit, TypeScript, TailwindCSS, Effect and Effect Schema. No handwritten CSS in Svelte components unless genuinely necessary and justified. No Python training or inference dependency; TypeScript is approved for presentation only.
- Do not claim a placeholder, unexecuted test, skipped CUDA check or synthetic chart is a working feature or measured result. Unsupported optional functionality is absent or an explicit error, never a clickable fake.
- Project electricity ceiling: **EUR 15.00 total, EUR 12.00 planned, EUR 3.00 locked reserve** (ADR-028, revision 2). All project electricity counts, including development tests, data preparation, failed runs and shutdown. Do not start paid GPU experiments without an approved budget and verified energy-accounting strategy (owner-approved tariff and wall meter or conservative bound). No competing GPU jobs without explicit coordination; never stop or reconfigure existing GPU workloads.
- Qualify Burn/CUDA on the actual hardware before committing to expensive training. Verify gradient flow and numerical correctness independently (f64 oracles, finite differences). CPU tests must pass without CUDA.
- Keep mathematical documentation above significant Rust functions: equations, dimensions, assumptions, source references and numerical stability considerations.
- Prefer complete, tested reference algorithms before fused optimisations. No arbitrary changes to experiment parameters during recovery.
- Validate API and SSE payloads at the TypeScript runtime boundary with Effect Schema; keep generated API types and schemas consistent.
- Keep generated datasets, checkpoints, weights, credentials, experiment logs and build output out of Git (`$LILLM_HOME`). Commit dependency lockfiles once generated.
- Use `cargo nextest run` (never `cargo test`), `cargo clippy -D warnings`, `cargo fmt`; Bun (never npm/yarn/pnpm/node) for the frontend; `jiff` for time, `thiserror` for errors (`chrono`, `time`, `anyhow`, `once_cell` are banned).
- Dependency governance (ADR-032): all dependencies and feature selections live in `[workspace.dependencies]`; member crates inherit them with `x.workspace = true`. Never add an inline dependency or a crate outside the approved list without an ADR and owner approval. SQLite access is SQLx only (no rusqlite/SeaORM/Diesel); use `sqlx::query!`/`query_as!` with committed `.sqlx/` metadata (`cargo sqlx prepare`) where practical. Dataset downloads use `hf-hub`. Randomness uses `rand_chacha::ChaCha20Rng` explicitly. Money, energy, power, token, parameter and step counts are checked integer newtypes.
- Unsafe code is forbidden everywhere except the single audited memory-mapping boundary in `lillm-data` (ADR-031); never relax another crate.
- Testing: `proptest` for property-based tests, `approx` for tolerance assertions, `wiremock` for HTTP tests, `assert_cmd`/`predicates` for CLI tests, `criterion` for microbenchmarks, `tempfile` for fixtures. Use independent f64 oracles, never the production implementation compared with itself.
- Report evidence, limitations and any decisions not approved by the owner. Never fabricate results.
