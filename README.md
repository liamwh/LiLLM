# LiLLM

**Little model. Large lessons.**

An educational language model laboratory, built from random weights in Rust on one NVIDIA RTX 3090 (24 GB), with a hard **€15 total project electricity budget**.

LiLLM explores the complete lifecycle: data preparation, byte-level BPE, transformer mathematics, pre-training, optimisation, evaluation, post-training, quantisation, generation and interpretability. The aim is understanding, not a production assistant or competitive benchmark score.

> The CPU worker has run the random-init training pipeline, checkpoint restart,
> held-out evaluation and model exports on local fixtures. Studio, physical
> electricity accounting and CUDA training are not yet verified. See the
> [acceptance matrix](docs/implementation-status.md) for what has actually run.

## Design principles

- Rust for all ML algorithms and computation orchestration; no Python training dependency.
- SvelteKit, TypeScript, TailwindCSS, Effect TS and Effect Schema for LiLLM Studio; Apache ECharts for interactive visualisation.
- Implement the educational algorithms ourselves, using Burn for tensors, production autodiff and CUDA kernels, subject to qualification.
- Prefer transparent mathematics and independent correctness tests before optimising.
- Train from random initialisation; pin data, dependencies and experiment provenance.
- Compare research ideas under matched energy and tuning budgets, not merely equal tokens.
- Electricity cap: EUR 15 total, EUR 12 planned, EUR 3 locked reserve. The planned amount includes EUR 1.50 for autonomous GPU development. See [ADR-028](docs/adr/028-energy-budget.md) for admission, accounting and owner approvals.

## Architecture

```mermaid
flowchart TD
  UI[LiLLM Studio: SvelteKit / Effect / ECharts] -->|REST + SSE| API[Axum control plane]
  CLI[CLI] --> API
  API -->|Durable job control| W[Independent training worker]
  W --> M[Model / optimisers / Burn CUDA]
  M --> GPU[RTX 3090]
  W --> DATA[Memory-mapped token shards]
  W --> MET[JSONL metrics and checkpoints]
  API --> DB[SQLite registry and energy ledger]
  GPU --> NVML[NVML telemetry]
  NVML --> MET
  WALL[Wall meter or verified power bound] --> DB
```

The web server and worker are separate lifecycle boundaries. Model architecture and training algorithms are shared with inference. Static frontend assets will be served by Rust. Browser closure must not interrupt training.

## Repository map

| Path | Purpose |
| --- | --- |
| `crates/lillm-core` | Model composition, mathematics, config, reference algorithms |
| `crates/lillm-data` | Dataset, tokenizer, shards, batching |
| `crates/lillm-train` | Training, optimisation, post-training, checkpointing and worker |
| `crates/lillm-inference` | Generation, KV cache, quantisation and exports |
| `crates/lillm-telemetry` | NVML, metrics and energy accounting |
| `crates/lillm-server` | Axum control plane, registry, API and SSE |
| `crates/lillm-cli` | Command-line interface and automation |
| `frontend` | LiLLM Studio |
| `configs` | Future reproducible model and run configurations |
| `experiments` | Experiment notes, no generated results committed |
| `docs/adr` | [30 approved architecture decisions](docs/adr/README.md) |
| `docs/rust-guidelines.md` | Rust coding guidelines (ADRs take precedence) |
| `docs/research` | [Research and official references](docs/research/README.md) |
| `docs/learning` | [Executable learning guide](docs/learning/README.md) |
| `tests` | Cross-crate and end-to-end testing placeholders |
| `nix` | [Development shells, Linux backend package and NixOS services](nix/README.md) |

## Research direction

TinyStories is the initial corpus; the main baseline is a nanochat/Qwen-inspired decoder-only transformer with GQA, QK-Norm, RoPE, RMSNorm and tied embeddings. ReLU² and SwiGLU are comparison candidates. AdamW is the reference optimiser; hybrid Muon + AdamW is the preferred candidate. MAI Base 2 informs joint learning-rate/weight-decay searches and stability diagnostics. WSD scheduling allows flexible training horizons.

The scaling ladder uses tiny engineering fixtures, then roughly 4M, 8M and 14M models. Exact parameter counts, optimal hyperparameters and GPU performance are unverified. Small models are not expected to be capable general-purpose assistants.

## Getting started

Use `nix develop` for CPU development and `nix develop .#cuda` for the CUDA toolchain.
The [ADR register](docs/adr/README.md) records the design. The
[implementation status](docs/implementation-status.md) records tested commands
and remaining acceptance gates.

### Reproduce the CPU worker fixture

```sh
SQLX_OFFLINE=true cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(=cpu_fixture_through_cli_worker)' --no-capture
```

The fixture starts the real `lillm worker` in a temporary state directory.
It imports the committed corpus, trains its tokenizer, prepares token shards,
trains a random-init dense model with AdamW, checks held-out metrics against
an independent calculation, and generates text from the saved checkpoint.
Its ledger exercises admission and settlement under test terms; the charges
are not a physical electricity measurement.
Continue with the [17 learning chapters](docs/learning/README.md). Each uses
an executable fixture or an explicit source-level exercise.

For regular runs, initialise an absolute `LILLM_HOME` with `lillm init`, activate
the project ledger with `lillm-activate-energy-ledger`, and configure an
approved energy source before submitting compute. Start `lillm worker` in a
separate terminal. After the dataset and tokenizer jobs finish,
`lillm data inspect <dataset-id> --tokenizer <tokenizer-id>` prints the frozen
split digests, vocabulary size and context length for the training TOML.
Register the recipe with `lillm run create --config run.toml --dataset <dataset-id>
--tokenizer <tokenizer-id>`, then pass its run ID to `lillm train pretrain
--config run.toml --run <run-id>`. Use `lillm job logs <job-id>` for metrics and
`lillm job logs <job-id> --stream samples` for generated text.

### GPU development on Zeus

Compile with CUDA or inspect capabilities without approval. Set `LILLM_HOME`
to the existing project state directory before starting a CUDA worker, checking
bootstrap status or activating the SQLx ledger. With the NixOS module, use the
same path as `services.lillm.home`. An explicit CUDA-worker `--home` must
resolve to the same directory. Do not select or initialise another home if the
historical ledger or outstanding reservations cannot be located.

Before SQLx cutover, `scripts/gpu-run.sh --status` shows the bootstrap allowance.
`scripts/gpu-run.sh --label cuda-smoke -- COMMAND` runs a bounded test under the
shared lease. Use `--pause-strata` only when an authorised run needs the
device freed. Once the production worker is ready, run
`cargo run -p lillm-cli --bin lillm-activate-energy-ledger` with that same
`LILLM_HOME`. Activation imports history and retires bootstrap permanently.

Only Zeus's Strata services may be gracefully paused for authorised LiLLM GPU
work. Restore previously running services after success, failure or
cancellation. See the [qualification report](docs/research/framework-qualification.md)
before running a CUDA test.

## Development tooling

Git hooks run under [prek](https://prek.j178.dev/). After cloning:

```sh
bun install    # installs root tooling (Biome) and the hooks
just hooks-install
```

`.pre-commit-config.yaml` covers secret scanning (ripsecrets), cross-platform path safety, conflict-marker/whitespace hygiene, TOML/YAML parsing, JSON formatting (Biome), Markdown lint, `Cargo.lock` consistency, `rustfmt`, targeted `clippy` and the Nix flake once `flake.nix` exists. `just` lists the recipes; `just hooks-run-all` checks every file.

### Commits and releases (Cocogitto)

[Cocogitto](https://github.com/cocogitto/cocogitto) (`brew install cocogitto`) enforces Conventional Commits and owns versioning. `cog.toml` defines the allowed scopes (crate names, `frontend`, `docs`, `adr`, `nix`, `tooling`, …). The `cog-verify` hook checks each commit message and `cog-check` checks the pushed history. Write messages as `feat(core): add rotary embeddings`, or use `just commit feat "add rotary embeddings" core`.

`cog bump --auto` derives the next semver from commit types, rewrites the workspace version in `Cargo.toml`, refreshes `Cargo.lock`, updates `CHANGELOG.md` and tags `vX.Y.Z`. It never pushes; review, then push the commit and tag. Preview with `just release-dry-run`.

## Licence

Original source code is licensed under Apache-2.0; see [LICENSE](LICENSE). Dataset, dependency and exported model terms must be reviewed separately before redistribution.
