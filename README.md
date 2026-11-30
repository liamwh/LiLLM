# LiLLM

**Little model. Large lessons.**

An educational language model laboratory, built from random weights in Rust on one NVIDIA RTX 3090 (24 GB), with a hard **€15 total project electricity budget**.

LiLLM explores the complete lifecycle: data preparation, byte-level BPE, transformer mathematics, pre-training, optimisation, evaluation, post-training, quantisation, generation and interpretability. The aim is understanding, not a production assistant or competitive benchmark score.

> Repository status: **bootstrap only**. All 30 architectural decisions have been accepted; no model, trainer, web application, benchmark or budget enforcement is implemented yet. No training has been run. The implementation specification will be supplied separately.

## Design principles

- Rust for all ML algorithms and computation orchestration; no Python training dependency.
- SvelteKit, TypeScript, TailwindCSS, Effect TS and Effect Schema for LiLLM Studio; Apache ECharts for interactive visualisation.
- Implement the educational algorithms ourselves, using Burn for tensors, production autodiff and CUDA kernels, subject to qualification.
- Prefer transparent mathematics and independent correctness tests before optimising.
- Train from random initialisation; pin data, dependencies and experiment provenance.
- Compare research ideas under matched energy and tuning budgets, not merely equal tokens.
- Stop before the project-wide €15 limit; planned expenditure €12, locked contingency €3. Agents may spend up to €1.50 of the planned amount on bounded GPU development tests (ADR-028); all other spend needs owner approval.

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
| `docs/learning` | Future executable learning guide |
| `tests` | Cross-crate and end-to-end testing placeholders |
| `nix` | Future Nix flake and service configuration notes |

## Research direction

TinyStories is the initial corpus; the main baseline is a nanochat/Qwen-inspired decoder-only transformer with GQA, QK-Norm, RoPE, RMSNorm and tied embeddings. ReLU² and SwiGLU are comparison candidates. AdamW is the reference optimiser; hybrid Muon + AdamW is the preferred candidate. MAI Base 2 informs joint learning-rate/weight-decay searches and stability diagnostics. WSD scheduling allows flexible training horizons.

The scaling ladder uses tiny engineering fixtures, then roughly 4M, 8M and 14M models. Exact parameter counts, optimal hyperparameters and GPU performance are unverified. Small models are not expected to be capable general-purpose assistants.

## Getting started

Extract the archive, enter `lillm/` and initialise Git if desired:

```sh
git init
```

Read the [ADR register](docs/adr/README.md) and [research bibliography](docs/research/README.md). The Cargo manifests describe an empty, dependency-free library workspace; source files are explicit placeholders, not functional implementations. Frontend package metadata is deliberately minimal. The agent will select and pin compatible dependencies and generate lockfiles and the Nix flake during implementation. Do not start a GPU job from this scaffold.

## Licence

Original source code is licensed under Apache-2.0; see [LICENSE](LICENSE). Dataset, dependency and exported model terms must be reviewed separately before redistribution.
