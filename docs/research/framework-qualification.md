# Framework qualification report (Burn 0.22.1)

Status: **CPU gates executed on the development machine; CUDA gates not executed
(blocked).** This report is updated as evidence is produced; every claim names the
command that produced it. No GPU job was run during implementation: the project
tariff, wall measurement/bound and run budget were not approved, and the RTX 3090 on
the host was occupied by unrelated inference workloads that must not be disturbed.
That approval requirement has since been replaced by the autonomous development
allowance (ADR-028 owner amendment, 2026-11-30); see the next actions below.

## Environment (gate: Environment)

| Item | Value | Evidence |
|---|---|---|
| Date | 2026-11-30 | — |
| OS / kernel | Linux 7.0.0-43-generic (NixOS host) | `uname -a` |
| CPU | 32 logical cores, 182 GB RAM | `nproc`, `free -g` |
| Rust | 1.99.1 (`rust-toolchain.toml`; rustup and nixpkgs agree) | `rustc --version` |
| Burn | 0.22.1 (features `std`, `optim`, `flex`, `autodiff`; optional `cuda` compiled, not executed) | `Cargo.lock` |
| CubeCL | 0.11.4 | `Cargo.lock` |
| CPU backend | Burn flex (`Device::flex()`): pure Rust; reports F32, F64, F16, BF16 dtype support | spike program, see below |
| GPU | NVIDIA GeForce RTX 3090, 24 GB, UUID `GPU-133af6bf-0792-08b7-03ba-2e4df118ca39`, compute capability 8.6 | `nvidia-smi --query-gpu=...` |
| Driver | 595.99.02 | `nvidia-smi` |
| CUDA toolkit (host) | 13.0 (nvcc V13.0.88); nixpkgs shell offers 13.5 | `nvcc --version`, `nix eval nixpkgs#cudaPackages.cudatoolkit.version` |
| GPU occupancy at qualification time | 21.3 GB / 24 GB used by unrelated processes (`strata`, `strata-vision`, desktop); 0 % utilisation, 24 W | `nvidia-smi --query-compute-apps`, `--query-gpu` |
| Native BF16 support (CPU) | `Device::flex().supports_dtype(DType::BF16) == true`; a BF16 matmul ran | spike output |
| Native BF16 support (CUDA) | **not tested** | — |

Spike (`/tmp/spike`, Rust 1.99.1, Burn 0.22.1, flex): tied-parameter module with
`Param<Tensor<2>>` fields, `#[derive(Module)]`, forward with batched matmul and
`softmax`, `loss.backward()`, `GradientsParams::from_grads`, custom `Optimizer`
(`RecordState` implemented by hand) through `ModuleOptimizer::with_group`, burnpack
save/load restoring `ParamId`s, optimiser record round trip, BF16 cast + matmul,
`jiff` timestamps, `rusqlite` 0.43 (SQLite 3.54.1). Observed: embedding gradient
non-zero and finite; AdamW first step moved a parameter by ≈ lr; record reload kept
the parameter id (`loaded emb id equal? true`).

## Forward (gate: Forward)

See `cargo nextest run -p lillm-core` results in `docs/implementation-status.md`.
CPU FP32 versus f64 oracles: recorded there. CUDA FP32/BF16: **not run**.

## Backward (gate: Backward)

Finite differences and tied-weight gradient tests: see `lillm-core` tests. CUDA: **not run**.

## Optimisation (gate: Optimisation)

Reference AdamW/Muon versus f64 independent implementations and Burn native
`AdamWConfig`/`MuonConfig`: see `lillm-train` tests. "Small updates persist under
BF16 compute": **not verified** (requires CUDA BF16 kernels; the CPU flex backend
upcasts, so the test would not measure the kernel behaviour of interest).

## Stability (gate: Stability)

Finite checks, masked reductions, extreme logits, fully masked rows: `lillm-core` tests.

## Checkpoint (gate: Checkpoint)

CPU exact resume parity: `lillm-train` tests (interrupted vs uninterrupted).
CUDA bounded resume parity: **not run**.

## Throughput (gate: Throughput)

CPU: `lillm benchmark --device cpu` on the Micro/Tiny profiles (see status matrix).
CUDA tokens/s, joules/token, VRAM and step-time decomposition: **not run**. Projected
cost with uncertainty is therefore not available for the GPU; no number here is a
prediction.

## Export qualification (§1.4.1)

ONNX: explicit Rust graph builder validated in ONNX Runtime 1.27.1 (`ort`
2.0.0-rc.15, CPU execution provider, `-ngl`-free). `burn-onnx` 0.22.0 capture
attempt: recorded in `lillm-inference` docs/tests. GGUF: validated with nixpkgs
`llama-cpp` 1.1.0 (build 12359, commit `b1b770d`) on CPU (`-ngl 0`). Details and
parity numbers: `lillm-inference` tests and `docs/implementation-status.md`.

## Blockers and next actions

1. Run the CUDA gates through the bootstrap GPU lease and ledger, within the
   EUR 1.50 development allowance and the five-minute per-invocation limit. Compile
   first (compilation needs no approval and no allowance):
   `nix develop .#cuda -c cargo nextest run -p lillm-core --features cuda --no-run`,
   then run:
   `nix develop .#cuda -c scripts/gpu-run.sh --label qualify -- cargo nextest run -p lillm-core --features cuda`.
2. GPU occupancy: the 3090 currently holds ~21 GB for the Strata workload. The
   owner permits stopping it for LiLLM training (ADR-028); anything else on the GPU
   must not be disturbed, so smoke tests otherwise need to fit alongside it.
3. Research-scale runs and spend beyond the allowance still need an owner-approved
   tariff, wall measurement/bound, attribution policy and run budget
   (`lillm energy approve ...`, `lillm qualify --device cuda --max-cost-eur <approved-cap>`).
