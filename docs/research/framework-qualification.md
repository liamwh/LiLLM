# Framework qualification report (Burn 0.22.1)

Status: **CPU gates executed on the development machine; CUDA gates not executed
(blocked).** This report is updated as evidence is produced; every claim names the
command that produced it. No GPU job was run during implementation: the project
tariff, wall measurement/bound and run budget were not approved, and the RTX 3090 on
the host was occupied by unrelated inference workloads that must not be disturbed.
ADR-028 now permits bounded qualification without prior approval for each
invocation. The results below are unchanged.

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
`jiff` timestamps. The embedding gradient was nonzero and finite; the first
AdamW step moved a parameter by about the learning rate; reloading retained
the parameter ID (`loaded emb id equal? true`). This scratch program does not
qualify the project optimiser or full resume.

## Forward (gate: Forward)

See `cargo nextest run -p lillm-core` results in `docs/implementation-status.md`.
CPU FP32 versus f64 oracles: recorded there. CUDA FP32/BF16: **not run**.

## Backward (gate: Backward)

Finite differences and tied-weight gradient tests: see `lillm-core` tests. CUDA: **not run**.

## Optimisation (gate: Optimisation)

The CPU AdamW vector and Muon matrix tests compare against independent f64
oracles. The CPU CLI fixture trains AdamW under a supervised worker. The scratch
CPU BF16 matmul does not qualify CUDA BF16 kernels or FP32 master updates.

## Stability (gate: Stability)

Finite checks, masked reductions, extreme logits, fully masked rows: `lillm-core` tests.

## Checkpoint (gate: Checkpoint)

CPU dense AdamW and variable-depth Muon engine tests reproduce every recorded
loss, final weight and optimiser state across an interrupted accumulation.
The CLI/worker fixture loads its persisted initial and terminal checkpoints.
CUDA resume and interrupted CLI parity are not verified.

## Throughput (gate: Throughput)

No verified project benchmark on CPU or CUDA. No tokens/s, joules/token,
peak VRAM, step-time breakdown or projected physical cost is reported.

## Export qualification (§1.4.1)

The pinned CPU shell passed all four `lillm-inference --test portable_exports`
tests using ONNX Runtime 1.27.1 and llama.cpp 1.1.0, build 12359, commit `b1b770d`.
See the [evidence matrix](../implementation-status.md) for graph coverage,
native/independent parity and GGUF results. This does not qualify Burn ONNX capture
or establish GPU throughput.

## Blockers and next actions

1. `scripts/gpu-run.sh --status` refused admission: `LILLM_HOME` is unset, and
   neither the system nor user worker unit is registered. No ledger was created
   and no GPU compute started. A read-only probe identified the RTX 3090,
   driver 595.99.02, compute capability 8.6 and 2530 MiB of free VRAM.
2. The opt-in smoke test compiled without running:

   ```sh
   SQLX_OFFLINE=true cargo nextest run --locked --offline --no-run \
     -p lillm-core --features cuda -E 'test(cuda_fp32_dense_forward_and_backward_parity)'
   ```

   Before SQLx cutover, after verifying the shared state and remaining allowance,
   run that test under `scripts/gpu-run.sh`:

   ```sh
   scripts/gpu-run.sh --label cuda-fp32 -- \
     cargo nextest run --locked -p lillm-core --features cuda --run-ignored only \
     -E 'test(cuda_fp32_dense_forward_and_backward_parity)'
   ```

   After cutover, use the production accounting path, not bootstrap.
3. If Strata occupies the device, pass `--pause-strata` to the bootstrap
   wrapper on Zeus. It pauses only previously running Strata units and
   restores them when the managed computation ends. Do not disturb other
   GPU workloads.
4. Research-scale runs and spend beyond the allowance still need an
   owner-approved tariff, wall measurement or bound, attribution policy and
   run budget.
