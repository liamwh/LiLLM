# Nix environment

The flake (`flake.nix`, locked in `flake.lock`) provides CPU and Linux CUDA
development shells, a Linux CPU backend package, and a NixOS module for the
supervised control plane and worker. Nothing here changes the host driver or
NixOS configuration automatically.

```sh
nix develop                 # CPU shell: rustc 1.99.1, cargo, clippy, rustfmt, cargo-nextest, bun,
                            # onnxruntime (ORT_DYLIB_PATH), llama.cpp validators (LILLM_LLAMA_CPP_BIN)
nix develop .#cuda          # Linux only: adds cudaPackages cudatoolkit / nvrtc / cudart
nix develop -c cargo nextest run -p lillm-core
```

`nix build` builds the Linux CPU backend. `result/bin/lillm` runs the CLI,
HTTP server and worker, and the same output contains the ledger cutover tool.
The backend package does not contain Studio. Pass a separately built static
directory to `lillm serve --studio /path/to/build`.

Pinned inputs (see `flake.lock`): nixpkgs `e713fda5ec9fad59317d86214b1ee646a11896ea`
(2026-11-29), `flake-utils` `cd489559845d81f673a12885576016c65cbe9363`.

| Component | nixpkgs package | Version |
|---|---|---|
| Rust | `rustc`, `cargo` | 1.99.1 (matches `rust-toolchain.toml`) |
| Test runner | `cargo-nextest` | 0.9.151 |
| Frontend runtime | `bun` | 1.4.4 |
| ONNX Runtime (export validator, CPU EP) | `onnxruntime` | 1.27.1 |
| llama.cpp (GGUF validator, `-ngl 0`) | `llama-cpp` | 1.1.0 (build 12359, commit `b1b770d`) |
| CUDA toolkit (CUDA shell only) | `cudaPackages.cudatoolkit` | 13.5 |

## Host driver requirements (CUDA shell)

CubeCL's CUDA backend loads `libcuda.so` from the installed NVIDIA driver at run time
and uses NVRTC/PTX from the toolkit at build or JIT time. The RTX 3090 development
machine used driver 595.99.02 (CUDA 13.0 capable). The toolkit major version must not
exceed what the driver supports. Installing or upgrading the driver is an owner action
(`hardware.nvidia` on NixOS) and is never performed by LiLLM tooling.

## CPU-only macOS

The CPU development shell evaluates for `aarch64-darwin` and `x86_64-darwin`.
The supervised CLI and the worker package are Linux-only. The `nvml` feature
requires an NVIDIA driver.

## Services (NixOS)

`nixosModules.lillm` (`nix/lillm-services.nix`) defines `services.lillm` with two
systemd units:

```nix
services.lillm = {
  enable = true;
  home = "/var/lib/lillm";
  bind = "127.0.0.1:8080";
};
```

The module uses the Linux CPU package by default. To serve a separate Studio
build, set `extraServerArgs = [ "--studio" "/path/to/build" ];`. `home` must
name this project's existing accounting state; enabling the units does not
reconcile electricity history or authorise new physical work.

- `lillm-server.service`: `lillm serve --bind 127.0.0.1:8080` — may restart freely.
- `lillm-worker.service`: `lillm worker` — owns every budgeted job and the GPU lock;
  `TimeoutStopSec` gives the worker time to checkpoint and release its reservation.

Remote access uses an SSH tunnel to the loopback port; the module never opens a
firewall port by default.
