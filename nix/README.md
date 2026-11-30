# Nix environment

The approved environment is a root Nix flake with a locked nixpkgs input, Rust toolchain, compatible CUDA dependencies and Bun. Native NixOS services will manage the control plane and worker separately. The actual `flake.nix` and `flake.lock` are deferred until compatibility is established on the target machine. No assumed CUDA/toolchain versions are embedded here.
