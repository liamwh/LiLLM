{
  description = "LiLLM - Little model. Large lessons. A local language-model research laboratory.";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    let
      # Rust toolchain version pinned in rust-toolchain.toml; nixpkgs must provide it.
      toolchainVersion = "1.99.1";
      lib = nixpkgs.lib;
    in
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        isLinux = system == "x86_64-linux" || system == "aarch64-linux";
        llvmPackages = pkgs.llvmPackages;
        # Permit CUDA EULA packages only in the opt-in toolchain package set.
        cudaPackages = (import nixpkgs {
          inherit system;
          config.allowUnfreePredicate = pkg:
            lib.any (license: (license.shortName or "") == "CUDA EULA")
              (lib.toList (pkg.meta.license or []));
        }).cudaPackages;
        llamaCpp = pkgs.llama-cpp;
        llamaProbe = pkgs.runCommandCC "lillm-llama-validate-12359" {
          buildInputs = [ llamaCpp ];
        } ''
          mkdir -p "$out/bin"
          "$CXX" -std=c++20 -O2 \
            -I${lib.getDev llamaCpp}/include -L${llamaCpp}/lib \
            -Wl,-rpath,${llamaCpp}/lib \
            '-DLILLM_LLAMA_BACKENDS="${llamaCpp}/bin"' \
            ${./crates/lillm-inference/native/llama-validate.cpp} \
            -lllama -lggml -lggml-base -o "$out/bin/lillm-llama-validate"
        '';
        llamaTools = pkgs.symlinkJoin {
          name = "lillm-llama-tools-12359";
          paths = [ llamaProbe llamaCpp ];
        };

        # Tooling shared by the CPU and CUDA shells. onnxruntime and llama.cpp are
        # the independent export validators (CPU execution providers only);
        # cargo-nextest, cargo-deny and sqlx-cli are the governance tools (ADR-032).
        common = [
          pkgs.rustc
          pkgs.cargo
          pkgs.rustfmt
          pkgs.clippy
          pkgs.rust-analyzer
          pkgs.cargo-nextest
          pkgs.cargo-deny
          pkgs.sqlx-cli
          pkgs.bun
          pkgs.onnxruntime
          llamaTools
          pkgs.pkg-config
          pkgs.git
          pkgs.curl
        ] ++ lib.optionals isLinux [ pkgs.mold pkgs.python3 ];

        commonEnv = {
          ORT_DYLIB_PATH = "${pkgs.onnxruntime}/lib/libonnxruntime${pkgs.stdenv.hostPlatform.extensions.sharedLibrary}";
          LILLM_LLAMA_CPP_BIN = "${llamaTools}/bin";
          RUSTFLAGS = lib.optionalString isLinux "-C link-arg=-fuse-ld=mold";
        };

        cpuShell = pkgs.mkShell {
          name = "lillm-cpu";
          packages = common;
          env = commonEnv // {
            LILLM_DOC = "CPU dev shell: cargo build/test run on the Burn flex CPU backend; the cuda feature is off.";
          };
          shellHook = ''
            echo "LiLLM CPU shell: rustc ${pkgs.rustc.version}, bun ${pkgs.bun.version}"
            echo "  ORT_DYLIB_PATH=$ORT_DYLIB_PATH"
            echo "  LILLM_LLAMA_CPP_BIN=$LILLM_LLAMA_CPP_BIN"
            if [ "$(rustc --version | cut -d' ' -f2)" != "${toolchainVersion}" ]; then
              echo "warning: nixpkgs rustc $(rustc --version) differs from pinned ${toolchainVersion}"
            fi
          '';
        };

        # The supervised CLI uses Linux process and lease primitives. Studio is
        # a separately built static directory supplied to `lillm serve`.
        backend = pkgs.rustPlatform.buildRustPackage {
          pname = "lillm";
          version = "0.1.0";
          src = self;
          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [ "-p" "lillm-cli" ];
          env.SQLX_OFFLINE = "true";
          nativeBuildInputs = [ pkgs.makeWrapper pkgs.pkg-config ];
          # Worker and export verification are run explicitly with nextest.
          doCheck = false;
          postFixup = ''
            wrapProgram "$out/bin/lillm" \
              --set-default ORT_DYLIB_PATH "${commonEnv.ORT_DYLIB_PATH}" \
              --set-default LILLM_LLAMA_CPP_BIN "${commonEnv.LILLM_LLAMA_CPP_BIN}"
          '';
          meta = {
            mainProgram = "lillm";
            license = lib.licenses.asl20;
            platforms = lib.platforms.linux;
          };
        };

        # CUDA shell for the RTX 3090 (Ampere, sm_86). The NVIDIA driver is NOT
        # provided by this shell and is never replaced: it must already be installed
        # on the host (NixOS `hardware.nvidia` or the vendor driver). CubeCL loads
        # libcuda from the driver at run time and uses NVRTC/PTX from the toolkit.
        cudaShell = pkgs.mkShell {
          name = "lillm-cuda";
          packages = common ++ (with cudaPackages; [
            cudatoolkit
            cuda_nvrtc
            cuda_cudart
          ]);
          env = commonEnv // {
            CUDA_PATH = cudaPackages.cudatoolkit;
            LILLM_DOC = "CUDA dev shell: build with --features cuda; requires a working NVIDIA driver on the host.";
          };
          shellHook = ''
            echo "LiLLM CUDA shell: ${cudaPackages.cudatoolkit.version} (toolkit); driver must be provided by the host"
            echo "  compile only: cargo nextest run -p lillm-core --features cuda --no-run"
            echo "  bounded GPU execution: scripts/gpu-run.sh (see ADR-028)"
          '';
        };
      in
      {
        devShells = {
          default = cpuShell;
          cpu = cpuShell;
        } // lib.optionalAttrs isLinux { cuda = cudaShell; };
      } // lib.optionalAttrs isLinux {
        packages.default = backend;
      })
    // {
      # NixOS service units for the control plane and the independent worker are
      # defined in nix/lillm-services.nix and exposed as a NixOS module.
      nixosModules.lillm = import ./nix/lillm-services.nix { inherit self nixpkgs; };
      nixosModules.default = self.nixosModules.lillm;
    };
}
