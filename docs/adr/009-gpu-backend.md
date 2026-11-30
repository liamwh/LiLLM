# ADR-009: GPU backend

- **Status:** Accepted — qualification required
- **Decision date:** 2026-11-30

## Context

The target is one Ampere RTX 3090 with 24 GB VRAM.

## Decision

Use Burn/CubeCL CUDA for GPU training and a supported CPU backend for small reference tests.

## Alternatives considered

WebGPU and Vulkan improve portability; Metal targets Apple hardware; CPU training is slow.

## Consequences and trade-offs

Avoid multi-GPU and multi-backend production support initially. CPU backend agreement is necessary but not sufficient as an independent mathematical oracle.

## Validation / evidence still needed

Check device selection, CUDA driver/toolkit compatibility, actual BF16 execution and CPU/GPU parity.

## References

- [Burn API documentation](https://burn.dev/docs/burn/)
