# ADR-008: ML framework

- **Status:** Accepted — qualification required
- **Decision date:** 2026-11-30

## Context

Training correctness and efficiency matter more than a framework feature list.

## Decision

Use Burn conditionally. First qualify CPU/CUDA forward and backward, finite differences, gradient flow, BF16/FP32 behaviour, AdamW/Muon, checkpoint recovery and throughput. Use tch-rs/LibTorch as fallback if needed; Candle is another candidate.

## Alternatives considered

Candle is Rust-native and strong for model interoperability; tch-rs uses mature C++ LibTorch without Python training code. No simultaneous general framework abstraction.

## Consequences and trade-offs

Burn is not yet validated on the target machine. The Rust LM experience report documents silent gradient/performance defects; treat those as risks, not proof of present defects.

## Validation / evidence still needed

Document tolerances, verify nonzero gradients on a controlled fixture where expected, check every parameter group, and measure tokens/J before approving full training.

## References

- [Burn API documentation](https://burn.dev/docs/burn/)
- [Adito, Training a Language Model End-to-End in Rust: An Experience Report](https://arxiv.org/abs/2609.25008)
