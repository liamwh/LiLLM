# ADR-030: Educational implementation boundary

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

The project should teach how models learn, not reinvent a production tensor engine.

## Decision

Own tokenizer, model composition, attention, RoPE, RMSNorm, MLP, loss, optimisers, schedules, training, post-training, quantisation, sampling and cache reference implementations. Delegate production tensor operations/autodiff, GPU allocation/matmul and chart rendering. Separate tiny scalar autodiff exercise.

## Alternatives considered

Ready-made transformer hides core learning; full custom GPU framework expands scope excessively.

## Consequences and trade-offs

Document maths above Rust functions with shapes, numerical assumptions and references. Retain readable references before optimising.

## Validation / evidence still needed

Independent numerical tests, CPU/GPU parity and a guided learning narrative; require user approval before substantial compute.

## References

- [Burn API documentation](https://burn.dev/docs/burn/)
- [Adito, Training a Language Model End-to-End in Rust: An Experience Report](https://arxiv.org/abs/2609.25008)
- [Karpathy, nanochat source](https://github.com/karpathy/nanochat)
