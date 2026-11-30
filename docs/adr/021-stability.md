# ADR-021: Initialisation and stability

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Silent training failure and instability must be observable.

## Decision

Seeded random initialisation, depth-aware residual-init candidate, global gradient norm monitoring/clipping, finite checks, sampled activation statistics and explicit failure records. Activation gradient clipping is MAI-inspired optional work if Burn supports correct backward intervention.

## Alternatives considered

Automatic LR reduction hides experimental failures; no clipping or global-only clipping is a useful baseline.

## Consequences and trade-offs

No silent hyperparameter changes or fabricated recovery. Recovery restores a validated checkpoint and records the interruption.

## Validation / evidence still needed

Finite differences, pathological input tests, injected NaNs, gradient flow and failure recovery.

## References

- [Microsoft AI, Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)
- [Adito, Training a Language Model End-to-End in Rust: An Experience Report](https://arxiv.org/abs/2609.25008)
- [nanochat model implementation](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py)
