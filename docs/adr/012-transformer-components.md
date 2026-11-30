# ADR-012: Transformer components

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

The baseline should expose modern architectural choices.

## Decision

Use GQA, QK-Norm, RoPE, pre-RMSNorm, bias-free projections, tied embeddings, full causal attention, standard residuals and no dropout initially. ReLU² candidate default; implement SwiGLU with parameter-matched width. Next-token head.

## Alternatives considered

MHA, untied embeddings, learned positions, LayerNorm, sliding window, residual scaling, logit soft-capping, multi-token prediction and gated token mixing are alternatives/experiments.

## Consequences and trade-offs

GQA may reduce capacity, and tied weights must be counted once. Advanced options are deferred unless affordable.

## Validation / evidence still needed

Causal mask tests, independent tensor math, gradient checks and matched-parameter ablations.

## References

- [nanochat model implementation](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Yang et al., Gated Delta Networks](https://arxiv.org/abs/2412.06464)
