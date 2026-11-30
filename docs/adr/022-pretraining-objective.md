# ADR-022: Pre-training objective

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Learn autoregressive next-token prediction from random weights.

## Decision

Use numerically stable cross-entropy, causal masks and shifted target sequences, with documented padding/document boundary loss policies. Multi-token prediction optional.

## Alternatives considered

Masked-language modelling is a different objective; multi-token prediction increases complexity.

## Consequences and trade-offs

Use FP32 sensitive reductions, correct denominator and EOS handling. No pretrained initialisation.

## Validation / evidence still needed

Compare against hand-calculated log-softmax and targets, causality and single-batch overfitting.

## References

- [Karpathy, nanochat source](https://github.com/karpathy/nanochat)
