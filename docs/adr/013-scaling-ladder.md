# ADR-013: Scaling ladder

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Small engineering fixtures need not generate coherent English; larger research models may.

## Decision

Micro 50–100K for correctness; Tiny ~1.25M for pipeline; Small ~3.9M for research; Medium ~8M for validation; Base ~14M for main training. Targets are approximate total unique trainable parameters, not guaranteed model shapes. Practical contexts 32–64, 128, 256, 256–512 and 512 respectively.

## Alternatives considered

One large model simplifies comparisons but loses learning across scales; using a 1M result as universal evidence is unsafe.

## Consequences and trade-offs

Compute exact counts and choose compatible widths/vocabulary; micro may use a separate fixture tokenizer. Use common tokenizer, context and held-out text for controlled scaling comparisons.

## Validation / evidence still needed

Report counts including embeddings and compare equal-token, equal-compute and equal-energy runs where budget permits.

## References

- [Eldan and Li, TinyStories](https://arxiv.org/abs/2305.07759)
- [Hoffmann et al., Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
