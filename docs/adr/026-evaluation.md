# ADR-026: Evaluation metrics

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Loss alone cannot explain model quality, compute or energy.

## Decision

Track train/validation NLL, perplexity, bits per byte, tokens/sec, estimated FLOPs, tokens/J, loss at matched joules, peak VRAM, held-out story rubric and instruction success. Use equivalent raw text and explicit special-token policy for BPB.

## Alternatives considered

Perplexity alone is tokenizer-dependent; qualitative samples alone are cherry-pickable.

## Consequences and trade-offs

Separate estimated from measured values, GPU from wall joules, and validation from frozen test. Record fixed prompts and seeds.

## Validation / evidence still needed

Validate metric formulae against known examples and comparable raw bytes; include generated samples without cherry-picking.

## References

- [Microsoft AI, Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)
- [Akhtar et al., When Does Muon Actually Win?](https://arxiv.org/abs/2610.21555)
- [Eldan and Li, TinyStories](https://arxiv.org/abs/2305.07759)
