# ADR-017: Optimiser

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Modern research suggests Muon can improve convergence per token, but small-model kernel overhead may reverse runtime gains.

## Decision

Implement AdamW reference and hybrid Muon+AdamW with shape-aware scaling and decoupled weight decay. Muon handles eligible hidden matrices; AdamW handles embeddings, output head, norm/bias/scalar groups (tied head/embedding updated once). Compare verified native variants. NorMuon, Polar Express and cautious decay are experiments.

## Alternatives considered

AdamW-only remains mandatory baseline. More advanced variants may improve efficiency or add complexity.

## Consequences and trade-offs

MAI and Moonlight findings do not establish RTX 3090 performance. A 2026 small-model study reports reference Muon winning per data but losing time-normalised language performance.

## Validation / evidence still needed

Check update math and group membership, FP32 states, matched tuning budget, optimiser overhead and validation loss at matched joules.

## References

- [Microsoft AI, Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)
- [Liu et al., Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- [Akhtar et al., When Does Muon Actually Win?](https://arxiv.org/abs/2610.21555)
- [nanochat optimiser implementation](https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py)
