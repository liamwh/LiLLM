# ADR-027: Experimental methodology

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Research questions need fair comparisons under a strict budget.

## Decision

Use controlled ablations with common data/evaluation, matched tuning budget and energy, fixed seed and additional seed/scale where affordable. Prioritise Muon/AdamW, ReLU²/SwiGLU, LR/WD, GPU power limit. Use staged screening before main run.

## Alternatives considered

Broad grid search consumes budget; copying frontier hyperparameters is unvalidated; uncontrolled simultaneous changes obscure causality.

## Consequences and trade-offs

Report equal-token and wall-time comparisons too; parameter count and context confounds must be documented. Treat single-seed conclusions as preliminary.

## Validation / evidence still needed

Persist configs, provenance, trajectories and costs for successes and failures; no claims without evidence.

## References

- [Microsoft AI, Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)
- [Hoffmann et al., Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [Akhtar et al., When Does Muon Actually Win?](https://arxiv.org/abs/2610.21555)
- [Karpathy, nanochat source](https://github.com/karpathy/nanochat)
