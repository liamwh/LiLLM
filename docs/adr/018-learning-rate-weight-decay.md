# ADR-018: Learning rate and weight decay

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Decoupled decay depends on learning rate times weight decay.

## Decision

Adopt MAI-style joint search over LR and effective decay product, with parameter-group learning rates. Choose small, logged search grids and equal tuning budgets; do not copy frontier constants.

## Alternatives considered

Independent arbitrary sweeps or fixed defaults are simpler but may miss coupling.

## Consequences and trade-offs

Schedule changes integrated decay; log actual per-group LR and decay. Results remain local to model and budget.

## Validation / evidence still needed

Compare reproducible configurations, record candidate costs and validate winners when affordable.

## References

- [Microsoft AI, Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)
- [Liu et al., Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
