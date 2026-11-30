# ADR-020: Batch size and accumulation

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Batching changes GPU utilisation, memory, gradient noise and optimiser overhead.

## Decision

Benchmark micro-batch, sequence length and accumulation. Track effective non-masked tokens/update; scale gradients by actual valid-token counts and update optimiser once per accumulated batch.

## Alternatives considered

Fixed batches are easy but may waste hardware; huge batches can reduce update efficiency.

## Consequences and trade-offs

Do not conflate gradient accumulation with more tokens learned. Avoid GPU synchronisation on every logging event.

## Validation / evidence still needed

Compare accumulated gradients to single equivalent batch, profile throughput and memory, verify remainder handling.

## References

- [Karpathy, nanochat source](https://github.com/karpathy/nanochat)
