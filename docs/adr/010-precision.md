# ADR-010: Numerical precision

- **Status:** Accepted — qualification required
- **Decision date:** 2026-11-30

## Context

Low precision accelerates matrix computation but can damage optimiser accuracy.

## Decision

Use BF16 compute with FP32 master parameters, optimiser state, gradient accumulation, sensitive reductions and loss. Verify actual accumulation precision. FP32 reference path.

## Alternatives considered

FP32 is simpler but slower; FP16 has narrower exponent range and may need scaling; FP8/FP4 lack native tensor-core support on RTX 3090.

## Consequences and trade-offs

Mixed precision is conditional on backend capability; no silent precision degradation.

## Validation / evidence still needed

Check small updates survive, finite gradients, loss parity, overflow behaviour and actual kernel dtypes.

## References

- [Burn API documentation](https://burn.dev/docs/burn/)
