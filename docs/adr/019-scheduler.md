# ADR-019: Learning-rate scheduling

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Training horizon is constrained by money and actual throughput, not fixed beforehand.

## Decision

Warmup-Stable-Decay (WSD) is default candidate; support cosine and constant references. Reserve energy for final decay; record exact phase state and allow reproducible checkpoint branching.

## Alternatives considered

Cosine decay is well established but coupled to horizon; constant is simplest but lacks final decay.

## Consequences and trade-offs

Schedule must not be changed silently on resume. A stable-phase checkpoint is not a finished decay run.

## Validation / evidence still needed

Boundary tests, schedule resume, compare matched-budget runs with appropriate tuning.

## References

- [Hu et al., MiniCPM](https://arxiv.org/abs/2404.06395)
