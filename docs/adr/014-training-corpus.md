# ADR-014: Training corpus

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

The language domain must be learnable with very small models.

## Decision

Use versioned TinyStories train/validation data for pre-training; hand-written fixture for correctness; separate provenance-tracked story instruction/preference/reward tasks for post-training.

## Alternatives considered

FineWeb-Edu is broader but harder; BabyLM is useful research data; Shakespeare is narrow; generating custom corpora can cost money.

## Consequences and trade-offs

Synthetic children’s stories do not imply general intelligence or a reliable assistant. Review dataset and derived artefact licence independently.

## Validation / evidence still needed

Pin dataset revision, verify hashes/splits, inspect samples, check leakage and document licences.

## References

- [Eldan and Li, TinyStories](https://arxiv.org/abs/2305.07759)
- [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
