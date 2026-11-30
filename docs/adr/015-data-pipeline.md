# ADR-015: Data pipeline

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Repeated raw text tokenisation wastes compute and impairs reproducibility.

## Decision

Deterministic preprocessing, validation, deduplication and document-level split checks; pretokenise into versioned memory-mapped token shards with manifest and checksums. Use u16 where vocabulary fits; batch conversion as needed. Prefetch and deterministic shuffling/packing with document boundaries and appropriate masks.

## Alternatives considered

Streaming raw text is simpler initially but expensive; Parquet upstream is fine; preloading everything uses more RAM.

## Consequences and trade-offs

Storage and manifest versioning needed. Prevent validation contamination; train tokenizer on training split only.

## Validation / evidence still needed

Round-trip shard format, bounds, EOS/BOS, loss masks, deterministic resume and no cross-document leakage under selected policy.

## References

- [Microsoft AI, Frontier Pre-training at Microsoft AI](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/)
- [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
