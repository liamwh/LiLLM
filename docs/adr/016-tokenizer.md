# ADR-016: Tokenizer

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Learning tokenisation is a project goal; vocabulary allocation matters in small models.

## Decision

Implement byte-level BPE with deterministic merge tie-breaking, special tokens, encoding/decoding and portable serialization. Use 4096 initial vocabulary; compare 1024 and 8192 if affordable. Validate against Hugging Face Tokenizers under equivalent pretokenisation and rules.

## Alternatives considered

Byte/character-only is simpler but increases length; Unigram is probabilistic; using only an external library hides learning.

## Consequences and trade-offs

No unknown bytes does not guarantee every arbitrary generated token sequence decodes to valid UTF-8. Define lossless byte roundtrip and display handling. Reserve chat tokens from the beginning.

## Validation / evidence still needed

Train-only vocabulary, unicode/byte roundtrips, determinism, special-token collision tests and compression/BPB comparisons.

## References

- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)
- [Eldan and Li, TinyStories](https://arxiv.org/abs/2305.07759)
