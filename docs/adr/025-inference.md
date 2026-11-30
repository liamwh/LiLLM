# ADR-025: Inference and sampling

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Own generation loop is part of understanding the model.

## Decision

Implement greedy, temperature, top-k/top-p, repetition penalties, KV cache and streamed token generation. Min-p optional; speculative decoding and continuous batching deferred. Expose candidate logits/probabilities in playground.

## Alternatives considered

External inference engines may be faster but obscure generation and may not support LiLLM architecture.

## Consequences and trade-offs

Handle EOS, context bounds, cancellation, random seed and UTF-8 streaming. Do not compete for GPU during training without accounting.

## Validation / evidence still needed

Cached/uncached logits parity, deterministic greedy, sampling edge cases and cancellation.

## References

- [nanochat model implementation](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py)
