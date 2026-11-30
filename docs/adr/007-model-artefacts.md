# ADR-007: Model weights and checkpoints

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Portable inference weights and resumable training state solve different problems.

## Decision

Use Burnpack for internal checkpoints plus explicit training-state metadata; SafeTensors for portable weights with model config, tokenizer, generation config and model card. Save atomically with manifest/hash, master weights, optimiser, scheduler, RNG, data cursor and step. Preserve tied weights.

## Alternatives considered

GGUF targets supported inference architectures; ONNX exports graphs; PyTorch serialisation is ecosystem-specific; custom binary formats add risk.

## Consequences and trade-offs

SafeTensors alone does not provide architecture or runtime compatibility. Pin checkpoint format/framework versions; GGUF deferred.

## Validation / evidence still needed

Resume vs uninterrupted run within declared tolerance; validate export/import logits and tied weight identity; reject corrupted checkpoints.

## References

- [Burn API documentation](https://burn.dev/docs/burn/)
- [SafeTensors format and source](https://github.com/safetensors/safetensors)
