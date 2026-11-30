# ADR-024: Quantisation

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Small models allow controlled experiments on representation and inference cost.

## Decision

Implement symmetric INT8 reference and INT4/group-wise experiments; post-training quantisation first, optional QAT. Record scale metadata and compare quality and actual runtime.

## Alternatives considered

Framework-native quantisation is useful as reference; GGUF targets external runtimes; QAT is more costly.

## Consequences and trade-offs

Packed storage is not equivalent to fast quantised kernels. Include scale/metadata overhead in size.

## Validation / evidence still needed

Roundtrip error, saturation/zero handling, loss delta, packed size and measured throughput.

## References

- [Burn API documentation](https://burn.dev/docs/burn/)
- [OpenAI, Parameter Golf](https://github.com/openai/parameter-golf)
