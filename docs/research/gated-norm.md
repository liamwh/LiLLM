# Standalone GatedNorm

Reference R47: Qiu et al., [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/html/2608.30320v1#S2.SS2), v1 §2.2, checked 2026-12-01.

LiLLM applies a bias-free bottleneck sigmoid gate to each RMS-normalised
attention and MLP input. It leaves QK-Norm and the final norm unchanged. This
ablation does not reproduce the widened residual or transfer the report's
frontier stability results.

See [`gated_norm.rs`](../../crates/lillm-core/src/model/gated_norm.rs) and its
[independent numerical tests](../../crates/lillm-core/src/model/gated_norm/tests.rs).
The [evidence matrix](../implementation-status.md) records the CPU worker,
cache and checkpoint checks.
