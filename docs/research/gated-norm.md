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

## Widened gated residual

The separate `residual = "gated_branches"` ablation implements spec §4.2.4.
Choose `branches = 2` or `branches = 4` and omit `pre_norm = "gated"`.
Each sublayer has one RMS gain per branch. It reads a gated mean over branches
and writes the same sublayer result with a different scale per branch. Reads
and writes use the same pre-update state. Before the final norm, LiLLM takes
the mean of the branch states. This collapse is specific to LiLLM, not a
reproduction of Flash-Next.

See [`gated_residual.rs`](../../crates/lillm-core/src/model/gated_residual.rs)
and the [f64 oracle](../../crates/lillm-core/src/model/tests/widened_residual.rs).
Use the native checkpoint or SafeTensors bundle for inference; ONNX and GGUF
do not support this ablation.
