# Adaptation and inference

Run commands from the repository root in the CPU Nix shell with
`SQLX_OFFLINE=true`. The [acceptance matrix](../../implementation-status.md)
distinguishes worker results from numerical library tests.

## 8. SFT and LoRA

In [`posttrain.rs`](../../../crates/lillm-train/src/posttrain.rs), SFT scores
only assistant response positions and EOS. Prompt positions are context, not
targets. With `W:[out,in]`, LoRA adds `(alpha/r) B A` with `B:[out,r]` and
`A:[r,in]`. One factor starts at zero, so the first forward pass equals the
base checkpoint. See [R11](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-train \
  -E 'test(full_sft_masks_label_gradients_and_updates_model) | test(lora_learns_only_factors_and_requires_exact_base_on_reload)'
```

Exercise: identify which factor can receive nonzero gradients first. Verify
why an exported merged decoder can generate but cannot resume adapter moments.

## 9. DPO, GRPO and reward hacking

DPO contrasts two response log probabilities and subtracts the same difference
under a frozen reference. Its loss is `softplus(-beta*(policy_gap-ref_gap))`.
GRPO uses samples from a frozen rollout policy, compares rewards within the
group, and clips policy ratios. A group with tied rewards must not manufacture
a preference gradient; a KL term is a separate effect. Read the
[post-training code](../../../crates/lillm-train/src/posttrain/) and
[R10, R12](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-train -E 'test(posttrain::tests::)'
```

Exercise: propose a nonsensical completion that satisfies a single format
reward. What would a separate constraint or held-out prompt expose? A higher
fixture reward says nothing about open-ended usefulness.

## 10. Distillation

At each selected position both networks produce `[V]` logits under the same
tokenizer and mask. The frozen teacher supplies a temperature-scaled soft
distribution. The student minimises
`alpha*T^2*KL(p_teacher||p_student) + (1-alpha)*CE(student,target)`.
Compare the target-only endpoint at `alpha=0`
with the soft-target endpoint at `alpha=1`; don't change the corpus between the
two. See the [distillation implementation](../../../crates/lillm-train/src/posttrain.rs)
and [R13](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-train -E 'test(distill)'
```

Exercise: doubling temperature changes both the target shape and gradient
scale. Why does the multiplier not justify reusing an arbitrary learning rate?

## 11. Sampling, KV cache and quantisation

[`generation.rs`](../../../crates/lillm-inference/src/generation.rs) uses a
fixed seeded sampler. Each logical attention application caches K and V with
`[B,Hkv,T,Dhead]` shapes. Recurrent applications can share weights without
sharing their cached state. Weight-only quantisation stores integer codes and
scales; code size alone doesn't establish runtime speed. See
[R14, R20](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(variable_depth_muon_and_cache_through_cli_worker) | test(native_exports_through_cpu_worker)'
```

Exercise: calculate K and V storage separately for two depths. Compare cached
and full-prefix logits before comparing speed. For top-k and nucleus sampling,
which token distribution is renormalised?

## 12. Interpretation and experiment design

Hold tokenizer, validation bytes, recurrence policy and tuning opportunity
fixed before changing an intervention. BPB counts natural-byte targets; CE
also includes eligible synthetic targets. Review
[`evaluation.rs`](../../../crates/lillm-train/src/evaluation.rs) and
[ADR-027](../../adr/027-experiments.md).

```sh
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(metrics_snapshot_preserves_single_and_multi_run_jsonl)'
```

Exercise: explain why two runs with identical loss at different checkpoints
can reach the same BPB at different resource coordinates. Keep failed attempts
and predeclare the stopping criterion. Look at `/api/v1/experiments/matched-quality`
with the returned checkpoint IDs instead of choosing a favourable point later.

## 13. Shared-weight depth recurrence

For `p` prelude, `c` shared core, `s` coda blocks and `R` repeats, stored blocks
number `p+c+s`; applied blocks number `p+R*c+s`. Backpropagation accumulates all
uses of the same core tensors. Check [the Loop preset](../../../configs/micro-loop.toml),
[the model](../../../crates/lillm-core/src/model/mod.rs) and [R35–R36](../../research/README.md).

```sh
cargo run --locked --offline -p lillm-cli -- model inspect --config configs/micro-loop.toml
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(variable_depth_muon_and_cache_through_cli_worker)'
```

Exercise: plan one comparison with four stored blocks per model and another
with eight applied blocks per token. These are different controls. A lower
relative state change or better held-out loss at one depth does not establish
reasoning ability.
