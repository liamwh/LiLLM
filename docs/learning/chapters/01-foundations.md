# Foundations

Run commands from the repository root with `SQLX_OFFLINE=true` in the CPU Nix
shell. Follow the [learning guide](../README.md) for the offline worker fixture.

## 1. Splits, bytes and BPE

The corpus fixes a document's split before tokenisation. A BPE merge replaces a
pair of adjacent existing symbols with one new ID. Its input is UTF-8 bytes,
not Unicode characters. Inspect [`tokenizer/bpe.rs`](../../../crates/lillm-data/src/tokenizer/bpe.rs)
and [`dataset.rs`](../../../crates/lillm-data/src/dataset.rs); see [R31](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-data \
  -E 'test(merge_ties_are_resolved_by_symbol_ids_not_document_order) | test(unicode_round_trips_without_implicit_special_tokens)'
```

Exercise: invent two equal-frequency merges, then predict the winner from the
symbol IDs. Reversing document order must not change the tie break. Why would
fitting merges over validation data bias a raw-byte evaluation?

## 2. Scalar autodiff

In [`autodiff.rs`](../../../crates/lillm-core/src/autodiff.rs), reverse traversal
adds each child's contribution to the shared parent's gradient. For `z=x*x+x`,
check `dz/dx=2x+1` against `(z(x+h)-z(x-h))/(2h)`. The gradient isn't the local
partial from the last edge visited. See [R32](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-core -E 'test(finite_difference_and_shared_edges)'
```

Exercise: compare error for large and very small `h`. Which one loses accuracy
to finite-difference truncation, and which to cancellation?

## 3. Transformer forward pass

An embedding maps `[B,T]` IDs to `[B,T,D]`. RMSNorm scales a vector by
`gamma*x/sqrt(mean(x*x)+eps)`. RoPE rotates channel pairs of Q and K; QK-Norm
normalises each head before the score. GQA maps each of `Hq` query heads to one
of `Hkv` key/value heads; the masked score matrix is `[B,Hq,T,T]`. ReLU² and
SwiGLU transform the intermediate width before projecting back to `D`. Read the
[model](../../../crates/lillm-core/src/model/mod.rs) alongside the independent
[f64 oracle](../../../crates/lillm-core/src/reference.rs), [R26–R28, R34](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-core \
  -E 'test(cpu_logits_embeddings_and_both_mlps_match_f64) | test(causal_and_segment_isolation_with_capture)'
```

Exercise: sketch the mask for two packed documents. Changing the first document
must not change the second document's logits, even though both share a row.

## 4. Loss, backward and precision

[`masked_cross_entropy`](../../../crates/lillm-core/src/loss.rs) reduces only
valid targets of `[B,T,V]` logits. Stable log softmax subtracts a row maximum
before exponentiating. Burn supplies the tensor operations and reverse pass;
the numerical test perturbs weights independently in f64. Tied embedding and
output weights contribute both gradients to the same parameter.

```sh
cargo nextest run --locked --offline -p lillm-core \
  -E 'test(micro_all_parameter_gradients_and_central_differences) | test(all_masked_attention_has_zero_output_and_gradients)'
```

Exercise: explain why a zero gradient at a masked position is a correctness
check and not proof that the corresponding layer is detached. Try identifying
where FP32 accumulation would be needed in a BF16 path. Read the actual gates
in the [qualification report](../../research/framework-qualification.md).

## 5. AdamW, Muon and WSD

The [optimiser](../../../crates/lillm-train/src/optim.rs) applies decoupled
decay `W <- (1-eta*lambda)W - eta*update`. AdamW tracks moments in FP32;
Muon transforms matrix momentum before applying the parent tensor update. Q,
K and V can use separate logical slices without a second decay or state owner.
[WSD](../../../crates/lillm-train/src/scheduler.rs) separates warmup, stable
training and decay. [R01, R02, R08, R29, R33](../../research/README.md) motivate
comparisons, not local hyperparameter wins.

```sh
cargo nextest run --locked --offline -p lillm-train \
  -E 'test(adamw_vector_keeps_bias_correction_and_decay_separate) | test(muon_matches_f64_in_both_orientations)'
```

Exercise: when the LR changes, compute `sum(log(1-eta*lambda))` for a small
schedule. Why isn't keeping `lambda` fixed across LR trials keeping effective
decay fixed?

## 6. Batches, stability and exact restart

[`Trainer`](../../../crates/lillm-train/src/pretrain.rs) accumulates the *sum*
of target losses and divides by total valid targets, not by the number of
micro-batches. Cancelled accumulation does not advance the checkpointed sampler
cursor. The [checkpoint](../../../crates/lillm-train/src/checkpoint.rs) records
model, optimiser, recipe, sampler and schedule identities.

```sh
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(cancelled_cpu_worker_resumes_verified_periodic_checkpoint)'
```

Exercise: hand-average micro-batches with two and five valid tokens, each with a
different mean loss. Compare the correct weighted mean with the average of the
two means. In the restart fixture, compare committed depths and updates, not
wall times between independent attempts.

## 7. Scaling and electricity

The [parameter registry](../../../crates/lillm-core/src/registry.rs) counts real
unique weights, not logical reuse. The [ledger](../../../crates/lillm-telemetry/src/ledger.rs)
charges wall energy or an approved conservative host bound. Board energy is
not a substitute. See [R09, R19](../../research/README.md) and
[ADR-028](../../adr/028-energy-budget.md).

```sh
cargo run --locked --offline -p lillm-cli -- model inspect --config configs/micro-loop.toml
```

Exercise: compute joules at 100 W over 30 s; convert to kWh and multiply by a
hypothetical tariff. Why can't you use the fixture's ledger entries to infer
physical tokens per joule? For actual runs, use `lillm energy status`, then the
server's `/api/v1/energy/ledger`. Only try CUDA after the documented lease and
approval prerequisites are met.
