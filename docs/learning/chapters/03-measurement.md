# Artefacts and measurement

Run commands from the repository root with `SQLX_OFFLINE=true` in the CPU Nix
shell. For actual outputs and their limits, see the
[acceptance matrix](../../implementation-status.md).

## 14. Portable artefacts and Parquet

[Canonical bundles](../../../crates/lillm-inference/src/bundle.rs) preserve
unique tensor identities. An ONNX graph and GGUF file must also execute in an
independent runtime. Parquet is a typed view of checkpoint-pinned JSONL, not
an alternative write path. See [R41–R46](../../research/README.md).

```sh
nix develop --offline -c env SQLX_OFFLINE=true cargo nextest run --locked --offline \
  -p lillm-inference --test portable_exports --run-ignored all
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(metrics_snapshot_preserves_single_and_multi_run_jsonl)'
```

Exercise: inspect the pinned runtime and model limits in the export tests.
Which native variant can execute in LiLLM but has no external graph? Follow
one Parquet row back to attempt ID and event sequence. The export should not
change when new events arrive after the pinned watermark.

## 15. Statistical baselines, curriculum and exposure

[`statistical.rs`](../../../crates/lillm-train/src/statistical.rs) fits sparse
integer counts on the training stream. With history length `n-1`,
`p(w|h)=(c(h,w)+alpha)/(c(h)+alpha*V)`. With no observed history this is
uniform across all `V` prediction IDs. This is different from the learned
hashed n-gram embedding experiment. See [R51–R53](../../research/README.md).

The [curriculum fit](../../../crates/lillm-data/src/curriculum.rs) scores only
eligible train documents. [Exposure accounting](../../../crates/lillm-data/src/batching/exposure.rs)
counts natural target positions, raw bytes and documents. EOS can enter loss
without adding raw exposure. A second epoch repeats positions, not necessarily
batches or packing neighbours.

```sh
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(curriculum_worker_counts_two_complete_epochs) | test(statistical_baseline_fits_compares_generates_and_refuses_corrupt_counts)'
```

Exercise: for a vocabulary of ten with one observed transition of count two
and `alpha=1`, calculate the seen and unseen probabilities and verify the sum.
Use `lillm data inspect <dataset-id> --tokenizer <tokenizer-id>
--difficulty-buckets 4` after preparing that exact fit. The recipe pins the
reported digest. How would a changing window policy break an order-only control?

## 16. EMA, finite checkpoint averages and training horizon

[EMA](../../../crates/lillm-train/src/averaging.rs) stores separate FP32 weights
`m_t = beta*m_(t-1) + (1-beta)*theta_t`. A half-life `h` in valid tokens across
an update of `n` targets uses `beta=2^(-n/h)`. No discarded micro-batch changes
the average. A tail averages raw checkpoints with normalised coefficients,
not their optimiser states. See [R08, R52–R53](../../research/README.md).

```sh
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(ema_and_tail_export_and_evaluate_through_cpu_worker)'
```

Exercise: compute how much an earlier weight contributes after two updates
of unequal token count. Compare the EMA to the two-point tail at the same
anchor and held-out coverage. Neither weight set can resume training; the raw
model, optimiser and schedule are still separate. Don't claim a saving in
step count without reporting averaging overhead and checkpoint cadence.

## 17. MFU, goodput and comparable resource cuts

[`efficiency.rs`](../../../crates/lillm-train/src/efficiency.rs) divides estimated
model FLOPs by an eligible device's dense peak and elapsed time. The numerator
is a model operation estimate, not executed kernel work. Whole-job goodput
is committed forward/backward plus optimiser time divided by supervised active
time, including failed attempts. Unknown wall time remains unknown.

[Fixed TPP](../../../crates/lillm-train/src/screening.rs) targets
`ceil(unique_active*p/q)` valid tokens for a rational ratio; an early stop is
unmatched. [Matched quality](../../../crates/lillm-train/src/matched_quality.rs)
uses the first adequate observed validation BPB by default. A linear crossing
is an estimate between neighbouring observations and cannot span a missing
scheduled evaluation. Neither axis measures a different corpus fairly.

```sh
cargo nextest run --locked --offline -p lillm-train -p lillm-cli \
  -E 'test(tpp_ceil_counts_tied_and_recurrent_parameters_once_and_checks_overflow) | test(metrics_snapshot_preserves_single_and_multi_run_jsonl)'
```

Exercise: compare `lillm run goodput <run-id>` and `lillm experiment fixed-tpp
<run-id>` for a registered plan member. On paper compare 300 and 220 joules at
the same validation quality. Then remove the candidate's boundary receipt.
What can you still conclude? Explain why an asynchronous meter reading after
validation cannot fix the missing evidence, and why the fixture's conservative
bounds are not measurements. See [ADR-026–028](../../adr/README.md).
