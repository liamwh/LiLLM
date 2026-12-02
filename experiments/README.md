# Experiments

No research-scale experiment has run. The acceptance matrix records bounded
[CPU fixture results](../docs/implementation-status.md). Keep full run
artefacts out of Git. A research write-up should name the immutable plan,
checkpoint IDs, actual coverage, measured or bounded electricity source,
precision, hardware, tuning opportunity and all failed runs.

## Freeze a pretraining comparison

Prepare one dataset/tokenizer pair and make a complete trainer TOML for each
arm. Use `lillm train pretrain --config ... --dry-run` to obtain each
`model_digest`. A plan uses `selection_rule: "lowest_validation_bits_per_byte"`
and a `protocol` object with the `kind` below. Supply `dataset_id`,
`tokenizer_id`, decimal `seed`, `model_config_digest`, integer
`cost_cap_micro_eur`, and the contents of the exact recipe as `recipe_toml`
for each candidate. The same file passed to `run create` must match that
string byte for byte. The plan's allocation is a ceiling, not an approval.

| Protocol `kind` | Ordered control and intervention |
|---|---|
| `recurrence_parameter_matched` | Dense four stored blocks versus `1+2+1` Loop at R=3. Equal trainable weights, unequal logical depth. |
| `recurrence_depth_matched` | Dense eight blocks versus that same Loop. Equal logical depth, unequal trainable weights. |
| `recurrence_energy_matched` | Four-block Dense versus the fixed Loop, with `target_wall_joules` and `tolerance_joules`. Equal caps are not equal energy. |
| `recurrence_variable_depth` | Fixed Loop versus sampled Loop. Keep injection and evaluation depth unchanged. |
| `recurrence_injection` | The same Loop without and with non-learned prelude reinjection. Keep training depth unchanged. |
| `optimizer` | Matrix AdamW versus hybrid Muon, preserving non-matrix groups and schedule. |
| `joint_learning_rate_decay` | The four cells of a two-rate, two-decay matrix factorial for one optimiser. |
| `muon_semantic_split` | Projection-wise versus Q/K/V-head splitting, same matrix shape and orthogonalisation. |
| `muon_orthogonalizer` | Fixed Newton–Schulz versus Polar Express, with the same split and scaling. |
| `gated_norm_stress` | RMSNorm versus standalone GatedNorm at one predeclared LR multiplier and fixed batch geometry. |
| `gated_residual` | Standard residual versus widened gated residual, with standalone GatedNorm off. |
| `conditional_memory` | Same-backbone control versus native hashed conditional memory. |
| `fixed_tpp` | Two dense scaling profiles with the `fixed_tpp` rational and exact projected caps. |
| `curriculum` | Shuffled fixed windows versus the same fixed windows with train-only difficulty warmup. |

Dry-run and register the same JSON:

```sh
lillm experiment create "$PLAN" --dry-run
lillm experiment create "$PLAN"
lillm run create --config "$RECIPE" --experiment "$EXPERIMENT" \
  --dataset "$DATASET" --tokenizer "$TOKENIZER"
```

Registration never launches compute. Submit one chosen candidate using
`lillm train pretrain --run "$RUN" --config "$RECIPE" --max-cost-eur "$CAP"`.
The worker still needs an applicable owner approval; choose the cap within
that candidate's remaining allocation, including shutdown. Cancellation and
resume use `lillm run cancel` and `lillm run resume` with the exact checkpoint
state. `lillm experiment plan "$EXPERIMENT"` reads the frozen definition.
`lillm experiment compare "$EXPERIMENT"` lists its runs, including failures.

## Compare the same evidence

- For pretraining, pin both run heads with `--baseline-head` and
  `--candidate-head` when using `experiment compare --threshold-bpb`.
  A threshold crossing is not an endpoint comparison at equal measured energy.
- To compare terminal energy, run `lillm experiment energy-match "$EXPERIMENT"
  "$RUNS"`. The JSON has `baseline`, `candidate`, and optional
  `baseline_checkpoint` and `candidate_checkpoint` pins. Both arms need
  checkpoint-committed validation over the same bytes and measured energy
  through shutdown from the same approved joule counter. Below-target,
  unfinished or unmeasured arms remain unmatched. The report does not stop or
  schedule a run.
- For a Loop depth sweep, an `eval` TOML can add `[synthetic]` with
  `loop_counts = [1, 2, 3, 4]`. The ordinary evaluation depth must be one of
  those values. The worker scores the same held-out text batches at each
  depth and reports deterministic algorithmic prompts separately. Read
  `corpus_depth_sweep_completed` and `synthetic_evaluation_completed` from
  the job's metrics log. The synthetic answers are not a claim about reasoning.
- For raw, EMA and tail comparisons, use the same checkpoint anchor, native
  parent lineage, evaluator and held-out batches. The `[weights]` section is
  absent for raw, `variant = "ema"` for EMA, or `variant = "tail"` with
  `earlier_checkpoints` in ascending step order. Exclude evaluation and
  export time from any claim about faster training; report their overhead
  separately. No derived weight bundle can resume training.
- For a statistical baseline, fit `unigram`, `bigram` and `trigram` with the
  same `statistical fit --comparator <run-id>` and explicit fit limits. Then
  use `statistical evaluate <model-id> --compare-checkpoint <checkpoint-id>`
  on the same split and batch limit. Check coverage fingerprints before
  comparing BPB or perplexity. Uniform likelihood is a separate control.
- For screening, freeze the screening resource, comparison window, minimum
  horizon, common validation coverage, uncertainty margin and confirmation
  allowance. `experiment screen` reports dispositions without authorising
  work. To record a manual choice, create a JSON object with `id` (a new
  request UUID), `selected_run_id`, `rationale`, and `runs` containing
  each `run_id` and its exact `checkpoint_id`. Use `null` only for an arm
  without a checkpoint. The selected arm needs a comparable held-out
  observation. Run `lillm experiment select "$EXPERIMENT" "$DECISION"
  --owner "$OWNER"` and read the audit with `lillm experiment selections
  "$EXPERIMENT"`. Reuse the same UUID to retry the same decision. Keep
  every arm and require independent approval before a confirmation run.

## Freeze evaluation-only plans

`lillm experiment evaluation-create "$PLAN" --dry-run` previews the jobs.
Omit `--dry-run` to freeze the plan, then use `lillm experiment
evaluation-plan "$EXPERIMENT"` to read it back. The JSON accepts `name`,
`objective`, optional `parent_id`, `checkpoint_id`,
`allocated_cost_micro_eur`, `evaluation_cost_cap_micro_eur` and `protocol`.

- `weight_averaging` takes `earlier_checkpoints` in ascending step order and
  optional `weights`, including the anchor coefficient last. The anchor must
  have an active EMA. The three jobs evaluate raw, EMA and derived tail on
  the same validation prefix.
- `statistical_baseline` takes `alpha`, `fit_cost_cap_micro_eur`,
  `max_fit_elapsed_ms` and `max_fit_entries`. The anchor must be the final
  checkpoint of a completed CPU pretraining run. Each evaluation needs its
  corresponding fit. Check `training_prefix.matched` in the
  `statistical_evaluation` event before interpreting the held-out comparison.

The plan response lists `jobs[].envelope` and `jobs[].after`. Submit an
unchanged saved envelope explicitly with `lillm submit "$ENVELOPE" --wait`.
Complete the job at `after` first when it is present. Preview identities
cannot be submitted. Registration does not launch anything, commit electricity
or override normal admission.

See [ADR-026–028](../docs/adr/README.md) for the evaluation and energy rules.
