# Implementation status

Evidence index for [spec.md §11](../spec.md#11-verification-and-acceptance-matrix), including the revision 3 and 4 gates. Partial evidence does not close an acceptance row. No CUDA computation or research run is recorded here.

## Baseline (2026-12-01)

The whole workspace compiles on every target and passes strict Clippy:

- `SQLX_OFFLINE=true cargo check -q --workspace --all-targets`: exit 0, no warnings.
- `SQLX_OFFLINE=true cargo clippy -q --workspace --all-targets -- -D warnings`: exit 0, no output.
- `SQLX_OFFLINE=true cargo nextest run --workspace --offline --test-threads 8` (outside the pinned Nix shell): **206 tests, 203 passed, 3 failed, 1 skipped**. The three failures are the two ONNX Runtime tests and one server test, each with a known cause fixed below; they are re-run inside the pinned shell in the export section.

Per crate, outside the Nix shell:

| Crate | Result | Command |
|---|---|---|
| `lillm-telemetry` | 74 passed, 0 skipped, six consecutive runs | `SQLX_OFFLINE=true cargo nextest run -p lillm-telemetry --offline --features nvml` |
| `lillm-data` | 27 passed | `SQLX_OFFLINE=true cargo nextest run -p lillm-data --offline` |
| `lillm-train` + `lillm-registry` | 57 passed, 1 skipped | `SQLX_OFFLINE=true cargo nextest run -p lillm-train -p lillm-registry --offline` |
| `lillm-inference` | 13 passed, 2 need the pinned runtimes | `SQLX_OFFLINE=true cargo nextest run -p lillm-inference --offline` |
| `lillm-server` | 5 passed | `SQLX_OFFLINE=true cargo nextest run -p lillm-server --offline` |
| `lillm-core` | passing, part of the 206 above | |

Defects found and fixed by these tests, each with a regression test:

- **BPE encoder produced wrong tokens for any text with a merge.** The linked-list `next` table was initialised with `next[i] = i` instead of `i + 1`, so every merge was skipped. Caught by the new Hugging Face parity test; `encode("ababa")` now yields the hand-computed `[263, 263, 97]`.
- **A `Qualify` job could never be deserialised.** The variant carried its own `device` field while the flattened envelope also has one, so the tag consumed the key and the envelope saw `missing field device`. Every qualification job would have failed at admission. The envelope's `device` is now the single source; `every_variant_round_trips_through_the_flattened_payload` covers all 17 kinds on both devices.
- **Reader index was discarded on refresh.** `EventReader::refresh` replaced the whole index with only the newly scanned lines, so pagination after a live append returned nothing. It now extends the index.
- **Parquet read-back rejected its own files.** Arrow merges footer key/value metadata into the schema, so whole-schema equality failed. The check now compares fields exactly and requires the schema marker in both the schema and the footer, which is stricter than before.

| ID | Status | Evidence and remaining gate |
|---|---|---|
| A01 | Partial CPU | `frontend/` builds as a SvelteKit 3 static SPA (`adapter-static`, `index.html` fallback): `bun run check` (0 errors, 0 warnings) and `bun run build` pass. The Effect 4 services in `frontend/src/lib/api` decode responses and SSE events with Effect Schema and map failures to typed errors; their 29 unit tests pass, and `bun run contract:check` fails on stale generated types. The Studio shell and pages are work in progress and not committed. Still open: Playwright shell test, served by Axum end to end, API drift against `lillm openapi` with `LILLM_BIN`, charts resize/dispose. |
| A02 | Partial CPU | `lillm-train worker::tests` pass with real processes: a child settles only after exit, cancellation allows a checkpoint then reaps, and a dead supervisor's child is watchdog-terminated without replay. `no_approval_never_spawns_or_claims` and `direct_child_invocation_cannot_execute` prove the fail-closed guards. Still open: browser/server restart during a real training job. |
| A03 | Target probe verified | `NvmlProbe` resolved and sampled the target RTX 3090 without launching CUDA. It reported 24 GiB VRAM, driver `595.99.02`, NVML `13.595.99.02` and a supported board energy counter. All seven probe and integration tests passed. Board telemetry is not wall electricity. |
| A04 | Partial CPU | JSONL passes 74 earlier telemetry checks, including torn tails, duplicates and concurrent readers. Real CLI training logs preserve run, attempt and stream IDs through Parquet export. |
| A05 | Partial CPU | Full-state checkpoint save, load and corruption rejection pass. The real CLI worker cancelled after a verified nonterminal checkpoint. A restarted supervisor resumed that checkpoint and exactly reproduced all five recurrent training updates, final model and optimiser tensor values, counters, cursor and schedule. CUDA parity remains unverified. |
| A06 | Partial CPU | FP32 forward/backward compare with f64. The bounded BF16 operand-rounding reference preserves FP32 sensitive reductions, accumulation and AdamW state through Burnpack replay. Burn's public native matmul returns BF16 for BF16 operands, so worker BF16 is still rejected. No CUDA execution, throughput or peak VRAM measurement. |
| A07 | Partial CPU | All five presets and their committed `configs/*.toml` files match exactly (`materialised_profiles_and_exact_counts`). Loop, Qwen and recurrence profiles match only their declared axes (`committed_recurrence_profiles_match_only_the_declared_axes`). |
| A08 | Partial CPU | The CPU worker accepts pinned TinyStories V1. Local Hub tests verify range resume, pinned hashes, disjoint frozen splits, and cancellation before a complete corpus is published. The real upstream download has not run. |
| A09 | Partial CPU | `saved_vocab_matches_hugging_face_literal_and_special_encoding` proves literal and control-token parity with Hugging Face `tokenizers` for both profiles; `merge_ties_are_resolved_by_symbol_ids_not_document_order` pins the hand-counted merge order. |
| A10 | Partial CPU | Independent f64 AdamW and Muon tests pass. The variable-depth CLI fixture trained with RMS-matched Muon. Semantic slicing and nested orthogonalisation time are verified on CPU; dedicated CUDA comparisons remain open. |
| A11 | Partial CPU | `schedules_have_explicit_boundary_indices` and the real CLI resume fixture verify WSD. The worker emitted the expected matrix LR at each update and kept the decay coefficient constant across warmup, hold and decay. Research sweeps were not run. |
| A12 | Partial CPU | `unequal_microbatches_match_concatenation_and_flush_at_exhaustion` and `clipping_rejects_nonfinite_gradients_without_mutating_slots` pass. |
| A13 | CPU fixture verified | `cpu_fixture_through_cli_worker` imported the fixture, trained BPE on train only, prepared all three splits, trained from random weights with AdamW, persisted the metrics and generated `"  eed"` from the saved checkpoint. Same-batch training CE fell from 5.608897 to 3.845372. |
| A14 | CPU fixture verified | SFT and LoRA branch from the same pretrained checkpoint; DPO and GRPO branch from the same terminal SFT checkpoint; distillation pins a separate teacher and student. The worker fixture verifies held-out splits, unchanged controls, exact restart, adapter merge and generation. |
| A15 | Partial CPU | The real worker published INT8 and signed packed INT4 SafeTensors. Both were reloaded and scored against FP32 on the same frozen raw test bytes. API and CLI refused same-size corruption. Studio and wider research comparisons remain open. |
| A16 | Partial CPU | Sampling order, seed replay, sign-aware penalty, UTF-8 streaming, stop reasons, cancellation and cached-versus-full-prefix parity across depths 1, 3 and 4 pass (`lillm-inference sampling::tests`, `generation::tests`). |
| A17 | Partial CPU | Independent f64 log-sum-exp reproduces CE, perplexity and BPB on frozen validation bytes. Matched-quality readers compare checkpoint-pinned runs; research comparisons with physical energy remain open. |
| A18 | Partial CPU | Ledger tests pass for the EUR 15/12/3 cap, reservations, missing readings, crash reconciliation and the rev1→rev2→rev3 migrations. The supervised worker settles only after its process group is empty. Production spend is still unmeasured. |
| A19 | Partial | The pinned Nix CPU shell builds and enters (`nix develop`, 2026-12-01). A clean packaged build and static serving are open. |
| A20 | CPU fixture verified | Scalar autodiff exercises pass. The [learning guide](learning/README.md) follows the CLI fixture and covers model arithmetic, adaptation and fair comparisons. Studio presentation remains open. |
| A21 | Open | No Studio yet. |
| A22 | Partial CPU | The worker publishes bounded Parquet snapshots for `metrics export --run` and `--all`. Independent readback, both API downloads, preserved source bytes, captured watermarks during append, corruption, ordering and cancellation pass. Studio download remains open. |
| A23 | Partial CPU | ONNX Runtime 1.27.1 loaded dynamic dense and Qwen graphs and fixed Loop graphs at depths 1 and 3. Fixture probes cover lengths, masks, FP32 logits and greedy output. The metered worker published independently validated Qwen ONNX. Studio evidence remains open. |
| A24 | Partial CPU | Pinned llama.cpp build 12359 matched tokenizer and unquantised logits for a trained Qwen fixture. The worker published FP32, Q8_0 and Q4_K_M from a locally trained Qwen-compatible checkpoint. Dense GGUF recorded `Unsupported` and was not downloadable. Studio evidence remains open. |
| A25 | Partial CPU | Core unroll, summed shared gradients, finite differences and variable-depth resume pass. The metered CLI fixture trained at multiple depths and lowered same-batch CE from 5.648224 to 4.234980. |
| A26 | Partial CPU | Separate logical KV slots, depth-switch re-prefill and cached/uncached parity pass. From a trained recurrent checkpoint, both CLI modes selected the same token IDs and matched logits within tolerance; only the cached path allocated KV storage. Studio evidence remains open. |
| A27 | Partial CPU | Distinct frozen recurrence protocols and independent depth and reinjection ablations pass. A real Loop job swept R=1–4 with identical held-out coverage and 12 synthetic cases per depth. The terminal comparator kept two real worker runs unmatched under conservative charges. No physical energy match or Studio proof. |
| A28 | Partial CPU | Ledger migrations preserve spend, holds and releases and block new jobs on inconsistent history. `lillm-activate-energy-ledger` performs the one-way cutover. Reconciled physical spend is open. |
| A29 | Partial CPU | Dense and Loop GatedNorm pass an independent f64 oracle, central differences and saturation tests. Both gate projections update with AdamW and survive exact native resume and bundle reload. The worker records bounded statistics per logical block and produces matching cached/full-prefix generation. Mixed precision is unqualified. |
| A30 | CPU fixture verified | K=2/4 read/write against an independent f64 oracle, central differences, exact counts, shared unroll, cache, branch state size and canonical reload pass. The K=2 Loop worker fixture lowers same-batch CE and reproduces all five updates, final weights and optimiser state across cancellation and restart. |
| A31 | CPU fixture verified | Dense/Loop hash vectors, segment and future isolation, duplicate gradients, reserved rows, cache reset and native reload pass. The Loop worker learns both tables and the projection, records collisions on training slots, keeps row zero fixed, and resumes weights and optimiser state exactly. |
| A32 | Partial CPU | Q/K/V-head splitting with unequal GQA and gated MLP projections matches an independently sliced fused-matrix reference. Tests pin Polar Express coefficients and check FP32 results, decay ownership and momentum restore, including legacy projection checkpoints. The worker logs host orthogonalisation time inside optimiser time. CUDA overhead and energy comparisons have not run. |
| A33 | Partial CPU | Fixed-batch stress uses an immutable LR multiplier independent of schedule and batch dimensions. The worker records genuine bounded logits, post-gate activations and saturation. Tests cover nonfinite stops, nullable short-window quantiles, exact restart, typed Parquet and named pretraining plan controls. Studio remains open. |
| A34 | Partial CPU | Dense and Loop GatedNorm, widened residual and hashed memory reload from canonical SafeTensors. External graph exports reject these native variants; strict Qwen rejects their configurations. Prior pinned ONNX and GGUF checks passed. Full variant workflows in Studio remain open. |
| A35 | CPU fixture verified | The sampler accounts for unique and repeated raw positions, original bytes and distinct documents without counting EOS as raw text. Two passes and legacy cursor replay pass. The worker stops at an explicit epoch cap and records exact exposure in step, validation and summary records. |
| A36 | CPU fixture verified | Metered preparation fits only eligible training documents. CLI and HTTP preview the same published score digest without refitting. Tests cover tampering, tied scores, empty buckets, deterministic resume, and equal fixed-window multisets. The worker completes both epochs and reports the observed histogram. |
| A37 | CPU fixture verified | EMA restores its detached FP32 state exactly across a discarded micro-batch. Ordered uniform and weighted tails preserve provenance, tied weights and recurrent logits against independent arithmetic. One frozen evaluation plan runs raw, EMA and tail on the same held-out bytes without modifying raw weights or optimiser state. |
| A38 | CPU fixture verified | CLI and HTTP compare five pretrain axes from exact checkpoint-pinned validation receipts. DPO and GRPO report original-text validation and censoring from the same verified SFT checkpoint, with separate branch-incremental receipts. Asynchronous wall feeds cannot attest the same cut. |
| A39 | CPU fixture verified | CPU timings use actual packed dimensions and logical depth. Goodput excludes queue and pause time, counts attested failed and replayed attempts and leaves unknown denominators unavailable. Reference peak calculations pass; CPU and unqualified hardware MFU stay unavailable. |
| A40 | CPU fixture verified | Fixed TPP reports exact projected and actual exposure, including unmatched checkpoints. Screening cannot eliminate before the minimum horizon or from missing or incomparable evidence. Canonical reservations count retries and duplicate runs. The owner can record a rationale and exact validation cuts without changing ledger state or queuing work. No confirmation run has been authorised. |
| A41 | CPU fixture verified | Statistical unigram, bigram and trigram probabilities match independent calculations. A named plan derives the fit target from committed training and scores all three fits and the neural control on identical held-out targets. Seeded generation and corruption refusal pass. |
| A42 | Partial CPU | CLI/API expose fixture-tested workers and reports. OpenAPI types stress and validation with disjoint event kinds and nullable fields; the API tests replay committed SSE events on reconnect. Parquet v4 adds nullable stress and retention columns while retaining v1–v3 readback. Studio and full research workflows remain open. |

## CPU CLI and worker fixture

- `SQLX_OFFLINE=true cargo nextest run --offline -p lillm-cli --test cpu_fixture --no-capture`: 1 passed in 5.373 s. The test starts the real supervisor and child commands. It checks refusal without a worker, persisted random-init and terminal checkpoints, held-out arithmetic, sampling, and settled reservations with the EUR 3 reserve still locked. The test approval and costs exist only in a temporary state directory; they are not physical energy evidence.
- `SQLX_OFFLINE=true cargo nextest run --offline -p lillm-registry -E 'test(queue_lifecycle_)' --no-fail-fast`: 3 passed. Migration 1002 projects primary job transitions across restart and rejects conflicting jobs and invalid resume heads.
- `SQLX_OFFLINE=true cargo nextest run --offline -p lillm-train -E 'test(worker::tests::)' --no-fail-fast`: 7 passed. This includes immediate budget renewal, cancellation, process-group cleanup and restart recovery.
- `SQLX_OFFLINE=true cargo nextest run --locked --offline -p lillm-data -p lillm-telemetry -p lillm-train -p lillm-server -p lillm-cli -E 'test(document_cap_rejects) | test(packed_pairs_cover) | test(reader_pages_while) | test(middle_corruption) | test(resume_replays_uncommitted_microbatch) | test(worker::tests::) | test(admission_requires_live_support) | binary(cpu_fixture)'`: 15 passed in 6.390 s, 126 filtered out. Both dense and recurrent interruption tests passed. The CLI fixture reproduced the metrics and sample above after the shard-bound change.
- `SQLX_OFFLINE=true cargo clippy --locked --offline -p lillm-cli -p lillm-train -p lillm-registry --all-targets -- -D warnings`: passed after the same changes.

## Portable CPU runtimes

`nix develop --offline --command env SQLX_OFFLINE=true cargo nextest run --locked --offline -p lillm-inference --test portable_exports --no-capture` passed all four tests, no skips. It also checks native SafeTensors reload and unsupported cases. Repeated ONNX exports reuse the same process environment, but each opens its own runtime session.

| GGUF fixture | File bytes | BPB | Observed greedy agreement |
|---|---:|---:|---:|
| FP32 | 3,492,768 | 2.948285 | 22/22 |
| Q8_0 | 938,272 | 2.948679 | 21/22 |
| Q4_K_M | 550,240 | 2.946165 | 15/24 |

Unquantised max absolute logit difference was 0.0000014305115. Quantised quality numbers are for this fixture only. No steady-state speed claim. `SQLX_OFFLINE=true cargo clippy --locked --offline -p lillm-inference --all-targets -- -D warnings` passed.

The metered CPU worker fixtures also verify canonical SafeTensors, both native
PTQ widths, ONNX and all three supported GGUF representations. The API serves
only allowlisted members in the receipt and verifies their checksums before
streaming. The CLI `model validate-export` rereads the published bytes. The
publication tests cover cancellation before the registry commit, no replacement
of an existing directory, and recovery after a failed commit.

```sh
nix develop --offline --command env SQLX_OFFLINE=true cargo nextest run --offline \
  -p lillm-cli -p lillm-registry -p lillm-server --run-ignored all --no-fail-fast \
  -E 'binary(cpu_fixture) | test(model_export_publication_fences_cancel_and_recovers_renamed_bytes) | test(export_commit_never_replaces_existing_directory_and_recovery_checks_sidecars) | test(ptq_selects_frozen_test_prefixes_without_counting_a_control_token) | test(rejects_symlink_download) | test(openapi_job_kinds_match_the_codec)'
```

Nine selected tests passed. These jobs used isolated test accounting, not
physical electricity measurements.

The four portable-export tests and the independent-runtime worker fixture
passed again using Nextest binary metadata and `--target-dir-remap`. The
host loader could not load pinned ONNX Runtime 1.27.1, which requires
`GLIBC_2.43`. The rerun used temporary copies of the test binaries and CLI
with the pinned Nix loader and libraries. It did not modify the host
toolchain, installed executables or the Cargo target.

## Recurrent CPU fixture

- `SQLX_OFFLINE=true cargo nextest run --offline -p lillm-cli --test cpu_fixture --success-output immediate`: 2 passed. The recurrent fixture used shared weights, variable depth and RMS-matched Muon. Its validation CE was 4.598794, perplexity 99.364448 and BPB 5.307727; generation produced `"eered"`.
- `SQLX_OFFLINE=true cargo nextest run --locked --offline -p lillm-train -p lillm-inference -E 'test(optim::tests::) | test(resume_replays_uncommitted_microbatch) | test(cached_generation_matches_reference_prefill_after_depth_change)' --no-fail-fast`: 7 passed. Strict all-target Clippy passed for `lillm-cli` and `lillm-server`.

`cancelled_cpu_worker_resumes_verified_periodic_checkpoint` used the real
worker and wall-meter reader with controlled readings inside a temporary
directory. The test stopped adding readings after the step-one checkpoint,
cancelled through the CLI, settled the reservation and restarted the worker.
It compared all five losses, depth draws, group rates and decay values, as
well as each final model/optimiser tensor and counter. No physical energy
measurement is implied by these synthetic meter readings.

## GatedNorm CPU fixture

`gated_norm_trains_and_reports_logical_layers_through_cpu_worker` lowered
same-batch training CE from 5.570260 to 3.874454 with variable recurrence.
Held-out CE was 4.766958, perplexity 117.561041, and BPB 5.501813. The test
checks the per-iteration gate statistics and counts both gate reads in the
nominal FLOP estimate. The trained checkpoint reloads through SafeTensors.
The `gated_norm` core, engine and inference tests check the independent oracle,
both projection gradients, cache, checkpoint and export compatibility.

The focused `cargo nextest` run selected 30 tests across `lillm-core`,
`lillm-inference`, `lillm-train`, `lillm-cli`, `lillm-registry`,
`lillm-telemetry` and `lillm-server`. The model, CLI training and resume checks
passed. The corrected Parquet cancellation check passed on rerun below. The
pinned Nix shell reran the worker and library portable-export tests: 5 passed.
Strict `cargo clippy --locked --offline --all-targets -- -D warnings` passed
for the CLI, core, inference, registry, telemetry and training crates.

## Metrics snapshots

The worker publishes `metrics.parquet` and `manifest.json` under the manifest
SHA-256 only after independent readback. The fixture trains two runs, exports
one and then both, checks the source watermarks without changing JSONL, and
downloads both files from the API.

```sh
SQLX_OFFLINE=true cargo nextest run --locked --offline -p lillm-telemetry -p lillm-cli \
  -E 'test(parquet_export::tests::) | test(metrics_snapshot_preserves_single_and_multi_run_jsonl)' \
  --no-fail-fast
```

13 selected tests passed, including cancellation before scanning and after
writing temporary output.

## Widened residual

The K=2 Loop CPU fixture lowered same-batch CE from `5.624781` to `4.023178`.
Independent held-out scoring matched validation CE `4.652638`, perplexity
`104.861273` and BPB `5.369871`. The trained checkpoint generated `"  rc"`.
The fixture checks every logical block's branch diagnostics, cached/full-prefix
parity and SafeTensors reload. A separate cancellation fixture compares losses,
sampled depths, schedule, tensor values and counters through exact resume.

## Hashed n-gram memory

The hashed-memory Loop fixture lowered same-batch CE from `5.592329` to
`3.773582`. Its validation BPB was `5.260818` and it generated `"  is"`.
The fixture verifies that training updates both tables and the projection,
that reserved rows stay zero, and that exact restart restores the tables and
optimiser state. It does not show improvement over a matched control.

## Curriculum and host timing

Fit the optional score cache with `lillm data prepare --difficulty-buckets 4`.
Use `lillm data inspect --tokenizer <id> --difficulty-buckets 4 <dataset-id>`
to read the verified digest. Opt in under `[sampling.curriculum]` with
`buckets`, `scores_sha256` and `warmup_raw_targets`. `[sampling]` also accepts
`max_epochs` and `fixed_windows`. Omitted sampling settings preserve the
legacy recipe digest and data order.

The CPU worker fixture fits four buckets to three eligible training
documents and completes two passes. Every eligible raw target repeats once;
the original bytes match the source denominator on each pass. The validation
event records the realised bucket histogram and two effective token epochs.

Parquet `lillm.events.v3` added typed step timing, MFU and exposure columns.
`lillm.events.v4` adds stress and retention measurements. Tests read all four
versions and preserve unknown values as null. Hardware reference peaks come
from [NVIDIA's GA102 whitepaper, table 9, pp. 44–45](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf):
35.6 TFLOP/s for non-tensor FP32 and 71 TFLOP/s for dense BF16 with FP32
accumulation. These are not measured performance.

## Averaged weights and matched-quality receipts

The worker fixture trains four steps with EMA activation at step one. It
exports and evaluates both the terminal EMA and a weighted tail of steps two
and four. An independent f64 scorer reads the published SafeTensors and
matches worker CE on the same held-out bytes. None of the derived outputs
contains optimiser state.

The comparison fixture sums booked joules and cost through the exact
validation receipt, excluding later charges. The test tariff and power bound
are simulated. The supervisor acknowledges a receipt without granting more
work. Its active-time totals include verified failed and replayed attempts;
missing duration or incompatible energy sources leave the affected axis
unavailable.

The shared DPO/GRPO fixture seals two receipts per branch, one before updates
and one at the terminal checkpoint. CLI and HTTP replay the same pinned
observations and exclude test scores. At threshold `0` BPB both branches are
censored. No comparable receipt exists for the shared starting SFT cut, so
the report does not assign that cut zero cost.

## Statistical baseline and scoped budgets

The CPU worker fits a published count table from the same training prefix as
the selected neural run. Neural, statistical and uniform scores cover the
same held-out targets; generation replays with the same seed. Independent
probability tests cover additive smoothing, segment resets and held-out
isolation. Separate corruption cases reject inconsistent totals, valid
counts with the wrong digest, and truncation.

The reservation transaction checks screened candidates against the frozen
plan. Five scoped ledger tests cover concurrent admissions, retry and replay,
unsettled debt, invalid candidate identity and the independent global cap.
Plan allocations do not approve electricity use.

## Named pretraining plans and synthetic evaluation

The CLI and HTTP dry run check exact frozen recipes and reject changes
outside the declared intervention. The curriculum worker fixture registers a
named plan before training. The energy comparison fixture trains two enrolled
arms and pins their terminal validation. Both have bounded charges, so both
CLI and HTTP report `unmatched`. Isolated ledger cases cover exact joule
counter evidence through shutdown, failed attempts, excluded later work and
counter discontinuity. No physical matched-energy run has taken place.

The CPU worker evaluated trained Dense and Loop checkpoints on the 12
held-out synthetic cases. The Loop sweep scored the same text targets at
R=1–4 and labelled R=4 as beyond the observed training range. Runner tests
checked empirical depths, exact integer answers, the trivial baseline and
cancellation or denied permits. The suite does not establish reasoning
ability or measure electricity by inference depth.

```sh
SQLX_OFFLINE=true cargo nextest run --locked --offline \
  -p lillm-train -p lillm-cli -p lillm-server -p lillm-registry \
  -E 'binary(api) | test(openapi_) | test(records::protocol::) | test(synthetic)' --no-fail-fast
```

19 tests passed. Strict all-target Clippy and `cargo fmt --all -- --check`
passed for this increment.

The metered CPU metrics fixture recorded an owner selection through HTTP and
replayed it through the CLI. The exact evaluation ID, checkpoint and
pre-horizon status survived replay unchanged. A changed rationale conflicted;
the ledger status did not change. The registry tests also verified duplicate
writers and refusal to rewrite or delete the decision, and upgraded a populated
pre-statistical database. The live HTTP OpenAPI document matched the CLI
document. A regression checks that every local schema reference resolves.

## Named evaluation plans

The weight-averaging plan pins a raw checkpoint, its active EMA and the
requested raw ancestors. Each evaluation passed through ordinary worker
admission and agreed with independent scoring. The statistical plan fitted
all three orders to the committed neural prefix, then compared each against
the same neural checkpoint and held-out bytes. HTTP and CLI replayed the same
plan. Preview and registration added no jobs or electricity reservations.
Admission refused preview identities, changed caps and evaluation before its
required fit completed.

The final evaluation and energy increment passed 21 focused Nextest cases,
including the real CLI worker, API replay, comparison policy, cap enforcement
and an OpenAPI reference check. Strict all-target Clippy and rustfmt passed.

## BF16 reference qualification

The bounded Dense reference explicitly rounds both operands to BF16, widens
them and multiplies in FP32. That is a numerical reference, not a native
BF16 kernel or a speed claim. Burn 0.22.1's public matmul does not expose a
BF16-input, FP32-output operation. Widening its already-rounded BF16 result
does not recover the lost precision.

The four `test(cpu_bf16_reference)` checks passed across `lillm-core` and
`lillm-train`. They compare rounded-operand forward and backward arithmetic,
FP32 softmax and cross-entropy, unequal-token accumulation and sub-BF16 AdamW
updates against independent oracles. An interrupted update sequence reloaded
the FP32 model and optimiser Burnpack payloads and reproduced the next
update exactly. This is not a BF16 worker checkpoint or CUDA qualification.

Both opt-in CUDA cases compiled; neither ran:

```sh
SQLX_OFFLINE=true cargo nextest run --locked --offline --no-run \
  -p lillm-core --features cuda \
  -E 'test(cuda_fp32_dense_forward_and_backward_parity) | test(cuda_bf16_reference_and_native_output_gap)'
```

## Read-only NVML target probe

Set `LILLM_NVML_TEST_GPU_UUID` to the target UUID from `nvidia-smi
--query-gpu=uuid,name --format=csv,noheader`, then run:

```sh
SQLX_OFFLINE=true cargo nextest run --locked --offline \
  -p lillm-telemetry --features nvml --run-ignored all -E 'test(nvml::)' \
  --success-output immediate --no-fail-fast
```

Seven tests passed on the target. `NvmlProbe::describe` reported board
power, the cumulative energy counter, utilisation, temperature, clocks and
process enumeration as available. A single sample records no interval
energy. The isolated cases covered missing readings, resets, stale data and
gaps. No CUDA context or electricity ledger was needed for the probe.

## TinyStories acquisition

The pinned download needs `1,943,728,838` raw bytes and about 2.2 GB for
acquisition and indexes, before token shards. The default 300 s worker
deadline includes a final 30 s without new work grants. Payload alone needs
about 58 Mbit/s over the other 270 s, before parsing or meter waits. These
are capacity estimates, not measured throughput. Run the pinned acquisition
only with approved electricity terms and the reconciled project ledger.

## Commands and limits

- `cargo deny check` (2026-11-30): advisories, bans, licences and sources passed; duplicate-version warnings remain.
- `rustix` 1 is approved in [ADR-032](adr/032-dependency-governance.md) for safe OS interfaces; it introduces no repository `unsafe`.
- The metered CPU fixture runs DPO, GRPO, distillation, a real-trainer benchmark and numerical qualification. The benchmark reports CPU throughput only for its measured post-warmup window; the qualification probes do not establish CUDA or full-model BF16 parity.
- The Linux CPU package and both NixOS units evaluated with the default package. The offline dry run needed 2,570 uncached derivations; the package was not built or deployed.

## Electricity

Project spend is **unmeasured/unknown**, not zero. The limit is EUR 15.00 (EUR 12.00 planned, EUR 3.00 locked reserve). No approved tariff, whole-system measurement or bound, attribution policy or run limit is established for physical execution. Fixture (simulated) accounting is refused by production openers by design: any database named `registry.sqlite3` refuses writes until `Ledger::activate_project` completes. CUDA and research results remain unverified.

On Zeus, neither the shell nor systemd supplied `LILLM_HOME`. No LiLLM
worker unit or state directory was found at the checked paths. The CUDA worker
now requires the same absolute configured home as the bootstrap wrapper.
NixOS evaluation confirmed that both units receive the configured home and
reject a separate `--home` in their extra arguments. CUDA execution remains
blocked until the original state and its spend and outstanding reservations
can be identified or reconciled.
