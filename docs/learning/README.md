# Learning guide

Start with the offline worker fixture. It runs the real CLI and supervisor in
a temporary home, fits BPE on train only, checks validation against an f64
reference and generates from the checkpoint. Its ledger charges use test
terms. They do not measure household electricity.

```sh
nix develop --offline
export SQLX_OFFLINE=true
cargo nextest run --locked --offline -p lillm-cli --test cpu_fixture \
  -E 'test(=cpu_fixture_through_cli_worker)' --no-capture
```

1. [Foundations](chapters/01-foundations.md), chapters 1–7: bytes, maths and exact restart.
2. [Adaptation and inference](chapters/02-adaptation-and-inference.md), chapters 8–13: post-training, sampling and shared depth.
3. [Artefacts and measurement](chapters/03-measurement.md), chapters 14–17: exports, counted baselines, averages and comparable cuts.

The [source bibliography](../research/README.md) records the pins. The
[acceptance matrix](../implementation-status.md) says which experiments ran.
The exercises use the CLI and control-plane endpoints until Studio has
browser evidence. For an optional CUDA exercise, follow the
[qualification report](../research/framework-qualification.md) and
[energy rules](../adr/028-energy-budget.md). Do not use a temporary home for
physical GPU execution.
