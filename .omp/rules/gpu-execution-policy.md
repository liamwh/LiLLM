---
description: Route GPU compute through LiLLM's shared lease and electricity ledger; compile and inspect CUDA without asking
condition: '(?:\bnvidia-smi\b[^;\n&|]*\s(?:-pl|--power-limit|-lgc|--lock-gpu-clocks|-lmc|--lock-memory-clocks|-rgc|-rmc|-pm|-r\b|--gpu-reset)(?:[=\s]|$)|\bcargo\s+(?:nextest\s+run|run|bench|test)\b(?![^;\n&|]*--no-run\b)[^;\n&|]*(?:--features[=\s]+[^;\n&|]*\bcuda\b|--all-features\b)|\blillm\s+(?:train|qualify|bench|eval|generate)\b)'
scope: "tool:bash"
interruptMode: never
---

Read [ADR-028](docs/adr/028-energy-budget.md) before starting GPU compute. CUDA
compilation and read-only inspection do not require approval or the lease.

Bounded CUDA correctness, parity and smoke tests and microbenchmarks need no
per-run approval. Use the configured `LILLM_HOME`, shared GPU lease and active
electricity ledger. Stay within the EUR 1.50 cumulative allowance and five
minutes per invocation. Bootstrap commands, before SQLx cutover:

```sh
scripts/gpu-run.sh --label <what> -- <command>   # --seconds N (max 300)
scripts/gpu-run.sh --status                      # allowance remaining
```

If admission refuses, report the blocker and continue on CPU. After cutover,
use production accounting; do not reopen bootstrap or bypass the lease.

Ask before substantial training, spending beyond the allowance, changing GPU
power or clocks, or releasing reserve. Only Zeus's two Strata services may
be gracefully paused for authorised work. Record and restore their prior
running state; leave other workloads alone.
