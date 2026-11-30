---
description: GPU execution policy — bounded autonomous CUDA runs go through scripts/gpu-run.sh within the EUR 1.50 development allowance; training, power-limit changes and reserve release need owner approval
condition: '^(?![\s\S]*(?:gpu-run\.sh|--no-run))[\s\S]*(?:cargo\s+(?:nextest\s+run|run|bench|test)\b[^\n]*(?:--features[= ]\S*cuda|--all-features)|\blillm\s+(?:train|qualify|bench|eval|generate)\b|nvidia-smi\s+(?:-pl|--power-limit|-lgc|--lock-gpu-clocks|-lmc|--lock-memory-clocks|-rgc|-rmc|-pm|-r\b|--gpu-reset))'
scope: "tool:bash"
---

You were about to run GPU compute outside the bounded-autonomy path, or to change
GPU power/clock settings. Re-plan with the policy below (ADR-028, owner amendment
2026-11-30), then proceed. You do not need to ask the owner for bounded runs.

**Free, no approval, no accounting:** CUDA-enabled compilation (`--features cuda`
build, check, clippy, `nextest --no-run`) and read-only inspection (`nvidia-smi`
queries, NVML probes).

**Autonomous, within the EUR 1.50 development allowance:** bounded CUDA correctness
tests, CPU/GPU parity tests, smoke tests and microbenchmarks. Run them through the
wrapper, which takes the shared GPU lease, enforces the five-minute limit and books
a conservative charge in a persistent ledger shared by all agents and restarts:

```sh
scripts/gpu-run.sh --label <what> -- <command>   # --seconds N (max 300)
scripts/gpu-run.sh --status                      # allowance remaining
```

If the wrapper refuses (lease held, allowance exhausted), do not work around it.
Report the blocker and continue with CPU work.

**Owner approval required:** substantial training runs, spend beyond the allowance,
GPU power-limit or clock changes, and any release of the EUR 3 contingency reserve.
Do not bypass the wrapper or edit the ledger to fit more runs in.

**Other GPU users:** never interrupt unrelated GPU workloads. The one exception is
the Strata workload (`strata.service`, `strata-abliterated.service`), which the
owner permits stopping for LiLLM training. Nextest's `gpu` test group is
supplementary; it does not replace the lease or the ledger.
