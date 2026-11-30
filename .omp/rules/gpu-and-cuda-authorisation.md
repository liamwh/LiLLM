---
description: Never run CUDA/GPU builds, tests or training without explicit owner authorisation (electricity budget, single GPU lease)
condition: '(?:--features[= ]\S*cuda|--all-features|\bcuda\b.*\bnextest\b|\bnextest\b.*\bcuda\b|lillm\s+(?:train|bench|eval|generate)\b)'
scope: "tool:bash"
---

You were about to run a command that can use the GPU. Stop.

All project electricity counts against the EUR 15.00 ceiling (ADR-028), and the
GPU is protected by one process-level job lease (ADR-004). CPU is the default.

- Do not run CUDA-feature builds/tests (`--features cuda`, `--all-features`) or
  `lillm` training/benchmark/eval/generate commands unless the owner has
  authorised this exact run and the energy-accounting strategy is in place.
- Never start a GPU job that could compete with an existing GPU workload, and
  never stop or reconfigure one.
- Nextest `gpu` test group serialisation is supplementary; it does not replace
  the lease or the budget authorisation.

If the task can be verified on CPU (`cargo nextest run`), do that instead and
state that the CUDA path was not exercised. Then proceed.
