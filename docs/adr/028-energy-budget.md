# ADR-028: Energy budget

- **Status:** Accepted — amended by specification revision 2 and by the owner's bounded-autonomy amendment (2026-11-30) — qualification required
- **Decision date:** 2026-11-30

## Context

Total project electricity expenditure must not exceed EUR 15 (revision 2; previously EUR 10).

## Decision

Total project electricity expenditure must not exceed **EUR 15.00**: EUR 12.00 planned and EUR 3.00 locked contingency, released only by an explicit owner decision with persistent audit. The project-wide ledger covers preparation, testing, training, evaluation, exports and shutdown, including failures. One GPU-intensive job at a time; stop/checkpoint before limits; reserve shutdown energy. Substantial paid runs require measured wall consumption or a verified conservative upper bound and the actual tariff, both owner-approved with validity windows; bounded autonomous development runs are governed by the allowance below. Existing spending, outstanding reservations and approvals are never reset by the revision; an audited, idempotent migration moves a revision 1 ledger (EUR 10/8/2) to the new ceiling and blocks new jobs if the invariant cannot be preserved.

### Autonomous development allowance (owner amendment, 2026-11-30)

Agents work with bounded autonomy; they do not check in for individual GPU runs inside this envelope.

- **No approval needed:** CUDA-enabled compilation (`--features cuda` build, check, clippy, `nextest --no-run`) and read-only GPU capability inspection (`nvidia-smi` queries, NVML probes). These consume no GPU compute.
- **Allowance:** EUR 1.50 of the existing EUR 12.00 planned amount (not additional) funds autonomous development and verification: bounded CUDA correctness tests, CPU/GPU parity tests, smoke tests and microbenchmarks.
- **Duration:** at most five minutes per autonomous GPU invocation (default and hard limit).
- **Every GPU compute operation** takes the shared GPU lease (ADR-004) and is charged conservatively (full-host wall bound x elapsed time plus a shutdown margin; no baseline subtraction).
- **Cumulative enforcement** across agents, invocations and restarts. A reservation that is never settled (killed process, power loss) stays held at its full reserved cost and is never released.
- **Bootstrap accounting** until the production ledger is operational: `scripts/gpu-run.sh` with `configs/bootstrap-energy.env` (persistent append-only ledger under `$LILLM_HOME`, 1000 W wall bound, 0.60 EUR/kWh tariff). These values are deliberately conservative upper bounds, not an approved tariff or measurement for research runs. When the production ledger is operational its history is imported as owner external entries; nothing is reset.
- **Owner approval still required for:** substantial training runs, spend beyond the allowance, GPU power-limit or clock changes, and any release of the contingency reserve.
- **Unrelated GPU workloads** are never interrupted, with one exception: the owner permits stopping the Strata workload (`strata.service`, `strata-abliterated.service`, defined in the owner's infra repository, `hosts/zeus/strata.nix`) for LiLLM training. Nothing else on the GPU may be stopped or reconfigured.
- The EUR 15 global ceiling and the EUR 3 locked reserve are unchanged.

## Revision history

### Revision 2 amendment (2026-11-30)

Revision 1 set a EUR 10 ceiling (EUR 8 planned, EUR 2 reserve). The owner increased the ceiling to EUR 15 (EUR 12 planned, EUR 3 reserve) in specification revision 2 after reviewing the proposed metrics, interoperability and recurrent-depth features. No spending is authorised by this amendment; prior approvals and spend carry over (spec §0.3, §2.1, A18/A28).

<details>
<summary>Previous decision (revision 1, accepted 2026-11-30)</summary>

Plan EUR 8, reserve EUR 2; enforce project-wide ledger for preparation, testing, training, evaluation and checkpointing, including failures. One GPU-intensive job at a time; stop/checkpoint before limits, reserve shutdown energy. Require measured wall consumption or verified conservative upper bound and actual tariff before paid runs.

</details>

### Owner amendment: bounded agent autonomy (2026-11-30)

The owner wants agents to proceed on bounded GPU development without per-run approval. The blanket requirement of owner approval for GPU jobs, and of an approved tariff/bound before any paid GPU experiment, is replaced by the allowance above. No change to the EUR 15 ceiling or EUR 3 reserve; the allowance is carved out of the EUR 12 planned amount (spec §2.1 budget table).

<details>
<summary>Previous wording (agent rules before this amendment)</summary>

Do not start paid GPU experiments without an approved budget and verified energy-accounting strategy (owner-approved tariff and wall meter or conservative bound). Never stop or reconfigure existing GPU workloads.

</details>


## Alternatives considered

NVML alone undercounts system power; runtime-only estimate without validated bound cannot guarantee cap.

## Consequences and trade-offs

Define attribution on shared machine before execution; fail closed if measurement unavailable and no verified bound. Only the autonomous development allowance is pre-authorised; every other expenditure needs owner approval.

## Validation / evidence still needed

Test ledger across restarts, counter resets, concurrent reservations, missing telemetry and emergency stop.

## References

- [NVIDIA NVML API reference](https://docs.nvidia.com/deploy/nvml-api/)
