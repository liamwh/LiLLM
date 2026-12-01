# ADR-028: Energy budget

- **Status:** Accepted — amended by specification revision 2 and by the owner's bounded-autonomy amendment (2026-11-30) — qualification required
- **Decision date:** 2026-11-30

## Context

Total project electricity expenditure must not exceed EUR 15 (revision 2; previously EUR 10).

## Decision

Total project electricity expenditure must not exceed **EUR 15.00**: EUR 12.00 planned and EUR 3.00 locked contingency, released only by an explicit owner decision with persistent audit. The project-wide ledger covers preparation, testing, training, evaluation, exports and shutdown, including failures. One GPU-intensive job at a time; stop/checkpoint before limits; reserve shutdown energy. Substantial paid runs require measured wall consumption or a verified conservative upper bound and the actual tariff, both owner-approved with validity windows; bounded autonomous development runs are governed by the allowance below. Existing spending, outstanding reservations and approvals are never reset by the revision; an audited, idempotent migration moves a revision 1 ledger (EUR 10/8/2) to the new ceiling and blocks new jobs if the invariant cannot be preserved.

### Autonomous development allowance (owner amendment, 2026-11-30)

Agents work with bounded autonomy; they do not check in for individual GPU runs inside this envelope.

- CUDA-enabled compilation and read-only GPU capability inspection need no per-run approval or GPU lease. Their electricity still counts towards the project total.
- **Allowance:** EUR 1.50 of the existing EUR 12.00 planned amount (not additional) funds autonomous development and verification: bounded CUDA correctness tests, CPU/GPU parity tests, smoke tests and microbenchmarks.
- **Duration:** at most five minutes per autonomous GPU invocation (default and hard limit).
- All GPU compute uses the same configured, canonical `$LILLM_HOME` for agents and workers, irrespective of checkout. Acquire the exclusive lock on `locks/gpu.lock` before admission. Do not replace its inode. Timeouts and cancellation stop the entire managed computation before releasing the lease.
- Charge full-host electricity conservatively and include startup, shutdown and accounting gaps. Enforce the development and project caps cumulatively across agents, invocations and restarts. Persist reservations before execution; keep an unresolved reservation at full value until it can be reconciled.
- Until production cutover, use `scripts/gpu-run.sh` and `$LILLM_HOME/bootstrap-energy.ledger`. The configurable defaults in `configs/bootstrap-energy.env` are **unverified conservative estimates**: 1000 W wall power and EUR 0.60/kWh. They are neither measurements nor a validated upper bound or tariff for research. Do not substitute GPU board power for wall power.
- The bootstrap wrapper requires Linux cgroup v2 and the host's systemd user manager. If cleanup cannot prove the managed cgroup is empty or Strata restoration fails, the durable recovery gate blocks further GPU admission. Run `scripts/gpu-run.sh --recover` against the same `LILLM_HOME` after correcting the reported problem.
- Cutover takes the same lease and freezes bootstrap writes before importing settled charges and unresolved reservations into `$LILLM_HOME/registry.sqlite3`. Retries must not double-book any entry or reopen bootstrap accounting. Once imported, only the SQLx ledger admits and accounts for new work; retain the bootstrap file as audit evidence.
- Run `cargo run -p lillm-cli --bin lillm-activate-energy-ledger` with the worker's `LILLM_HOME` when the production path is ready. If cutover fails, fix the error and retry against the same state. Do not remove the retirement marker to resume bootstrap.
- **Owner approval still required for:** substantial training runs, spend beyond the allowance, GPU power-limit or clock changes, and any release of the contingency reserve.
- Never interfere with other GPU workloads. On Zeus, the owner permits a graceful pause of `strata.service` and `strata-abliterated.service` for authorised LiLLM GPU work. Record which units were running before stopping them. Restore only those units after the managed compute has stopped, including on failure or cancellation. Leave the recovery record intact if restoration fails. The units are configured in `~/git/infra/hosts/zeus/strata.nix`.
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

Define shared-host attribution before execution. If accounting, the lease or managed execution is unavailable, do not start GPU compute. The autonomous allowance authorises only the development runs listed above.

## Validation / evidence still needed

Verified on Zeus without GPU compute, with isolated temporary state:

- `python3 scripts/test-gpu-run.py`: ledger validation (torn, duplicate, out-of-order and over-limit rows fail closed), cumulative cap, retirement gate, symlinked-home lease aliasing, containment refusal, real systemd user scope timeout, nested `setsid` teardown, cancellation, wrapper `SIGKILL`, and an unrelated process left untouched.
- `python3 scripts/test-gpu-run-strata.py`: `--pause-strata` against a fake `systemctl` on `PATH`. Covers success, partial (only previously running units restored), command failure, cancellation, restore failure (recovery record kept, admission blocked until `--recover` succeeds), and a refused stop (command never started). The real Strata units were `active` before and after.
- `cargo nextest run --locked -p lillm-telemetry --test bootstrap_cutover -p lillm-registry --test gpu_lease_interop --run-ignored all`: idempotent SQLx import and both lease directions (Rust excludes the wrapper; a live wrapper excludes Rust) on the real user manager.

Hardware qualification still requires separately recorded GPU execution evidence.

## References

- [NVIDIA NVML API reference](https://docs.nvidia.com/deploy/nvml-api/)
