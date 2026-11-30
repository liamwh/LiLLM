# ADR-004: Independent training worker

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

Training must survive browser closure and web server restarts.

## Decision

Use a separate Rust worker process under a lifecycle mechanism independent of the web server; CLI and GUI share orchestration. REST for commands, SSE for live events; durable job records and a single GPU job lease.

## Alternatives considered

In-process tasks are simpler but coupled to the server; WebSockets add bidirectional complexity; distributed queues are excessive.

## Consequences and trade-offs

Process ownership, crash recovery, lease reconciliation and event replay need explicit handling. SSE reconnect must not restart training.

## Validation / evidence still needed

Restart UI/server during a small run; verify continuing training, reconnect, cancellation and recovery.

## References

No external research claim; local engineering trade-off.
