# ADR-003: HTTP backend

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

A small local control plane needs stable APIs, not a novel web framework.

## Decision

Use Axum/Tokio, Tower middleware and utoipa OpenAPI. Generate TypeScript contracts; validate wire data using Effect Schema.

## Alternatives considered

Actix, Rocket and Tako are possible; Topcoat is no longer needed for frontend rendering.

## Consequences and trade-offs

Keep GPU work out of async handlers. Do not expose unauthenticated job control publicly; bind locally or use an authenticated private access layer.

## Validation / evidence still needed

Check API contract drift, invalid requests, routing, cancellation and access boundaries.

## References

No external research claim; local engineering trade-off.
