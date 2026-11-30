# ADR-029: Repository and tooling

- **Status:** Accepted
- **Decision date:** 2026-11-30

## Context

A Rust worker/server plus TypeScript UI merits clear compilation boundaries.

## Decision

Cargo workspace, SvelteKit frontend, Bun, Nix flake, TOML configs, SQLite, OpenAPI-generated TypeScript types, Effect/Schema; pin dependencies and lockfiles after qualification. Apache-2.0 original code. Private/local deployment; no external tracking.

## Alternatives considered

One crate is simpler but mixes concerns; Docker or hosted tracking not required; dependency versions cannot be responsibly frozen without qualification.

## Consequences and trade-offs

Separate code from generated data and secrets. NixOS services and production setup are later implementation work. Assess dataset/model licences separately.

## Validation / evidence still needed

Check workspace, reproducible clean builds, generated contract drift, lint/test and local deployment once implemented.

## References

- [SvelteKit adapters](https://svelte.dev/docs/kit/adapters)
- [Effect source and documentation](https://github.com/Effect-TS/effect)
- [Effect Schema introduction (v4 documentation; version to be qualified)](https://effect.website/docs/v4/schema/introduction)
- [Burn API documentation](https://burn.dev/docs/burn/)
