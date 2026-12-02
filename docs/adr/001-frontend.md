# ADR-001: Frontend framework

- **Status:** Accepted — amended by specification revision 2 (2026-11-30) and the owner's TanStack amendment (2026-12-02)
- **Decision date:** 2026-11-30

## Context

A rich local web UI is useful for exploring training; ML code must remain Rust, not necessarily presentation.

## Decision

Use SvelteKit, TypeScript, TailwindCSS, Effect TS and Effect Schema (`effect/Schema`). Use a static adapter with SPA routing as appropriate, served by Rust. Effect owns typed failures, asynchronous workflows, cancellation and service boundaries; Schema validates untrusted API and SSE payloads at runtime. Generated OpenAPI types and runtime schemas must agree. Keep UI state in Svelte; no duplicate state system.

## TanStack amendment (2026-12-02)

The owner directs that Studio prefers `@tanstack/svelte-query` for remote state (caching, deduplication, staleness, invalidation), `@tanstack/svelte-table` for headless table state and `@tanstack/svelte-virtual` for large lists, wherever those concerns arise. Query functions call the typed Effect services, so local UI state stays in Svelte runes and remote state has one owner. The approved stack is recorded in ADR-032.

## Alternatives considered

Topcoat or Leptos preserve Rust throughout but increase frontend risk; plain TypeScript is simpler but loses the approved typed-effect and schema approach.

## Consequences and trade-offs

No production Node server required; static hosting must support deep-link fallback without swallowing API 404s. Effect major version and dependency pins remain to be qualified.

## Validation / evidence still needed

Build static assets; validate direct navigation, API failures, malformed events, stream reconnection and cancellation. Verify stable Effect and Svelte integration.

## References

- [SvelteKit adapters](https://svelte.dev/docs/kit/adapters)
- [Effect source and documentation](https://github.com/Effect-TS/effect)
- [Effect Schema introduction (v4 documentation; version to be qualified)](https://effect.website/docs/v4/schema/introduction)
