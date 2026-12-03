# LiLLM Studio

Static SvelteKit client (Svelte 5 runes, strict TypeScript, Tailwind v4, shadcn-svelte, Lucide, ECharts) for the local `/api/v1` control plane. See ADR-001–004, ADR-029 and ADR-032.

## Commands

Run inside `frontend/` with Bun.

```sh
bun install
bun run check         # svelte-check, strict
bun run test:unit     # Vitest: decoders, client errors and retries, SSE replay and reconnect
bun run test:e2e      # Playwright against `bun run build` + `bun run preview`
bun run build         # static site in build/
lillm serve --studio frontend/build   # same-origin Studio; restart serve after rebuilding
LILLM_API=http://127.0.0.1:8080 bun run dev   # dev server proxying /api to a loopback lillm serve
```

## Layout

- `contract/openapi.json` is the committed control-plane contract. `bun run contract` regenerates `src/lib/api/openapi.d.ts`. With `LILLM_BIN` set, it first refreshes the contract from `lillm openapi`. `bun run contract:check` fails on drift, dangling `$ref`s or stale types.
- `src/lib/api`: Effect services (HTTP transport, typed errors, SSE replay and reconnect) and Effect Schema decoders for every response and event. Compile-time assertions tie the decoders to the generated types.
- `src/lib/query`: the TanStack Query client factory, typed `queryKeys` and query-option factories over `src/lib/api/endpoints`.
- `src/lib/components/ui`: shadcn-svelte components (the `chart` component is absent: ECharts is the single charting library). `src/lib/components/studio`: Studio components built on them.

## Who owns what

| Concern | Owner |
| --- | --- |
| Routing, layouts, `load` and actions | SvelteKit |
| Local and derived UI state | Svelte 5 runes |
| Remote state: caching, deduplication, staleness, invalidation | `@tanstack/svelte-query` |
| Table sorting, filtering, pagination, selection | `@tanstack/svelte-table`, headless under shadcn-svelte |
| Virtualisation of genuinely large lists | `@tanstack/svelte-virtual` |
| Transport, abort, retry, decoding, SSE, typed failures | Effect 4 (`effect`, `effect/http`) |
| Runtime validation of every API and SSE payload, and of form input | Effect Schema |
| Charts | Apache ECharts |

TanStack Query, Table and Virtual are the owner's preference wherever those concerns arise (ADR-001 and ADR-032, amended 2026-12-02). Data flows UI → TanStack Query → typed Effect service → `/api/v1`:

```svelte
<script lang="ts">
    import { createQuery } from '@tanstack/svelte-query';
    import { jobsQuery } from '#lib/query/options.js';
    import type { JobFilter } from '#lib/query/keys.js';

    const filter = $state<JobFilter>({});
    const jobs = createQuery(() => jobsQuery(filter));
</script>
```

A query rejects with the typed `ApiFailure` from `#lib/api/errors.js`; branch on `error._tag` and use `guidanceFor` for operator advice, never on message strings. Queries never retry on their own because the Effect service already retries idempotent requests with backoff; abandoning a query aborts its request.

The shell and pages written before the amendment still poll through the rune-based `remote()` helper in `src/lib/api/remote.svelte.ts`. New work uses TanStack Query; move a call site across when you next touch it.
