# LiLLM Studio

Client for the local `/api/v1` control plane (ADR-001, ADR-002, ADR-003, ADR-029, ADR-032). SvelteKit 3 with Svelte 5 runes, strict TypeScript, TailwindCSS v4 and shadcn-svelte (Lucide icons). Production output is a client-only SPA: `adapter-static` writes `build/` with an `index.html` fallback that Axum serves through `lillm serve --studio`.

## Commands

Run inside `frontend/` with Bun.

| Command | Purpose |
| --- | --- |
| `bun install` | Install dependencies (`bun.lock` is committed) |
| `bun run dev` | Vite dev server; `/api` is proxied to the control plane |
| `bun run build` | Static build in `build/` |
| `bun run check` | `svelte-kit sync` and `svelte-check --fail-on-warnings` (the type gate) |
| `bun run test:unit` | Vitest over `src/**/*.spec.ts` |
| `bun run test:e2e` | Playwright against `bun run build` + `bun run preview`; browsers come from `bunx playwright install chromium` |
| `bun run test` | Contract drift, unit and end-to-end tests |
| `bun run contract` | Refresh `contract/openapi.json` and `src/lib/api/openapi.d.ts` |
| `bun run contract:check` | Fail on contract drift or stale generated types |

The dev proxy targets `http://127.0.0.1:8080` (`lillm serve`'s default). Set `LILLM_API` when the control plane listens elsewhere:

```sh
LILLM_API=http://127.0.0.1:18080 bun run dev
```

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
| Generated API types | `openapi-typescript` via `contract/openapi.json` |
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

A query rejects with the typed `ApiFailure` from `#lib/api/errors.js`; branch on `error._tag` and use `guidanceFor` for operator advice, never on message strings. Queries never retry on their own because the Effect service already retries idempotent requests with backoff; abandoning a query aborts its request. Mutations declare their cache semantics with the `queryKeys` factory.

## Layout

| Path | Responsibility |
| --- | --- |
| `contract/openapi.json` | Committed control-plane contract, compared with `lillm openapi` when `LILLM_BIN` is set |
| `scripts/contract.ts` | The one contract pipeline; generates `src/lib/api/openapi.d.ts` |
| `src/lib/api/` | Effect services: `client`, `endpoints`, `errors`, `sse`, `runtime`, and the Schema decoders in `contract.ts` |
| `src/lib/query/` | TanStack Query client factory, `queryKeys` and query-option factories over `src/lib/api/endpoints` |
| `src/lib/components/ui/` | shadcn-svelte components (the `chart` component is absent: ECharts is the single charting library) |

`#lib/*` is the import alias; write it with the `.js` extension (`#lib/query/keys.js`), as the generated components do. Add shadcn-svelte components with `bunx shadcn-svelte@latest add <name>`.

## Not started

Pages, navigation and visual design. `src/routes/+page.svelte` is the scaffold placeholder.
