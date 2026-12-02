---
description: LiLLM Studio frontend ownership — TanStack Query/Table/Virtual (owner preference), Effect 4 and Effect Schema, ECharts; no competing chart or validation library, no Effect 3 packages, no raw $fetch
condition: '\b(layerchart|zod|valibot|arktype|sveltekit-superforms|formsnap)\b|from [''"]@effect/(platform|rpc|sql|cluster|opentelemetry)|\$fetch\('
scope: "tool:edit(*.ts), tool:write(*.ts), tool:edit(*.svelte), tool:write(*.svelte), tool:edit(**/package.json), tool:write(**/package.json)"
---

# LiLLM Studio frontend ownership

You were about to add a competing charting or validation library, an Effect 3
package, or a raw `$fetch` call to LiLLM Studio. Stop.

This rule adds LiLLM's boundaries to the global TanStack ownership standard of
the same name; both apply. The owner prefers TanStack for its domains here
(ADR-001 and ADR-032, amended 2026-12-02):

| Concern | Owner |
|---|---|
| Routing, layouts, load/actions | SvelteKit |
| Local and derived UI state | Svelte 5 runes |
| Remote state: caching, dedupe, stale/refetch, mutations, invalidation | `@tanstack/svelte-query` |
| Table sorting, filtering, pagination, selection | `@tanstack/svelte-table`, headless under shadcn-svelte |
| Virtualisation of genuinely large lists | `@tanstack/svelte-virtual` |
| API clients, typed services, SSE streams, retries, errors | Effect 4 (`effect`, `effect/http`) |
| Runtime validation of every API and SSE payload, and of form/config inputs | Effect Schema |
| Generated API types | `openapi-typescript`, kept consistent with the schemas |
| Charts | Apache ECharts |

- Data flows UI → TanStack Query → typed Effect service → `/api/v1`. A query
  function calls the Effect service; components leave `fetch` to that service.
- LiLLM is on Effect 4, where HTTP lives at `effect/http`. `@effect/*` packages
  are the Effect 3 surface; do not mix the two APIs.
- ECharts is the single charting library (ADR-002), so the shadcn-svelte
  `chart` component is deliberately absent. Effect Schema is the single
  validator (ADR-032).

Re-plan the edit against this table, then proceed.
