---
description: LiLLM Studio frontend architecture — Effect and Effect Schema own services and validation; no TanStack libraries (overrides the global rule of the same name)
condition: '@tanstack/|\$fetch\('
scope: "tool:edit(*.ts), tool:write(*.ts), tool:edit(*.svelte), tool:write(*.svelte), tool:edit(**/package.json), tool:write(**/package.json)"
---

You were about to introduce a TanStack library or a raw `$fetch` into LiLLM
Studio. Stop. This project deliberately differs from the global TanStack rule.

LiLLM Studio (SvelteKit, Svelte 5, TypeScript, Tailwind, shadcn-svelte) uses:

| Concern | Owner |
|---|---|
| Routing, layouts, load/actions | SvelteKit |
| Local and derived UI state | Svelte 5 runes |
| API clients, typed services, SSE streams, retries, errors | Effect |
| Runtime validation of API and SSE payloads | Effect Schema |
| Generated API types | `openapi-typescript`, kept consistent with the schemas |
| Charts | Apache ECharts |

- Do not add `@tanstack/*` packages (Query, Table, Form, Virtual, Hotkeys).
  Effect plus runes already own remote state and validation here; a second
  abstraction competes with them.
- Every API and SSE payload is validated at the TypeScript boundary with Effect
  Schema (AGENTS.md). Do not call `fetch`/`$fetch` from components; go through a
  typed Effect service.

Re-plan the edit with Effect services and runes, then proceed.
