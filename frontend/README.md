# LiLLM Studio

Approved stack: SvelteKit, TypeScript, TailwindCSS, Effect TS, Effect Schema (`effect/Schema`), Apache ECharts and Bun. Serve static assets from Axum. See ADR-001, ADR-002, ADR-003 and ADR-029.

This directory is intentionally not an installed SvelteKit app. The agent should create the actual SvelteKit configuration, package dependencies and Bun lockfile after verifying versions. Use strict TypeScript and runtime decoding of untrusted API/SSE payloads. Do not mistake static TypeScript types for validation.

Intended areas: overview, datasets, tokenizer, architecture, experiments, checkpoints, playground, interpretability, learning and energy. Keep chart rendering client-side and provide textual alternatives. All displayed experiment metrics must come from real runs or clearly labelled fixtures.
