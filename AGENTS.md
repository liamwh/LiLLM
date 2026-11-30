# Working on LiLLM

This is a repository bootstrap, not the implementation specification. Read `README.md`, `docs/adr/README.md` and the applicable ADRs before changing code. The owner will supply a separate implementation spec.

- Treat accepted decisions as constraints; document proposed changes in an ADR before proceeding.
- ML application code must be Rust. Frontend uses SvelteKit, TypeScript, TailwindCSS, Effect and Effect Schema. No handwritten CSS in Svelte components unless genuinely necessary and justified.
- Do not claim a placeholder, unexecuted test or synthetic chart is a working feature or measured result.
- Do not start paid GPU experiments without an approved budget and verified energy-accounting strategy. All project electricity counts, even failed runs. No competing GPU jobs without explicit coordination.
- Qualify Burn/CUDA on the actual hardware before committing to expensive training. Verify gradient flow and numerical correctness independently.
- Keep mathematical documentation above significant Rust functions: equations, dimensions, assumptions, source references and numerical stability considerations.
- Prefer complete, tested reference algorithms before fused optimisations. No arbitrary changes to experiment parameters during recovery.
- Validate API and SSE payloads at the TypeScript runtime boundary with Effect Schema; keep generated API types and schemas consistent.
- Keep generated datasets, checkpoints, weights, credentials, experiment logs and build output out of Git. Commit dependency lockfiles once generated.
- Run `just hooks-install` after cloning; prek enforces secrets, path safety, hygiene, rustfmt, clippy, JSON/Markdown lint and Conventional Commits (Cocogitto, scopes in `cog.toml`). Fix hook failures at the source, never with `--no-verify`.
- Report evidence, limitations and any decisions not approved by the owner. Never fabricate results.
