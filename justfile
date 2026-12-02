# LiLLM development tasks.
#
# Bootstrap scope: git-hook tooling and repository checks. Training, data and
# GPU-qualification recipes arrive with the implementation (see spec.md).

# List available recipes.
default:
    @just --list

# ---- Git hooks (prek) -------------------------------------------------------

# Install prek hooks (pre-commit, commit-msg, pre-push).
hooks-install:
    @echo "🪝 Installing prek hooks..."
    @prek install
    @echo "✅ Hooks installed"

# Uninstall prek hooks.
hooks-uninstall:
    @echo "🪝 Uninstalling prek hooks..."
    @prek uninstall
    @echo "✅ Hooks uninstalled"

# Run every hook against all files.
hooks-run-all:
    @prek run --all-files

# Validate the hook configuration.
hooks-validate:
    @prek validate-config .pre-commit-config.yaml

# ---- Rust -------------------------------------------------------------------

# Format Rust code.
fmt:
    @cargo fmt --all

# Check formatting without writing.
fmt-check:
    @cargo fmt --all --check

# Clippy across the workspace.
lint:
    @cargo clippy --workspace --all-targets --all-features -- -D warnings

# ---- Frontend ---------------------------------------------------------------

# Install Studio dependencies (writes frontend/bun.lock when dependencies changed).
fe-install:
    @cd frontend && bun install

# Run the LiLLM Studio dev server (SvelteKit + Vite via Bun). /api is proxied to `lillm serve`.
fe-dev:
    @cd frontend && bun run dev

alias dev := fe-dev

# ---- Documentation ----------------------------------------------------------

# Lint all Markdown.
lint-md:
    @markdownlint --config .markdownlint.jsonc '**/*.md'

# ---- Conventional Commits and releases (cocogitto) ---------------------------

# Create a Conventional Commit, e.g. `just commit feat "add rope" core`.
commit type message scope="":
    @cog commit {{type}} "{{message}}" {{scope}}

# Verify every commit in history against Conventional Commits and cog.toml scopes.
commits-check:
    @cog check --ignore-merge-commits --ignore-fixup-commits

# Show the changelog for unreleased commits.
changelog:
    @cog changelog

# Dry-run the next automatic version bump (no files, commit or tag written).
release-dry-run:
    @cog bump --auto --dry-run
