#!/usr/bin/env bash
# Lint staged Markdown with markdownlint.
#
# Rules live in .markdownlint.jsonc. The hook is a no-op when markdownlint is not
# installed, so commits are not blocked on machines without the toolchain.
set -uo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT" || exit 1

if ! command -v markdownlint >/dev/null 2>&1; then
  echo "⏭️  markdownlint not installed; skipping Markdown lint"
  exit 0
fi

FILES=()
while IFS= read -r -d '' file; do
  case "$file" in
    *.md) [[ -f "$file" ]] && FILES+=("$file") ;;
  esac
done < <(git diff --cached --name-only -z --diff-filter=ACM)

if ((${#FILES[@]} == 0)); then
  exit 0
fi

echo "📝 Linting Markdown..."
if markdownlint --config .markdownlint.jsonc "${FILES[@]}"; then
  echo "✅ Markdown lint passed"
  exit 0
fi

cat >&2 <<'EOF'

💡 Fix: markdownlint --config .markdownlint.jsonc '**/*.md'
   Auto-fixable issues: add --fix to the same command.
EOF
exit 1
