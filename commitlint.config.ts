import type { UserConfig } from "@commitlint/types";

const config: UserConfig = {
  extends: ["@commitlint/config-conventional"],
  rules: {
    // Conventional types only; use the scope for the area (crate, frontend, docs, adr).
    "type-enum": [
      2,
      "always",
      [
        "build",
        "chore",
        "ci",
        "docs",
        "feat",
        "fix",
        "perf",
        "refactor",
        "revert",
        "style",
        "test",
      ],
    ],
    "type-case": [2, "always", "lower-case"],
    "type-empty": [2, "never"],

    "subject-empty": [2, "never"],
    "subject-full-stop": [2, "never", "."],
    "subject-case": [
      2,
      "never",
      ["sentence-case", "start-case", "pascal-case", "upper-case"],
    ],

    // Keep headers readable in git log and GitHub's merge UI.
    "header-max-length": [2, "always", 120],

    // Scopes: lowercase, free-form (core, data, train, inference, telemetry,
    // server, cli, frontend, docs, adr, nix, deps, ci).
    "scope-case": [2, "always", "lower-case"],
  },
};

export default config;
