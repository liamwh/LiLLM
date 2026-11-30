# ADR-031: Unsafe code policy for memory-mapped token shards

- **Status:** Accepted (owner dependency-governance amendment, 2026-11-30)
- **Decision date:** 2026-11-30

## Context

The specification requires versioned token shards to be memory-mapped immutable
files (§3.3) so that datasets are never duplicated in RAM, and at the same time
every crate carried `#![forbid(unsafe_code)]`. `memmap2::Mmap::map` is an `unsafe`
function because mapping a file that is truncated or modified in place is undefined
behaviour. The two requirements conflict unless the unsafe surface is bounded and
audited.

## Decision

1. Every crate keeps the strict default: `#![forbid(unsafe_code)]` in `lillm-core`,
   `lillm-telemetry`, `lillm-registry`, `lillm-train`, `lillm-inference`,
   `lillm-server` and `lillm-cli`.
2. `lillm-data` uses `#![deny(unsafe_code)]` and contains exactly **one**
   `#[allow(unsafe_code)]` function: the file-backed memory mapping of a shard.
   The function body performs only the `Mmap::map(&file)` call.
3. Documented safety invariants of that function (repeated in its `# Safety`
   section and enforced by the caller):
   - the file is opened read-only and its length was validated against the
     `LTS1` header (offset table, token count, digest) before mapping;
   - the token stream offset is 2-byte aligned (the format pads the header);
   - shard files are published atomically (temp file + `fsync` + rename) and are
     **immutable afterwards**: nothing in LiLLM opens a published shard for
     writing, truncation or deletion while a mapping may exist; cleanup commands
     never touch shards referenced by a manifest;
   - the mapping is dropped before any cleanup may remove the file.
4. If these invariants cannot be established for a platform or a format revision,
   the implementation falls back to a safe buffered positional reader and the
   limitation is documented (an explicit error, never a silent change of
   semantics).

## Alternatives considered

Buffered positional reads only (no unsafe at all) — safe but abandons the
specified zero-copy access pattern for multi-gigabyte TinyStories shards. A
blanket `allow(unsafe_code)` on the crate — rejected: it would hide unrelated
unsafe code from review.

## Consequences and trade-offs

The unsafe surface is one function in one crate and is reviewed against the
invariants above. `cargo clippy -- -W clippy::unsafe_code` and a grep for
`unsafe` are part of the final audit; any other `unsafe` token in project code is
a defect.

## Validation / evidence still needed

Shard round-trip and truncation-rejection tests in `lillm-data`; the mapping
function's unit test covering a truncated and a misaligned file; the audit grep
recorded in `docs/implementation-status.md`.

## References

- [memmap2](https://docs.rs/memmap2/) 0.9.12
- Rust reference, undefined behaviour of `memmap2::Mmap::map` (documented in the crate)
