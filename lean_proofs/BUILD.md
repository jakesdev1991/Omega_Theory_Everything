# Building the Lean corpus

Toolchain: `leanprover/lean4:v4.32.0` (see `lean-toolchain`), Mathlib pinned
in `lake-manifest.json` (mathlib4 v4.32.0). Same lake setup as the
EvidenceGraph kernel in master_dork_engine `lean/` — copied configuration,
kernel files themselves live in the dork engine repo.

```bash
cd lean_proofs
lake build SGBZeroMode   # targeted module build (verified 2026-12-16)
lake build ToE           # full corpus (default target; heavy)
```

`.lake/` build artifacts are gitignored. If `lake` is not on PATH, use
`~/.elan/bin/lake`.
