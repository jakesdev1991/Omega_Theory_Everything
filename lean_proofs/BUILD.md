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

## Verification status (2026-12-16)

The `lake build SGBZeroMode` line was marked verified in the original build
note, but PR #194's Lean CI did not reach Lake: its Python source-audit
preflight failed first. Re-running that preflight against the PR base
(`9389caf`) reproduced the failures: `QRegionCoupling.lean` lacked a
`PROOF_AUDIT.md` entry, the declaration-parity baseline lacked entries for
`QRegionCoupling.lean` and `SGBZeroMode.lean` while `ToE.lean` and `lakefile.lean`
had changed, and the plain-text mirrors were missing or stale for
`QRegionCoupling`, `SGBZeroMode`, and `ToE`. The current audited working tree
passes the 111-test preflight,
parity, mirror, axiom, vacuity, and statement-audit checks. This sandbox still
has no Lean/Lake executable, so the current branch has not yet had a pinned
Lean 4.32.0 build or kernel check; do not treat the preflight results as
compiler verification.
