# Q-region overlap to scalar-Gauss-Bonnet coupling (ansatz)

**Status (reviewed 2026-12-16):** an algebraic toy model with an explicit
coupling choice. The earlier “derivation” and “prediction” language overstated
what the Lean source establishes. `lean_proofs/QRegionCoupling.lean` has not
been kernel-verified on the current branch; historical CI results from an
earlier revision do not validate this branch.

## What the Lean source defines

The existing Q-region model supplies a pair scalar `Φ`, mutual information,
and an entropy-normalized overlap. `DynamicCODScale` supplies a selected
profile

\[
\ell_P(\phi)=\ell_{P0}\sqrt{1-\phi^2}.
\]

`QRegionCoupling.etaFromPhi` makes the additional modeling choice

\[
\eta(\phi):=\ell_P(\phi)^2.
\]

Given that definition and the stated domain condition, Lean proves algebraic
identities and bounds including

\[
\eta(\phi)=\ell_{P0}^2(1-\phi^2),
\qquad 0\leq\eta(\phi)\leq\ell_{P0}^2,
\]

as well as endpoint, monotonicity, and pair-level consequences. `thresholdOverlap`
solves this chosen expression for an externally supplied `lam₁`; it does not
establish that a physical scalarization threshold has that value.

## What is not established

The file does not formalize or derive the proposed curvature scaling
\(\mathcal G\sim1/\ell_P^4\), a scalar-Gauss-Bonnet field equation, a zero-mode
solution, a physical threshold, or a connection to observations. The
identification \(\eta=\ell_P(\phi)^2\) is a constitutive ansatz, not a
consequence of dynamics. Algebraic correctness of that ansatz does not validate
it physically.

The `Φ` here is the existing Q-region pair scalar. It is **not** the
perspective-specific effective-information relation in
`CausalInformationalHistory.lean`, and it is not a measure of causal lineage,
retention, communication, or observer-relative manifested reality. The current
COD/RCOD formulas are not identified with those observer-history concepts.

The separate `docs/research/GAUSS_BONNET_SCALARIZATION.md` records a numerical
candidate-model calculation. Neither that calculation nor this algebraic
profile bridge establishes an observer-dependent collapse law or a global
physical absence of consequences for an observer-inaccessible record.
