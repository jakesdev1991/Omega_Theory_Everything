# Empirical preregistration: frozen items

**Status (2026-11-06; reviewed 2026-12-16):** the six freeze items from
`docs/research/COVARIANT_COMPLETION_AND_TEST_GATE.md` §5, frozen as research
choices as far as the project allowed. This is a project-internal freeze, not
an external registration (e.g. OSF); external registration remains open.

**Formalization caveat (2026-12-16).** Items below are program hypotheses, not
results established by the Lean code. `SGBZeroMode.lean` now explicitly records
that it checks algebraic source expressions only; it does not formalize the
scalar ODE, a regular horizon solution, a decaying zero mode, or its physical
threshold. `QRegionCoupling.lean` defines `η` from a selected Planck profile as
an ansatz; its threshold inversion is algebraic and not a physical prediction.
The current branch's Lean build is unverified. The Q-region `Φ` in these files
is not the perspective-specific effective-information relation or RCOD for
causal histories in `CausalInformationalHistory.lean`.

## Frozen items

1. **Theory choice (hypothesis):** Φ is proposed as a dynamical scalar in a
   scalar–Gauss–Bonnet branch of the gravitational action (no direct matter
   coupling, γ=β=1 on the zero-scalar branch). Metric frame: Jordan frame with
   minimal matter. The Lean files check only algebraic pieces and a coupling
   ansatz; they do not establish this physical theory.
2. **Equations and parameters:** action
   `S = ∫√-g [R/(16πG) - ½Z(∇Φ)² - V(Φ) + ½ηΦ²𝒢] + S_m`, massless quadratic
   coupling. One dimensionless parameter λ = η/M². Threshold λ₁ ≈ 0.7256092
   (shooting) / 0.7256128 (Rayleigh–Ritz), uncertainty ~1e-6. Stability domain:
   linear onset only — no nonlinear hairy branch found by shooting
   (`research/nonlinear_hair_negative_result.py`).
3. **Observable-map ansatz:** η is stipulated to equal ℓ_P(Φ)² =
   ℓ_P0²(1-Φ²) (`QRegionCoupling.lean`). For a supplied λ₁, the code
   algebraically solves this chosen profile for Φ* = √(1-λ₁M²/ℓ_P0²).
   This is not a physical prediction until the coupling and threshold are
   independently derived and tested. No target curve is imported into the
   definition of Φ, κ, or any fit.
4. **Data and comparator:** NOT YET NAMED — no immutable dataset release, hashes,
   or holdout selected. Open. GR baseline: Schwarzschild (γ=β=1) on the
   zero-scalar branch.
5. **Decision rule:** NOT YET PUBLISHED — no likelihood/statistic or threshold
   registered. Open. Negative/null outcomes must be reported (see item 6).
6. **Reproduction (historical status):** computations in `research/` are
   scripted and pytest-gated (`tests/`). The Lean corpus was reported green with
   0 sorry / 0 axioms at the time of the 2026-11-06 freeze; that result does not
   validate this later branch. A fresh CI rebuild from the frozen commit was
   the planned second run.

## What this freeze does NOT claim

- No independent-data analysis is claimed.
- The H₀-calibrated depletion simulation is not a registered prediction.
- Items 4 and 5 are honestly open; registering them requires an external
  dataset choice and a statistic, which are decisions for the operator.
