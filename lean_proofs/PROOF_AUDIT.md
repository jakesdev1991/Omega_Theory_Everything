# Lean proof audit and strengthening pass

Date: 2026-09-26. Scope: source review of all 65 pre-existing proof modules,
plus Lake configuration; the two new proof modules are inventoried below.
The full pinned Lean build and the selected transitive kernel-axiom audit have
now **passed in GitHub CI**. This does not certify physical interpretations or
semantic non-vacuity. Earlier pass-status notes below are historical.

**Radial geometry and build repair, 2026-12-26.** The 2026-12-16 update below
did not compile: `CausalInformationalHistory.lean`, Vol23, Vol27 and
`ProofRegression.lean` had elaboration errors, so `main` had no passing Lean
build from that merge until this repair. `RadialGeometry.lean` is new: it
derives both areal components from the conformal factor, proves the ADM limit
`f'(0) A`, and shows that the isotropic and areal `Φ` labels differ. Conformal
flatness, `Φ = A/ρ` and the specialised ADM integrand remain inputs. The full
build and kernel audit were run locally on the pinned toolchain.

**Observer-relative model update, 2026-12-16.** The current branch adds
`CausalInformationalHistory.lean` and revises Vol23/Vol27/OmegaProtocol to
separate inherited lineage, signal availability, and perspective-specific
discrimination, retention, and communication. The toy descendant case has
causal inheritance and both outcome records available via a semantic
`inheritedRecord` route label but does not manifest the subtle outcome
difference; the alien/archive case uses a separate `archiveAccess` label
without inherited lineage. These labels are provenance metadata, not physical
paths or transmission dynamics. Independent examples also demonstrate
that decoding can succeed while retention fails, and that retention can
succeed while communication fails. A full Lean-source claim scan found
unsupported legacy 0D–4D mapping comments in 17 volume modules and a
Vol36 `topos_from_omega` theorem name that overstated a duplicate excluded-
middle proof as a topos derivation; those correspondences were replaced with
scope disclaimers and the misleading duplicate theorem was retired. The
adjacent `QRegionCoupling` and `SGBZeroMode` modules and their research notes
were also narrowed: an explicit coupling ansatz is not a derivation, and
algebraic source checks do not establish an ODE solution or scalarization
threshold. `DynamicCODScale` and `EMPhiBridge` now also label their `Φ` as
an existing Q-region pair scalar, not a receiver-specific information measure.
These Q-region quantities are not identified with observer-relative causal
histories. The current source inventory is 77 proof modules plus
`lakefile.lean`, and `kernel_audit_targets.json` contains 325 targets. No local
Lean toolchain is available, so the new and changed statements are **not
kernel-verified in this workspace**; the historical CI results below predate
this change and must
not be read as validation of it. The signal-processing semantics do not assert
physical collapse or the absence of physical effects.

**Status note, added 2026-10-12.** This document is the record of the pass
carried out on 2026-09-26; the scope line above describes that day, not today.
Measured on `main` now: 68 proof modules plus `lakefile.lean`, 1,448
declarations (928 theorems, 407 defs, 76 structures, 19 abbrevs, 14 inductives,
4 instances), 260 selected kernel-audit targets, 107 Python/tooling tests, and
all eight `audit_vacuity` ratchets plus the alias baseline at zero. The pinned
build and the kernel gate are green on `main` (CI run 38119532226) and on PR #83
(run 38251369698, which is also the first run of the Phase 6 statement-audit step). The fourteenth pass (Phase 5 exit gate: comment-parity and
text-mirror tooling, documented in `README.md`) changed no declaration, and
neither did the fifteenth (the cited-name check, now a gate in Lean CI) or the
sixteenth (the statement audit below). This note is bookkeeping, not a re-audit.

**Phase 6, the per-declaration statement review, was recorded on 2026-10-12** in
`statement_audit.json`: one row for each of the 161 theorems/lemmas in `Vol*.lean`
whose name carries a lexicon word (163 rows in all), with the dispositions 73
`witness`, 43 `conditional`, 14 `renamed` and 33 `carried` (the last count
ratcheted by the file's own `carried_cap`). The rename pass that followed renamed
sixteen declarations whose names asserted results the statements do not contain —
the six `zeroCurvature_*` Vol05 restatements among them — keeping each row's
disposition and recording the retired name as `previous_name`, which the gate now
checks on every row. The pass and its parity/mirror updates are green on PR #83 (Lean CI
run 38254475070: `lake build ToE`, the 260-target kernel audit — including the renamed
`OmegaProtocol.Vol09.bridge_entanglement_entropy_eq_bh_entropy` — the cited-name gate and
the statement-audit step). `check_statement_audit.py` gates the rows for shape
and existence — a witness or source must be a declaration, a quoted condition
must occur in the statement, a retired name must survive nowhere. The rows are
judgements, not proofs: the per-module findings below are their evidence, and
CI's `lake build ToE` is what makes a named witness more than a string.

**Planck profile matching addition.** `PlanckProfileMatching.lean` compares the
existing chosen profiles: its conditional statements address uniqueness,
endpoint mismatch, the clamped branch and monotonicity of any matching map.
They do not establish that a matching map exists or that the relationship is a
physical law. The new declarations passed the Lean build and kernel audit in
CI run 42114531942 at commit `b8048ae`. A subsequent addition proposes a
matching dictionary, both inverse directions and trajectory contraction; these
new declarations passed the Lean build and transitive kernel audit in CI run
42126178975 at commit `2d7e70e`. See `docs/PLANCK_PROFILE_MATCHING.md`.

`QRegionChannel.lean` proposes a two-bit classical joint distribution and local
bit-flip channel, including normalization, marginals, channel action, bounds,
composition and a nontrivial witness. It does not construct quantum Q-regions,
derive physical dynamics. Its joint-distribution and channel declarations passed
the Lean build and transitive kernel-axiom audit in CI run 42127214338 at commit
`e202364`. Mutual-information and noise-monotonicity proofs passed the Lean
build and kernel audit in CI run 42128816079 at commit `ab6ad24`. Subsequent
normalized-overlap and incompatibility declarations passed Lean build and
kernel audit in CI run 42132144272 at commit `c770dce`.

## Main finding and logical next step

The most important distinction is **correct proof of a weak model** versus
**proof of the intended physical claim**. Absence of declaration-level axioms
or proof holes is necessary but insufficient. The existing singleton model
makes information, distance, flux and asymmetry identically zero. Many later
physical-sounding theorems inherit that degeneracy; others assume the conclusion.

The next step is to construct witnessed non-degenerate models, expose physical
assumptions, and establish converses, sharp bounds and state-transition
invariants. This pass starts that work without silently redefining the legacy
QRegion API or pretending to derive physical laws.

### Highest-priority findings

1. **Log-metric sign:** for positive normalized correlations at a common scale,
   `Kxy * Kyz ≤ Kxz` suffices for the negative-log triangle inequality. An upper
   multiplicative bound points the other way. The legacy zero-information model
   conceals this distinction. `LogCorrelationMetric.lean` adds the general
   sufficient-condition lemma, a real-line example with distance `|x-y|`, and
   a counterexample to the opposite bound. Pair-dependent scales still need a
   separate argument; this does not validate the legacy metric for general data.
2. **Radial sharpness:** the original bound did not state the promised unique
   equality case. Added a weighted squared-error bound and equality iff `Φ=Φ*`.
   Constant chain scale is sufficient, NOT necessary for factorization; corrected
   the prose and added the exact error and an iff characterization.
3. **Budget safety:** per-call admissibility against unchanged headroom is not
   cumulative safety. Added state-changing spend and finite-run success iff
   total cost fits, with exact remaining-balance conservation. Certificates now
   tie their stored cost to the indexed request. Pass five adds a separate
   capacity-bounded ledger and mixed reserve/settle trace conservation. Legacy
   headroom-only settlement still permits arbitrary reclamation; the new ledger
   bounds aggregate refunds but makes no ownership or concurrency claim.
4. **Security gate:** flags supplied by callers are not sanitizer correctness.
   Added executable rejection/acceptance equivalences for the two flags and
   whole-parent preservation, without claiming host isolation is implemented.
5. **Compiler expressiveness:** the current grammar has no input constructor.
   Added input-independence and non-representability of identity, instead of
   bolstering the misleading universality interpretation.
6. **Audit blind spots, partly closed in pass two:** the old direct-conclusion
   patterns missed `*_Stmt` wrappers (including foundation exports) and
   parameterized `DifferentialForm`. The audit now counts parameterized Unit
   types and separately tracks all 96 legacy statement-alias exports in an
   exact per-declaration baseline. It still does not unfold arbitrary Lean
   definitions, detect impossible premises, or inspect transitive kernel axioms.
   A zero direct-pattern count is NOT a semantic non-vacuity certificate.

## Validation status

**Current integrated revision:** the eleventh-pass redesign (`f99c792`, with the
compile fixes `aa2c275`, `52c45fd`, `9b7aa5a`) incorporates main `567afb2` and is
conflict-free. [Merged-revision Lean CI](https://github.com/jakesdev1991/Omega_Theory_Everything/actions/runs/36247075540)
passed the full ToE build and the **80-declaration** kernel audit. The full
[repository CI](https://github.com/jakesdev1991/Omega_Theory_Everything/actions/runs/36247075525)
also passed Python, Rust, EVM, Solana, web, mobile-node, security and documentation
checks. There are **39 tooling tests**, **zero legacy alias exports**, and 13
counted Unit types. Earlier numbered-pass counts below are historical.

### Earlier standalone-branch validation

- **Remote compiler validation passed:** [Lean CI run 36240687825](https://github.com/jakesdev1991/Omega_Theory_Everything/actions/runs/36240687825)
  at commit `8329f951a31b2bb44a5d5ff62938de0032290662`, using the pinned
  Lean/mathlib v4.32.0. `lake build ToE` compiled the full configured target,
  including `ProofRegression.lean`. The subsequent build-before-report kernel
  gate passed for all **76 selected declarations**, allowing only `propext`,
  `Classical.choice`, and `Quot.sound` as foundational axioms.
- Lean/Lake remain absent locally; the successful compiler execution was on a
  GitHub-hosted runner, not this workspace. This supersedes earlier pending-build
  notes. Selected axiom inspection is not a whole-corpus axiom inventory.
- Passed after pass six: 35 Python source-audit/build-wiring/report-gate tests;
  declaration-axiom audit (0); direct misleading-pattern matches (0);
  Unit stubs (0); remaining counted Unit types (13); exact legacy alias
  baseline (96); prohibited-proof-escape grep; Ruff checks/formatting on
  changed Python tooling; `git diff --check`.
  These results do not establish elaboration or semantic non-vacuity.
- Reproduce with `cd lean_proofs && lake build ToE && python3 audit_kernel.py`.
  `ProofRegression.lean` is included in that target and `ToE.lean`.
- Plain `lake build` now has an explicit default target. No dependency versions
  were changed. Most public signatures were retained. Intentional API changes:
  `CBwK.Reserved` now requires `matches_request`; Vol12 state values are pairs;
  Vol49 frame values are unit phases; Vol25 `BHState` requires joint-entropy
  data and explicit bounds, `unitarity_total` states joint purity, and the false
  marginal-sum interpretation (`entropies_opposite`) was removed. Vol30 now
  requires `KeplerSystem` and radius sign hypotheses; Vol38 requires
  `LinearMarket`. Vol26 now bundles finite simple graphs; Vol39 count functions
  take that graph and connection bounds require `NoIsolatedVertices`.
  Vol10 `HiggsField` now aliases ℝ. Vol16/17/21 now require explicit process or
  trajectory arguments; their derivatives are real derivatives. Vol21's Q-region
  time/latency identification was removed. CBwK dimensions now include actual
  allocated funds. Protocol wrappers were updated accordingly.

## Module-by-module inventory and next work

“Substantive” below means content within the stated mathematical model, not
experimental support or a derivation of the physical topic from Omega Theory.
Unchanged limitations are deliberately recorded rather than hidden by renaming.

### Foundations, applications and build

| Source | Findings / next step |
|---|---|
| `OmegaAxioms.lean` | Current `QRegion` is a structure with normalized positive entropy and density fields; the pair quantities (`mutualInformation`, `Φ`, `chainOverlapDensity`, `reverseFlux`, and `d`) are functions of those model fields. `chainOverlapDensity` and `reverseFlux` are not causal-lineage or observer-capacity measures. The module also supplies `StateType := QRegion`, the positive-entropy obstruction (`no_pure_qregion_states`), the `TraceOp`/`ConnesInvariant`/`Observable` models, and their explicitly scoped algebraic results. |
| `CausalInformationalHistory.lean` | Semantic model: `Perspective` separates decode, retain, and communicate maps; `CausalInformationalHistory` separates inherited lineage from signal availability and now requires an explicit semantic route witness for each available signal. Example route tags distinguish inherited-record access from archive access, but do not encode physical paths or dynamics. Independent examples show decoding without retention and retention without communication; the descendant/alien cases remain toy signal models, not quantum-collapse dynamics. Added to the Lake target and imported through `OmegaAxioms`; this branch's declarations still require pinned Lean kernel compilation. |
| `OmegaUnifiedFoundation.lean` | The concrete instance (`concreteOmegaFoundation`) satisfies the tracial KMS equation (`ω_ρ_trace` via `LinearMap.trace_mul_comm`, `concrete_kms_holds`) and discrete relative-entropy monotonicity (`concreteRelativeEntropy_mono`). It also contains the parametric Fisher-information / Kullback–Leibler Hessian model (`fisherMetric`, `klSecondOrder`, `fisherMetric_symm`, `fisherMetric_pos`, `klSecondOrder_first_deriv`, `klSecondOrder_hessian_eq_fisher`). The imported causal-history interface is independent of this tracial model and has no objective-collapse conclusion. |
| `OmegaDimensionalHierarchy.lean` | Import-only compatibility module; no dimensional hierarchy is constructed here. |
| `OmegaProtocol.lean` | Delegation layer. The former `*_axiom`/`axiom_*` names were renamed after their actual content; duplicate and vacuous delegations were retired. Vol27's integrated-information dictionary is explicitly labeled as an IIT toy, and a new capability wrapper states retention-and-communication consciousness without deriving it from IIT. Misleading consciousness↔QRF wrapper names were replaced by the narrower facts they actually prove. Wrapper names do not strengthen imported statements. |
| `InformationPhysics.lean` | Positive environmental constants and model-dependent energy/mass bookkeeping. Added linearity, strict monotonicity, conversion conservation and output feasibility. Non-ideal Erasure now includes explicit nonnegative excess costs, sharp saturation/zero-cost criteria, batch decomposition and exact aggregate/prefix affordability. The ideal mass/scale API is unchanged. Next: connect excess cost and lower-bound assumptions to an actual thermodynamic protocol; no microscopic derivation is claimed. |
| `DynamicPlanckScale.lean` | Positive chosen density profile; added global upper bound, contraction iff positive density, baseline iff nonpositive density, and positive-domain identifiability. Next: boundary continuity and limit at infinity. |
| `DynamicCODScale.lean` | Chosen sqrt profile; added physical-domain injectivity, exact endpoint converses, squared-overlap recovery, evenness and failure of global injectivity. Outside [-1,1], Lean sqrt truncates to zero; no global physical interpretation. Its `Φ` is the existing Q-region pair scalar, not the receiver-specific effective-information or causal-history relation. |
| `RadialMetric.lean` | Added quantitative gap/unique maximizer and exact chain error. Schwarzschild identities remain algebraic identifications, not Einstein-equation derivations. |
| `CBwK_Budget_Pacer.lean` | Added a bounded available/reserved/spent ledger and successful-trace capacity conservation; spent funds cannot decrease and settlement cannot exceed outstanding reserves. Dimension.inv now bounds actual allocation. Legacy headroom-only settle remains arithmetic. Next: identified reservations, ownership, persistence and concurrency refinement. |
| `APPA_Context_Branching.lean` | Added full-parent preservation and executable fail-closed gate. Caller-provided flags and immutable records do not prove OS isolation or semantic sanitization. The gate-lattice facts `low_le_all`/`high_le_high` are *derived* at the public names by case analysis over the two-element label type (the eleventh pass deleted the duplicate nested declarations that the public names merely re-exported, and the docstring no longer presents the facts as disclosures). Next: validator specification and integration refinement. |
| `ToE.lean` | Aggregating imports, not a unification theorem. New modules and regression checks included. |
| `lakefile.lean` | Pinned dependencies unchanged; all local proof modules rooted; added explicit default target and coverage tests. |
| `LogCorrelationMetric.lean` | New positive real-line kernel with separated points, symmetry, triangle and multiplicative lower bound. Independent reference model, not an assertion that real mutual information has these properties. |
| `ProofRegression.lean` | Regression examples cover budget rejection/exhaustion, gate flag combinations, equal Boltzmann weights, fitter selection, nonconstant-scale factorization, compiler limitation, causal inheritance without effective outcome information, and the separate retention/communication failure cases. Pending kernel build. |
| `QRegionCoupling.lean` | Defines the SGB coupling as the square of a selected COD Planck profile and proves algebraic identities/bounds. The curvature scaling, field equation, scalar zero mode, and physical threshold are not formalized. Its `Φ` is the existing Q-region scalar, not observer-relative causal history or effective information. |
| `SGBZeroMode.lean` | Proves an algebraic curvature-expression rewrite, source-profile positivity/monotonicity, its value at `x=1`, and the sign of a stipulated effective-mass expression. It does not formalize an ODE solution, horizon derivative condition, decay boundary condition, zero-mode existence, or scalarization threshold; the misleading `horizon_regularity` name was narrowed to `odeSource_at_horizon`. |
| `EMHodgeStar.lean` | Concrete Hodge star on constant-coefficient 2-forms over Euclidean `ℝ⁴` (EM derivation scaffold T1): the coefficient space `Fin 6 → ℝ` in the ordered orthonormal basis `e⁰¹, e⁰², e⁰³, e¹², e¹³, e²³`, the star as a genuine `LinearMap` with the Euclidean `(+, +, +, +)` sign table, proved involution `⋆⋆ = +id`, basis actions, inner-product preservation, the wedge-pairing identity, and pairing nondegeneracy. Scoped exactly as stated: constant-coefficient forms identified through the basis, not yet a pointwise operator on all of `Vol02.Form 2`; the inhomogeneous Maxwell law itself remains carried data in Vol02, not derived here. |
| `EMMaxwellBridge.lean` | Codifferential bridge for the sourced Maxwell law (EM derivation scaffold T2), **conditional** throughout: a `SmoothStarExtension` structure packages as named fields what a pointwise smooth Hodge star extending T1 would have to provide (linear stars in degrees 1–4, restriction to T1's `hodgeStar` on constant coefficients, cross-degree inverse identities, smoothness preservation); relative to such an extension, `δ = ⋆ d ⋆` (Euclidean sign `+1`) is defined and its linearity, `δ² = 0`, and the equivalence `d(⋆F) = ⋆J ↔ δF = J` are proved, including the statement that a `SourcedField` whose carried duals are the extension's stars satisfies its carried law iff `δF = J`. No extension value is constructed and the law itself remains carried data in Vol02, not derived here. |
| `EMConformalStar.lean` | Conformal invariance of the Hodge star on 2-forms (EM derivation scaffold T3a, item (b) of T3), **derived** at T1's coefficient scope: for a constant `c`, `coeffInnerScaled c f g = c⁴ * coeffInner f g` and `wedgeTopCoeffScaled` record the `c⁴` pairing/volume scaling under `g ↦ c²g` as rescaled bookkeeping definitions (not a theorem about a separately constructed metric), and `hodgeStarScaled c` is defined by the explicit rescaled-basis formula `c² * (starSign i * ((c²)⁻¹ * f i.rev))`. Proved for `0 < c`: the coefficientwise cancellation `hodgeStarScaled_apply_eq` (`c² · (c²)⁻¹ = 1` via `mul_inv_cancel₀`), the main theorem `hodgeStarScaled_eq_hodgeStar` (`⋆_{c²g} = ⋆_g` as `LinearMap`s on `TwoFormCoeff`), involutivity of the rescaled star, the rescaled pairing identity `wedgeTopCoeffScaled_eq_coeffInnerScaled`, and the volume scaling `wedgeTopCoeffScaled_eq_scaling` (top pairing scales by exactly `c⁴`, the star itself unchanged). Route is the explicit-formula route, not the from-characterization definition. Scoped exactly as stated: constant-coefficient 2-forms via T1's basis; no `PhiEMDictionary` is defined in this file (T3 items (a) and (c) land separately in `EMPhiBridge.lean`) — and the Maxwell law itself remains carried data in Vol02, not derived here. |
| `EMPhiBridge.lean` | The Φ–EM dictionary and its conditional vacuum-Maxwell consequence (EM derivation scaffold T3b, items (a) and (c) of T3): `PhiEMDictionary` is the **carried** postulate layer — its fields state as data that at a point the physical metric is the constant conformal rescaling of the flat metric by `factor`, identified by the field `factor_eq_lP` with `ℓ_P(Φ) = ℓ_P0 · √(1 − Φ²)` (`DynamicCODScale.dynamicPlanckCOD`, the profile adopted in `DynamicCODScale.lean`, cited as source formula, not derived here), with the range field `phi_sq_lt_one`; here `Φ` is the existing Q-region pair scalar, not the causal-history/effective-information relation for a receiver. No dictionary value and no metric object is constructed. From the dictionary's fields, `factor_pos` and `factor_eq_formula` are derived, and the physical star `physicalStar d := hodgeStarScaled d.factor` is proved equal to the flat `hodgeStar` via T3a's derived invariance. **Conditional** on an explicit dictionary hypothesis, the coefficient-level vacuum Maxwell predicate `CoeffVacuumMaxwell closed S F := closed F ∧ closed (S F)` (closedness test supplied as an explicit parameter; no coefficient-level exterior derivative is constructed) stated with the physical star coincides with the flat statement (`vacuum_maxwell_scaled_iff_flat`, `vacuum_maxwell_physical_iff_flat`, `dual_closed_physical_iff_flat`). Scoped exactly as stated: T1's constant-coefficient scope and statement-form coincidence only; no particular `F` is asserted to satisfy either system, the smooth vacuum system still awaits the pointwise star lift, and the sourced Maxwell law remains carried data in Vol02, not derived here. |

### Volumes

| Source | Findings / next step |
|---|---|
| `Vol01_ClassicalMechanics.lean` | Substantive symplectic/derivative/energy/action algebra. The thirteenth pass upgraded `RepresentationTheoryModularGroup` to the squared norm `‖ρ‖²` (`modular_spectrum_nonneg`, `modular_spectrum_pos_of_ne_zero`) and replaced the `Unit` commutator/Poisson helpers with the symplectic bilinear form on `Observable` (`poisson_bracket`, `weylCommutator`, `scaleObservable`), proving the exact Weyl correspondence `weyl_commutator_quotient_eq_poisson` for all `ℏ ≠ 0`. |
| `Vol02_Electromagnetism.lean` | The zero-form model is retired (eleventh pass): `ExteriorDerivative _ := 0`, `HodgeStar _ := 0`, `J := 0` and the two constructed witnesses `ExteriorDerivative_linear`/`ExteriorDerivative_sq_zero` are gone. Forms are Mathlib `ContinuousAlternatingMap`s on `EuclideanSpace ℝ (Fin 4)`, `d` is Mathlib's `extDeriv`, and `d² = 0` is `extDeriv_extDeriv` (symmetry of second derivatives) under a genuine `ContDiff ℝ ∞` hypothesis, with `d_add`, `d_smul` and `contDiff_d` derived from the `fderiv` API. Gauge invariance `d (A + dχ) = d A` and additive composition of gauge transformations are derived from `d² = 0`; the inhomogeneous law `d⋆F = ⋆J` is carried explicitly as model-law data (`SourcedField.law_dual_maxwell`, no Hodge star in Mathlib). Next: a Hodge-star development, if Mathlib ever provides exterior-calculus duals. |
| `Vol03_Thermodynamics.lean` | Retained macroscopic `ThermoState`/`HeatEngine` Carnot content, `ThermoProcess` Clausius inequality, and the 1D tracial KMS baseline. The thirteenth pass added the non-tracial two-level ($2\times 2$) matrix algebra (`Obs2`), proving matrix non-commutativity (`Obs2.mul_noncommutative`), non-traciality of the Gibbs state (`gibbsState_not_tracial` for $\beta \neq 0, \Delta E \neq 0$), group law of the modular scaling factor (`modularScale_add`), the exact two-level KMS identity (`twoLevel_kms_holds`), unique determination of inverse temperature (`twoLevel_kms_iff_eq : IsTwoLevelKMS ΔE β γ ↔ γ = β` for $\Delta E > 0$), and the KMS-derived Zeroth Law (`twoLevel_kms_zeroth_law`). |
| `Vol04_QuantumMechanics.lean` | Projection/Born and Cauchy–Schwarz arguments are mathematical; the concrete StateSpace is only complex one-space. The Robertson uncertainty relation is now PROVEN in a general complex inner product space (`Robertson` section): Var(A)·Var(B) ≥ (|⟨ψ,[A,B]ψ⟩|/2)² via the self-adjoint transfer `inner_dev_eq` and the commutator link `comm_link` — the formerly missing steps (b)/(c). Genuine Schrödinger dynamics restored in the one-dimensional model: `schrodingerTrajectory` with a real `HasDerivAt` derivative solves iℏ·dψ/dt = H_{ℏω} ψ for the self-adjoint `hamiltonian`. Next: general-H dynamics (which self-adjoint H generate which unitary groups) is not derived; the legacy `time_derivative` remains zero and unused. |
| `Vol05_GeneralRelativity.lean` | Retained minimal zero-curvature tensor model; added `SphericallySymmetricSpacetime` with positive mass $M > 0$, horizon radius $r_s = 2GM$, strictly positive exterior lapse $f(r) > 0$, and non-vanishing Kretschmann scalar invariant $K = 48 G^2 M^2 / r^6 > 0$, benchmarking the unit Schwarzschild black hole. The thirteenth pass upgraded `Geometry.spacetime` from `Unit` to `ℝ` and added derivative-based covariant divergence (`realCovariantDivergence`, `realCovariantDivergence_smul`, `realCovariantDivergence_nonzero_witness`, `real_conservation_of_energy_momentum`). |
| `Vol06_QuantumFieldTheory.lean` | Upgraded `SpacetimeRegion` to 1D intervals $[x_{\min}, x_{\max}]$ with genuine spatial inclusion and disjoint spacelike separation; proved non-vacuous microcausality on realized intervals $[0, 1]$ and $[2, 3]$. Upgraded gauge groups `SU3`, `SU2`, `U1` from Unit to phase parameterizations. |
| `Vol07_Cosmology.lean` | Retained static minimal model; introduced `FLRWUniverse` with positive scale factor, expansion rate $H > 0$, and density $\rho > 0$. Proved strict positivity of critical density $\rho_c = 3H^2/(8\pi G)$, exact First Friedmann equivalence $H^2 = (8\pi G/3)\rho \iff \rho = \rho_c$, and positive cosmological redshift under expanding scale factors. |
| `Vol08_BlackHoleThermodynamics.lean` | Replaced Unit geometry with `BHGeometry` parameterized by positive mass, surface gravity, horizon area, angular velocity, and electric potential. Proved strict positivity of Hawking temperature and Bekenstein-Hawking entropy, exact first law equivalence, and benchmarked `standardSchwarzschild` ($T_H = 1/(8\pi), S_{BH} = 4\pi$). The eleventh pass moved the KMS/entropy layer onto the Vol03 modular model: `kms_exterior_vacuum` proves the exterior region KMS at `β = 2π/κ` through the model's trace equation (not a constantly-true predicate), `kms_beta_hawking` proves `(2π/κ)·T_H = 1` so the certified inverse temperature is pinned to the surface gravity, and the former constant-zero `BHEntropy`/horizon-area pair on `StateSpace` is retired (retirement comment in the file). |
| `Vol09_HolographicPrinciple.lean` | Ryu-Takayanagi minimal surface homologous to black hole horizons with the (definitional) holographic equality $S_{CFT} = S_{BH}$ across Vol08 and Vol09. The poisoned `EPR_Entanglement := False` well (audit H2) was replaced by a two-qubit separability model in which the ER=EPR dictionary is now an EXACT EQUIVALENCE: `IsProduct ↔ det = 0` (rank-one factorization `product_of_correlation_det_zero` gives the converse), `Entangled ↔ det ≠ 0`, and `er_epr_iff` — with the Bell-state witness on both sides. No spacetime geometry is derived; both sides are model predicates. |
| `Vol10_StandardModel.lean` | Generation count and singleton gauge carriers remain legacy parameters. The field carrier is now real, and all signed quartic minimizers are classified as ±v. Nonnegative amplitude gives uniqueness at +v. Next: a genuine complex doublet and gauge action; no full Standard Model is derived. |
| `Vol11_CondensedMatter.lean` | Added square completion, sharp lower-bound equality, attainable branches and full minimizer characterization for positive quartic/nonpositive quadratic coefficients. Upgraded `BrillouinZone` to coordinates on $\mathbb{R}^2$ and added `ChernBand` with integer topological index $C \in \mathbb{Z}$, proving Hall conductance quantization $\sigma_{xy} = C (e^2/h)$ and benchmarked the $C = 1$ Haldane band. |
| `Vol12_QuantumInformation.lean` | Replaced Unit by two complex amplitudes and the Hermitian overlap. A normalized (3/5,4/5) witness obstructs universal overlap copying. Upgraded `QubitSystem` from `Unit` to a parameterized structure with qubit count, non-negative entanglement, and capacity $n \ln 2$; proved capacity bound and benchmarked the 2-qubit Bell pair. |
| `Vol13_QuantumGravity.lean` | Upgraded `SpinNetwork` to a finite node/edge configuration with LQG minimal area gap $A_{\text{min}} > 0$; upgraded `Graviton` to spin-2 states with helicities $\pm 2$ and distinct chirality witness. The eleventh pass retired the zero-Hamiltonian model (`H_matter := 0`, `H_gravity := 0`, `H_total`, and `wheeler_dewitt : H_total Ψ = 0` closed by `simp`): `wheeler_dewitt_balance` is now additive-group algebra over *arbitrary* operators under the genuine constraint hypothesis `(H_m + H_g) Ψ = 0`, and `MiniSuperspace` carries non-constant matter/gravity terms whose constraint is satisfiable (`constraint_satisfiable`) but not automatic (`constraint_not_automatic`). Next: derive the constraint from a gravitational action; the toy minisuperspace is not that derivation. |
| `Vol14_DarkSector.lean` | Retained (0,0,1) constants for legacy compatibility; added parameterized `CosmicDensityBudget` on the 2-simplex with explicit non-negativity, matter-dark energy complement, strict upper bounds, and concrete benchmark `standardLCDM` (0.05, 0.26, 0.69). |
| `Vol15_EarlyUniverse.lean` | The legacy `inflation_acceleration` (hypothesis $\rho + 3p < 0$ unsatisfiable over the zero Vol07 model) was retired. `CosmologicalFluid` carries the genuine content: equation of state $w = p/\rho$, $\rho + 3p < 0$ whenever $w < -1/3$, strictly positive Friedmann acceleration under $G > 0$, and the de Sitter vacuum benchmark $w = -1, \rho + 3p = -2$. |
| `Vol16_NonEquilibriumThermodynamics.lean` | Replaced zero functions with EntropyProcess and a HasDerivAt balance hypothesis. Isolation implies monotonicity, positive production implies strict growth, and initial nonnegativity propagates forward. An entropy-exporting witness defeats monotonicity without controlled flux. Next: derive balance/production assumptions from a thermodynamic system. |
| `Vol17_FluidDynamics.lean` | Replaced zero quantities with a positive FluidTrajectory satisfying material continuity at the derivative level. Incompressibility implies constant density across times; pointwise zero rate iff zero divergence uses strict positivity. Exponential decay at unit divergence witnesses nonconstant behavior. Next: actual spatial velocity fields/PDEs and vacuum handling. |
| `Vol18_StatisticalMechanics.lean` | Two-state Boltzmann model is nontrivial. Added derived partition positivity, unconditional normalization and strict probability bounds; next: arbitrary finite ensembles. |
| `Vol19_ComplexSystems.lean` | The legacy zero-entropy cluster (`SystemState`, `ComplexityEntropy := 0`, `emergent_information_gain`, a P→P tautology) was retired. `ComplexState` carries the content: microscopic degrees of freedom and order parameter, macroscopic entropy functional, provable information gain under entropy increase, concrete emergence witness with $\Delta S = 2$, and positive emergent mutual information from subadditivity. |
| `Vol20_ChaosTheory.lean` | Retained static Lyapunov condition; introduced `ExpandingMap` discrete dynamical systems with expansion factor $\sigma > 1$, proving step-wise strict separation growth and concrete 3-step divergence on the doubling map ($\sigma = 2$). |
| `Vol21_ArrowOfTime.lean` | Now reuses Vol16 entropy histories and actual derivatives; ordering requires rate/isolation hypotheses. Initial entropy nonnegativity is explicit. Removed the spurious time/latency identification. Next: a specified cosmological system; this remains a conditional entropy arrow, not a derivation of time orientation. |
| `Vol22_EREqualsEPR.lean` | The legacy `Φ = 1` theorems (unsatisfiable in the zero model) were retired and replaced by network versions: `perfect_overlap_same_entity` and `persistent_perfect_overlap_same_entity` under an explicit strict-separation law, plus the retained `NetworkER_EPR` capacity-overlap bridge ($I = I_{\max}$ ⇒ vanishing throat) with the `BinaryRegion.binaryNetwork` realization. |
| `Vol23_MeasurementProblem.lean` | Retained minimal density alias; introduced `QubitState` parameterizing 2-level density matrices with positive populations $p_0, p_1 \ge 0$, normalization $p_0 + p_1 = 1$, and positive semidefiniteness $c^2 \le p_0 p_1$. Proved state purity bound $\text{Tr}(\rho^2) \le 1$, trace preservation under dephasing channels, monotonic coherence decay $|c'| \le |c|$, complete basis projection at $\lambda = 0$, and benchmarked the pure plus state decohering to a mixed state of purity $1/2$. The placeholder density layer (`Trace := 1`, `OffDiagonal := 0`, `Decohere ρ := ρ`) names its definitional consequences `bridge_*`; the misleading `decoherence_as_phi_decay` is retired. The new observer-history re-exports are independent semantic toy examples, not consequences of qubit dephasing and not objective-collapse results. |
| `Vol24_NonLocality.lean` | Retained scalar Tsirelson comparison; introduced `CHSHSystem` with bounded correlation expectation values, proved the local realism bound $|S| \le 2$ via algebraic factorization, and formulated the entangled singlet state `singletBellSystem` attaining the Tsirelson bound $2\sqrt{2}$ and violating the classical limit. |
| `Vol25_BlackHoleInformation.lean` | Corrected the marginal-sum model: joint entropy is separate; nonnegativity, Araki–Lieb difference bound and joint purity are explicit hypotheses. Derived equal marginals and endpoint iff; added positive-marginal witness. Next: derive the assumed inequality from density matrices and construct dynamics. |
| `Vol26_NetworkTheory.lean` | Replaced the definitional identity with a finite SimpleGraph bundle, independent neighbor/edge counts, degree-sum theorem, odd-degree parity and a degree-floor bound. Empty graphs and a one-edge/two-vertex graph are witnessed. Next: path/connectivity and weighted information-bearing edges. |
| `Vol27_Consciousness.lean` | The vacuous `asymmetryTensor ≠ 0` theorems were retired. `IntegratedSystem` (subadditive bipartite entropy partitions) carries the content: $\Phi \ge 0$, strict positivity under genuine integration, the `corticalComplex` witness ($\Phi = 0.8$), and an explicitly labeled `IITToyExperience` predicate with `iit_toy_experience_of_strict_integration`. The file also re-exports the new retention-and-communication capacity model, including the descendant's inherited-history counterexample; it does not identify integrated information with Omega consciousness. Separate decode/retention/communication failure cases live in `CausalInformationalHistory.lean`. The definitional-unfolding theorems `consciousness_qrf`, `consciousness_from_omega` and `freeze_implies_low_integration` are retired (tenth pass); `substrateindependence` is now the `bridge_integratedInformation_eq_impedance` naming-coherence witness. |
| `Vol28_EvolutionaryAlgorithms.lean` | Real OneMax list model. Added exact maximum fitness and domination of both parents; next: population-level elitist invariants. |
| `Vol29_EcosystemDynamics.lean` | Lotka–Volterra equilibrium is substantive algebra under nonzero parameters. Added full classification: with all rates nonzero every equilibrium is extinction or coexistence; coexistence is positive under positive rates. Next: stability analysis. |
| `Vol30_PlanetarySystems.lean` | Replaced the zero-denominator model with positive-parameter KeplerSystem and a chosen sqrt period formula. Added period positivity, endpoint iff, strictly increasing periods and a positive-radius ratio law. Next: derive this relation from actual two-body dynamics; no ODE derivation is claimed. |
| `Vol31_GameTheory.lean` | Concrete prisoner’s-dilemma table now has a full pure-Nash predicate, unique equilibrium classification, strict dominance and a separate Pareto-superiority result. Next: explicitly modeled repeated-game dynamics, not evolution-of-cooperation claims from a static table. |
| `Vol32_Cybernetics.lean` | Added a scalar feedback trajectory, step equation and actual convergence for 0 ≤ gain < 1. Nonzero initial states at gain one provably do not decay. Next: disturbed or time-varying gains and multidimensional stability. |
| `Vol33_AGI.lean` | Retained pointwise demand-domination profile model and `BoundedAgent` (budget $\sum c_i \le B$, efficiencies $\eta_i > 0$, utilities nonnegative, idle ⇒ zero performance, `dualTaskAgent` witness with utility 25). The vacuous `agi_integration_pos` bridge (hypothesis unrealizable in the zero model) was retired. |
| `Vol34_QuantumComputing.lean` | Upgraded from a two-symbol gate algebra to a faithful $2\times 2$ real unitary matrix representation (`GateMatrix`, `matMul`, `matTranspose`, `matId`, `matX`, `matZ`, `matH` with entries $\pm 1/\sqrt{2}$). Proved `matH_self_adjoint`, `matH_involution`, `matH_unitary`, `matX_unitary`, `matZ_unitary`, Hadamard basis conjugation (`hadamard_conjugates_X_to_Z : H X H = Z`), Pauli non-commutativity (`pauli_XZ_noncommutative`), representation functoriality (`interpGate_adjoint`, `interpGate_compose`) and faithfulness (`interpGate_injective`), and Euclidean norm preservation on 2-component qubit vectors (`matH_preserves_norm`). |
| `Vol35_TheoryOfComputation.lean` | Cantor diagonal is genuine. Added explicit toy computability semantics (`Machine` over ℕ configs): halting propagation, bounded-halt decidability, halting/immediate-loop witnesses, and a halting diagonal theorem. Not a Turing-machine equivalence. Next: complexity bounds. |
| `Vol36_ToposTheory.lean` | Excluded middle is plain decidable/classical logic. Removed the redundant `topos_from_omega` alias because its name overstated that fact as a topos derivation. The categorical content is a concrete skeletal FinSet category (objects ℕ, maps `Fin m → Fin n`): category laws, terminal object, binary products, equalizers, exponentials, characteristic maps for decidable subsets, and pullback-based subobject classification (`inImage`, `IsSubobjectPullback`, `isSubobjectPullback_iff_mem`, `skel_subobject_classifier`, `skel_subobject_pullback_universal`). |
| `Vol37_Morphogenesis.lean` | Legacy diffusion comparison retained for compatibility. Added `ReactionSystem` (2-species Jacobian + positive diffusivities): diffusion-driven instability criterion via the minimizing wavenumber, exact inhibitor-faster ratio threshold, and a verified activator-inhibitor witness (stable without diffusion, `dispersion = -9/40` at `k2 = 7/20`). Linear-stability algebra, not a PDE derivation. |
| `Vol38_Economics.lean` | Replaced zero curves with a LinearMarket with positive slopes/intercept. Derived unique positive equilibrium, positive quantity, choke-price bound and excess-demand sign. Next: nonlinear or clipped curves; total real extensions are not interpreted physically. |
| `Vol39_SocietalNetworks.lean` | Replaced constants by Vol26 graph counts. No-isolated-vertices explicitly implies n ≤ 2E and the rounded edge bound; the singleton edgeless graph refutes an unconditional version. Next: distinguish reachability/connectivity from the weaker degree assumption. |
| `Vol40_FermiParadox.lean` | Added real-valued filter probability chains on $[0,1]$ (`ValidFilterProbs`, `survivalProb`), proving non-negativity (`survivalProb_nonneg`), normalization bound (`survivalProb_le_one`), multiplicative concatenation (`survivalProb_append`), and monotonicity under additional filters (`survivalProb_append_le_left`). |
| `Vol41_PostBiologicalEvolution.lean` | Finite three-substrate cost model with multi-step transition paths (`pathCost`), path concatenation (`pathCost_append`), and inductive optimality of direct/hybrid paths (`pathCost_ge_direct`, `hybrid_path_optimal`). |
| `Vol42_StellarEngineering.lean` | Added explicit $[0,1]$ capture-fraction bounds (`capturedPower_bounds`) and exact resource conservation (`captured_plus_transmitted_eq_total`), plus the closed-form geometric series identity for nested Dyson shells (`shellArea_closed_form`, `luminosity_conservation`). |
| `Vol43_GalacticEcosystems.lean` | Added `BoundedGalacticNetwork` with vertices indexed by `Fin stars`, finite multi-hop walks (`isHopWalk`), path concatenation (`isHopWalk_append`), and 2-hop symmetry (`two_hop_walk_symm`). |
| `Vol44_UniversalExpansion.lean` | The fixed-Λ legacy cluster (`Lambda_positive := 1` and its derived constants) was retired, leaving `DeSitterSpace` (variable positive Λ and G) as the module's single Λ-notion: positive horizon radius/area/entropy, exact scaling law `S = 3π/(GΛ)`, antitonicity in Λ at fixed G, unit benchmark `S = 3π`. Still static horizon thermodynamics, not cosmic dynamics. |
| `Vol45_MultiverseTheory.lean` | Binary syntax tree with exact power-of-two weight theorem (`weight_eq_two_pow_depth`) and normalized dyadic branch measure (`branchMeasure := (1/2)^depth`), proving strict positivity, unit normalization bound, and additive measure splitting across child branches (`branchMeasure_split`). |
| `Vol46_SimulationHypothesis.lean` | Unary layer syntax with injectivity of depth (`level_injective`), antisymmetry of simulation depth (`simulates_antisymm`), and exponential host-computational-overhead scaling (`hostOps`, `hostOps_strict_growth`). |
| `Vol47_TranscendentArchitectures.lean` | Added continuous Kardashev power scaling $P(K) = P_0 e^{\alpha K}$ (`kardashevPower`), proving strict positivity, strict monotonicity in $K$ (`kardashevPower_strictMono`), and exact feasibility equivalence (`kardashevFeasible_iff`). |
| `Vol48_ExtraDimensions.lean` | The fixed-constant legacy cluster (`G_higherdim := 1`, `CompactVolume := 1`, `G_effective`) was retired, leaving `Compactification` (variable positive bulk coupling and volume) as the single coupling-notion: `Geff = G/V` positivity, inverse law, antitonicity in volume, large-volume weak-coupling limit, unit benchmark. Dimensional-reduction algebra, not a compactification derivation. |
| `Vol49_QuantumReferenceFrames.lean` | Replaced Unit by norm-one complex phases. Ratio transformations compose, have inverse round trips and preserve norms; ±1 phases give a nonidentity witness. Next: multidimensional unitary frames and observer semantics. |
| `Vol50_UltimateEnsemble.lean` | Added parameterized `IndexedEnsemble α` with subset encodings (`encodesSubset`) and proved directly on the ensemble bundle that no enumeration `ℕ → Set α` can surjectively index all subsets (`no_surjective_subset_indexing`). |
| `Vol51_ClosedTimelikeCurves.lean` | Added arbitrary finite-state relaxation dynamics over `ℕ` (`relaxStep`, `relaxIter`), proving zero is the unique fixed point (`relaxStep_fixed_iff`), strict descent (`relaxStep_lt`), exact $k$-step subtraction (`relaxIter_eq_sub`), and global convergence in at most $n$ steps (`relaxIter_converges`). |
| `Vol52_OmegaPointTheory.lean` | Added conformal finite-horizon time compression $t(n) = T_{\max}(1 - 1/(n+1))$ (`omegaTimeMap`), proving strict boundedness below the finite horizon (`omegaTimeMap_lt_horizon`) together with strict step-by-step progression (`omegaTimeMap_strict_step`) as discrete complexity grows unboundedly. |
| `Vol53_UniversalCompiler.lean` | Upgraded from the input-ignoring `Prog` negative baseline to an input-reading arithmetic expression language (`Expr`: `.var`, `.const`, `.add`, `.mul`) with compositional substitution (`subst`, `evalExpr_subst`, `subst_assoc`) and a verified McCarthy–Painter stack-machine compiler (`Instr`, `execInstr`, `execCode`, `execCode_append`, `compile`, `compile_correct_stack`, `compile_correct`). |
| `Vol54_TheoryOfNothing.lean` | The legacy proposition is now `absolute_nothingness_of_zero_model` (renamed from `theory_of_nothing_axiom`): the zero model satisfies `AbsoluteNothingness` because every region is at zero self-distance — a structural fact, not a metaphysical conclusion. The universal property of the empty type is retained: no points, vacuous truth, unique maps out of `Empty`. |

## Second-pass changes and compatibility notes

The second pass deliberately repairs a false physical interpretation rather than
preserving its theorem name: purity is zero **joint** entropy and can coexist
with positive marginal entropies. The replacement Vol25 model assumes the
Araki–Lieb bound explicitly and proves its pure-state consequences. Existing
protocol endpoint callers keep the same theorem signature, but external code
constructing `BHState` must provide the new fields. The old
`entropies_opposite` statement is not available because it is wrong for the
replacement model.

Two singleton carriers were removed (Vol12 and Vol49). The more complete Unit
scanner finds one previously missed parameterized type, so the reported CI
threshold falls from 15 to 14; under the corrected counting rule the original
corpus had 16. This is a real reduction of two, not an audit exemption.

`lean_source.py` masks nested comments and strings while preserving line numbers;
`test_source_audits.py` exercises comment nesting, escaped quotes, attributes,
Unicode, nested modules, parameterized Unit types, long theorem declarations,
and alias-baseline replacement attacks. `legacy_statement_aliases.json` is an
explicit inventory of outstanding scope debt, not an approval of the historical
physical names. New aliases fail the gate; retired entries must be removed.

The direct Lean release download was retried in pass two and again failed at the
GitHub asset host with SSL errors. All added and modified Lean declarations
remain **pending kernel validation**, including the first pass's proof scripts.

## Third-pass changes and trust-boundary gate

The zero-valued Vol30 and Vol38 models have been replaced rather than retained
as vacuous compatibility examples. Their signatures intentionally change to
expose `KeplerSystem` and `LinearMarket`. The Kepler ratio theorem requires
**strictly** positive radii: a regression shows that including zero radius
would equate zero with a positive value because Lean totalizes division by zero.
The market witness has intercept 12, supply slope 2 and demand slope 1; its
price is 4 and its traded quantity is 8. Prices 3 and 5 have excess demands
3 and -3, respectively, so clearing is not a universal zero-function identity.

The game-theory additions quantify over every unilateral deviation and
classify all pure equilibria. The feedback additions use the actual topological
limit, with regression cases at gains 0, 1/2, and 1. These conclusions remain
within their chosen static-game/scalar-dynamics models.

`audit_kernel.py` adds a fail-closed transitive-axiom gate for 39 selected key
declarations, including earlier strengthened results. It first builds `ToE`,
then uses Lean's `#print axioms` output. Only the standard foundations
`propext`, `Classical.choice`, and `Quot.sound` are accepted. A proof-hole axiom,
custom postulate, malformed/incomplete report, duplicate report, failed command,
or absent toolchain cannot be reported as success. This is **not whole-corpus
coverage** and does not replace the semantic review of assumptions. CI invokes
it after building, and the scratch file is isolated under ignored `.lake/`.

The 26 Python tests include 10 fixtures for the gate/parser/failure paths.
The actual gate was invoked locally and returned exit code 2 with
“Lake is unavailable; no kernel audit was performed.” The installation retry
again failed at the official raw-content host. Consequently, the three passes'
Lean scripts and the gate's end-to-end integration remain pending a real pinned
Lean build; passing Python fixtures is not compiler certification.

## Fourth-pass changes: incidence is not a definition of edge count

Vol26 now counts adjacency neighbors and unordered edges independently. The
handshaking theorem invokes Mathlib's finite graph result, and parity of the
number of odd-degree vertices is a separate consequence. Vertices use `Fin n`,
so they are distinct and in bounds. The two-vertex complete graph witnesses
degree sum 2 and edge count 1; empty graphs exist for any vertex count.

Vol39 shares that graph model. The no-isolated-vertices assumption is exposed
rather than hidden behind an informal connectivity claim. It gives a rounded
edge lower bound, but says nothing about reachability or connectedness. A
singleton with no edge is an explicit counterexample to dropping the assumption.

The potential results now distinguish a zero-energy witness from a complete
minimizer classification. The signed scalar Higgs potential has ±v minima;
+v uniqueness needs the nonnegative domain. Landau square completion requires
b>0, and its bound is attainable when a(T−Tc)≤0. At b=0 and T=Tc every real m
has zero energy. These are polynomial results, not microscopic physical proofs.
Replacing the Higgs amplitude carrier lowers the Unit-type ceiling to 13.

The selected kernel-axiom inventory grew from 39 to 51 declarations, including
the graph and potential results. Five additional mocked control-flow tests
exercise build-before-inspection, no inspection after failed builds, timeouts,
invalid targets, and scratch-file cleanup on both accepted and rejected reports.
Declaration-name validation also rejects malformed dotted names.

Validation remains split: 31 Python tests and the lexical/style checks pass;
`audit_kernel.py` was invoked and again returned exit code 2 because Lake is
absent. The mocked runner tests deliberately do not invoke Lean. All four passes'
new or changed Lean proof scripts still require the pinned kernel build.

## Fifth-pass changes: derivatives and accounting transitions

Vol16, Vol17 and Vol21 no longer encode evolution by returning zero from a
function named derivative. Their `HasDerivAt` fields are explicit model laws,
and Mathlib calculus supplies the derivative-to-monotonicity and zero-derivative-
to-constancy implications. The new trajectory arguments are intentional API
changes, and the protocol wrappers were updated. Concrete histories include
constant entropy, exp(t) with positive production, exp(-t) with negative entropy
flux, constant positive fluid density and exp(-t) density at unit divergence.
Nonnegative production alone is insufficient for entropy monotonicity, and
positive density is essential for recovering divergence from a zero density rate.
There is still no microscopic entropy derivation or spatial fluid-field model.

The bounded ledger preserves `available + reserved + spent = capacity` under
checked reserve/settle operations. Both charge and release must jointly fit the
outstanding reserve; a trace cannot release spent funds or change its original
capacity. Regression traces cover successful partial/full settlement, aggregate
over-settlement, double reservation, repeated full refunds, spent-fund recovery
attempts and zero-capacity no-ops. Dimension invariants now compare actual
allocation with budget, and `dimensionOfLedger` constructs that view safely.

This does not secure a runtime pacer against caller-authentication failures,
reservation mix-ups, forked snapshots, rollback or concurrent writes. Those
require identified reservations and an implementation refinement. The existing
headroom-only `settle` is retained for compatibility and explicitly documented
as unsafe for refund-bounded accounting; the new ledger is a separate interface.

The source tooling now checks local import cycles and unresolved local imports,
with fixtures for self/cross cycles, shared dependencies, comment masking and
nested modules. There are 35 Python/tooling tests and 67 selected kernel-audit
declarations. The live kernel gate was invoked again and returned exit code 2
because Lake is unavailable. All five passes' Lean changes and the executable
Lean regression examples therefore remain pending the pinned compiler build.

## Sixth-pass changes: non-ideal erasure is not universal saturation

Added `InformationPhysics.Erasure` with nonnegative real information quantity
and excess energy. Its cost is the chosen ideal Landauer formula plus excess:
the lower-bound assumption is explicit in the model, not presented as a derived
physical law. Sharp single-process results characterize saturation, strict
excess, and zero cost. `lossyBit` is a concrete positive-excess witness against
universal equality. Zero information with positive overhead is also realizable.

For finite batches at one fixed environment, ideal energy and excess both add.
A batch meets the ideal bound iff every member has zero excess; no positive
excess can cancel another member's overhead. Remaining mass subtracts **all**
erasure energy divided by c², with conservation counting spent energy as well.
Nonnegative remaining mass is equivalent to aggregate affordability. Sequential
payment matches concatenated payment, and every prefix of an affordable batch
is affordable. These are accounting identities and inequalities, not a physical
conversion mechanism or a microscopic derivation of thermodynamic inequalities.

The existing ideal information-mass/density/scale coupling is deliberately
unchanged. Twelve new Lean regression examples cover zero/positive overhead,
ideal and mixed batches, empty input, exact exhaustion and two jobs that each
fit separately but exceed the budget together. They remain unexecuted locally.
The 35 Python/tooling tests and lexical/style checks pass; the kernel inventory
has 76 selected declarations. The actual kernel gate still exits 2 (Lake absent),
so all six passes remain pending compiler elaboration and kernel inspection.

## Compiler-validation pass: actual diagnostics and repairs

Opened draft PR #45 and enabled the existing Lean CI workflow on this exact
session branch. The PR conflicts with newer main changes, so validation ran on
branch pushes, not a synthetic merged revision. Nothing was merged into main.

The first compiler run found errors in six modules. Repairs preserved the
mathematical claims and did not add proof escapes:

- Vol12: normalize conjugation of complex numerals explicitly with `map_ofNat`.
- Vol11: normalize negated quotients before linear arithmetic on Landau bounds.
- CBwK: prove the headroom subtraction/addition identity explicitly; remove dead
  branches already closed by `split_ifs`.
- Vol32: expose the sequence lambda before comparing limit statements.
- Vol49: use the supplied scalar action and norm law on the wrapped StateSpace;
  give the nontrivial witness an explicit `unitState` instead of requiring a
  missing numeral instance on that wrapper.
- Vol26: keep bundled graph instances consistent, type finite vertex witnesses
  explicitly, and prove the finite-cardinality equality by a calculation chain.

The successful run also elaborated downstream protocol exports and all Lean
regression examples. The workflow's error annotations now filter long runner
command lines so real diagnostics are not truncated by those lines.

**Historical integration work (completed below):** reconcile this draft branch with newer main
changes, then rerun the full build and selected axiom gate on the reconciled
revision. Existing nonfatal linter warnings, 13 counted Unit types and 96 legacy
statement aliases remain; a passing build does not eliminate those limitations.

## Integration with main (567afb2)

Reconciled the seven conflicting files while preserving main's RadialDilation
module and P0 remediation. `RadialDilation.lean` proves conditional scalar radial
profile identities, the LP-only negative mass obstruction and reconciliation of
isotropic/areal formulas; these are not a derivation of gravity from Omega.
It is included in both the Lake roots and ToE imports.

The misleading volume/cross-volume alias exports retired by main remain retired:
the exact legacy-alias baseline is now empty (zero, down from 96). Main's
opaque/unsafe/partial and trivial-only source restrictions remain enabled,
combined with recursive comment-aware scans and the parameterized Unit-type
ceiling of 13. No gate was disabled to resolve the merge.

Both Kepler formulations remain: the positive-parameter model keeps
`kepler_ratio_constant`; main's general conditional algebra is retained as
`kepler_ratio_constant_of_squared_laws`, alongside `kepler_period_squared`.
The selected kernel inventory is now 80 declarations, including both of those
imported results and two RadialDilation results. Combined-revision Lean CI and the full repository CI have passed.
The draft PR is conflict-free; no PR merge into main has been performed.

## Seventh-pass changes: computation, categories, pattern, expansion

This pass clears the remaining legacy-hype cluster (Vol35–37, Vol44,
Vol48, Vol54), classifies the Vol29 equilibria, and corrects the Vol04
Robertson header overclaim (adversarial-audit item H1). All changes are
purely additive: every declaration consumed by `OmegaProtocol.lean` keeps
its name and signature, and no Lake roots or `ToE` imports changed.

- Vol35 adds a toy computability semantics (`Machine`, `run`, `Halts`)
  with halting propagation, bounded-halt decidability, halt/loop
  witnesses, and the halting diagonal theorem `halts_diagonal`.
- Vol36 adds a skeletal FinSet category with products, equalizers,
  exponentials and subset characteristic maps. It is honestly scoped:
  not a full elementary topos.
- Vol37 adds `ReactionSystem` with the Turing instability criterion,
  the exact diffusivity-ratio threshold, and a verified witness.
- Vol44/Vol48 replace fixed constants with variable positive
  parameters (`DeSitterSpace`, `Compactification`), scaling/inverse
  laws, antitonicity, and benchmarks.
- Vol54 adds the empty type's universal property.
- Vol29 classifies all Lotka–Volterra equilibria under nonzero rates.
- Ten regression examples and ten kernel-audit targets were added
  (inventory now 142 selected declarations).

Local validation: 39 Python/tooling tests, axiom/vacuity/trivial audits
all clean, CI grep gate clean. The pinned Lean kernel build and the
live transitive-axiom gate both pass on PR #47 (Lean CI run
36270581122, 2026-09-26): full `lake build ToE` green, all 142
kernel-audit declarations resolve with zero unexpected axioms.
Along the way the PR also repaired PR #46's merge damage
(stranded top-level sections re-nested in Vol03/05/07/22/23/24/27/33,
missing `noncomputable` markers, `λ` parse errors, and 17 missing
`ProofRegression` imports), so `main` goes from red back to green.

## Eighth-pass changes: P1 remediation — honest names, realizable hypotheses

This pass completes the P1 items left open by the adversarial audit's
remediation log (R.5): vacuous-hypothesis patterns, the `*_axiom`
renames, the Λ/G fixed-constant reconciliation, and the naming-convention
gate. It is the closing pass of the corpus "tightening" program; no gate
was disabled, and every ratchet only tightened.

- **Gate hardening (`audit_vacuity.py`)**: new `--max-axiom-names` metric —
  no theorem, lemma, definition, or structure field/assignment may be
  *named* `axiom_*`/`*_axiom`. The corpus contains zero Lean `axiom`
  primitives, so such names misrepresent kernel-checked theorems or
  model-law fields as postulates. CI now runs it at 0; two fixture tests
  cover detection and prose/`law_*` exemption. Local count: 70 → 0.
- **`*_axiom` renames (70 total)**: all 44 protocol delegations renamed
  after the content they prove (`handshaking_lemma`,
  `feedback_convergence`, `hadamard_unitary`, `cantor_diagonal`,
  `turing_instability_ratio`, `wheeler_dewitt_balance`, ...); 13
  foundation law-fields `axiom_*` → `law_*` (they are model laws carried
  as structure data); 10 volume witness theorems renamed
  (`great_filter_witness`, `dyson_sphere_witness`, `omega_point_exists`,
  ...); three pure duplicates deleted (`axiom_gauge_symmetry`,
  `contextuality`, `axiom_information_preservation`).
- **Vacuous-hypothesis retirements (audit H2)**: the unsatisfiable-in-model
  premises (`mutualInformation > 0`, `Φ = 1`, `asymmetryTensor ≠ 0`,
  `EnergyDensity + 3·Pressure < 0`, `ComplexityEntropy B > … A`) are gone.
  Genuine restatements over non-degenerate models:
  `InformationNetwork.log_ratio_nonpos`,
  `InformationNetwork.log_inequality_of_multiplicative_DPI` (the
  log-triangle ingredient), `InformationNetwork.overlap_one_identifies`
  (strict-separation law), Vol22 network `perfect_overlap_same_entity`
  and persistent version, Vol15 fluid acceleration, Vol27
  `IntegratedSystem` positivity plus the honestly scoped `Experiences`
  dictionary.
- **P→P removals (audit H3)**: `Vol04.schrodinger_equation` and its
  protocol wrapper (hypothesis restated as conclusion) deleted; the
  equation is documented as a model postulate. Vol03
  `kms_transitivity`/`zeroth_law` now take KMS-temperature uniqueness as
  a genuine hypothesis over every state instead of assuming `β₁ = β₂`.
  Vol19's zero-entropy legacy cluster retired.
- **Vol09 poisoned well removed (audit H2)**: `EPR_Entanglement := False`
  and the `Iff.rfl` "equivalence" replaced by a two-qubit separability
  model — `IsProduct`, `Entangled`, `correlationDet`, product ⇒ det = 0,
  det ≠ 0 ⇒ entangled, Bell-state witness on both sides; only the sound
  ER⇒EPR direction is claimed.
- **Λ/G reconciliation**: Vol44's fixed `Λ := 1` cluster and Vol48's
  fixed `G := 1, V := 1` cluster retired; each module now has exactly one
  Λ/G notion (the `DeSitterSpace`/`Compactification` structure fields),
  and the protocol delegates to the parameterized theorems.
- **Kernel inventory**: 142 → 155 selected declarations (the new network,
  separability, fluid, dictionary, and structure theorems).

Local validation: 41 Python/tooling tests (two new), `audit_axioms --max 0`
clean, `audit_vacuity` clean at all-zero ratchets including the new
axiom-name gate, CI grep gate clean, ruff/mypy clean. The pinned Lean
kernel build and transitive-axiom gate run in CI on this branch (no local
Lean toolchain is obtainable in this environment; see the Lean CI status
on the PR).

## Ninth-pass changes: Robertson, the full ER=EPR dictionary, real dynamics

Three content additions on the same branch, each closing a gap the
audit trail flagged:

- **Robertson uncertainty (Vol04, general complex inner product
  space).** New `Robertson` section over an arbitrary `H` with
  `[InnerProductSpace ℂ H]`: `SelfAdjoint`, `expval`, `deviation`,
  `variance`, `ccomm` (A∘B − B∘A), the self-adjoint transfer
  `inner_dev_eq` (the former MISSING step (b)), the commutator link
  `comm_link` (former step (c)), and
  `robertson_uncertainty : Var(A)·Var(B) ≥ (|⟨ψ,[A,B]ψ⟩|/2)²` for
  self-adjoint A, B and a normalized state ⟨ψ,ψ⟩ = 1. Unlike the
  one-dimensional minimal model (where commutators vanish), this is
  genuinely nontrivial mathematics: Cauchy–Schwarz, the exact
  cancellation of the scalar-shift corrections under normalization,
  and the triangle bound ‖z − conj z‖ ≤ 2‖z‖. Protocol wrapper
  `robertson_uncertainty` added.
- **Exact ER=EPR dictionary (Vol09).** The converse
  `product_of_correlation_det_zero` (a 2×2 coefficient matrix factors
  as an outer product iff its determinant is zero — case split on the
  pivot entries) upgrades the sound-direction-only dictionary to
  `er_epr_iff : EinsteinRosenBridge ψ ↔ EPR_Entanglement ψ`, with
  `isProduct_iff_correlation_det` and
  `entangled_iff_correlation_det_ne_zero` as the exact criteria.
  Protocol wrapper `cross_vol09_vol22_er_epr_dictionary_iff` added.
- **Genuine Schrödinger dynamics (Vol04).** The retired P→P theorem is
  replaced by a constructed and verified solution:
  `schrodingerTrajectory ω ψ₀ t = exp(−iωt)·ψ₀` with a real
  `HasDerivAt` derivative, the self-adjoint `hamiltonian E := z ↦ E·z`
  (self-adjoint for real energies), and
  `schrodinger_equation : iℏ·dψ/dt = H_{ℏω} ψ` proved from the
  derivative — the ℏ-identity holds without unfolding the model's
  hbar. The legacy zero `time_derivative` remains, documented as
  unused. Protocol wrapper `schrodinger_dynamics` added.
- Kernel inventory: 155 → **164** selected declarations.

Local validation: 41 Python/tooling tests, `audit_axioms --max 0` → 0,
`audit_vacuity` all-zero metrics, CI grep gate clean. The Lean build
and the transitive kernel-axiom gate run in CI on the branch.

## Tenth-pass changes: term-mode identities, placeholder naming, ratchet closed

The rewritten `audit_vacuity.py` (ratcheted metrics: misleading
trivially-stated theorems, axiom-named declarations, `Nonempty Unit` stubs,
`Unit`-typed volume definitions, decorative hypotheses, closed-truth
hypotheses, identity proofs, trivial-only proofs, plus the exact `*_Stmt`
alias baseline) now reports zero on every metric, and CI blocks all of them at
zero.

**New detector.** `identity_proofs` recognises term-mode pass-throughs
(`:= h`) in addition to `:= by exact h` / `:= by intro h; exact h`. The new
fixture in `test_source_audits.py` covers both directions (term-mode
`:= hdet` flagged; the projection body `:= S.tr_one` and the delegation body
`:= global_lemma` stay exempt). The detector immediately surfaced
`Vol01.liouville_linear`, a hypothesis restated as its own conclusion under
the name of Liouville's theorem; it is retired in favour of the genuine
`symplectic_linear_map` (determinant-one linear maps preserve the symplectic
area form, proved from `linear_map_scales_omega` by `ring`).

**Retired definitional restatements (Vol27).** `consciousness_from_omega` and
`freeze_implies_low_integration` were the definition
`isFrozen := forwardFlux ≤ freezeBoundaryThreshold` unfolded twice — the
second through the then-deleted `freeze_boundary_value`, its only remaining
live caller (the branch would not have compiled without this fix). The
definitional content, now including the numeric threshold, is stated once as
`OmegaAxioms.bridge_isFrozen_iff`:
`isFrozen R₁ R₂ ↔ forwardFlux R₁ R₂ ≤ (0.012 : ℝ)` by `Iff.rfl`.
`consciousness_qrf` (whose statement is `abs_nonneg` and which duplicated
`integrated_info_nonneg`) is likewise retired.

**Placeholder naming (Vol23).** The placeholder density layer
(`Trace := 1`, `OffDiagonal := 0`, `Decohere ρ := ρ`) now carries its
definitional consequences under the `bridge_*` convention:
`bridge_decoherence_trace_preserving`, `bridge_decoherence_suppresses`,
`bridge_trace_normalized`, `bridge_decoherence_normalized`,
`bridge_decoherence_phi_nonneg`, `bridge_decoherence_preserves_normalization`,
with the protocol wrapper renamed `bridge_decoherence_normalized`. The
misleading `decoherence_as_phi_decay` — docstring claiming "Φ(ρ,E) → 0 means
I(ρ:E) → 0" while the statement concluded `Trace (Decohere ρ) = 1` with an
unused hypothesis — is retired. `complete_decoherence_vanishes` no longer
takes vacuous `0 ≤ 0` / `0 ≤ 1` hypotheses; the `dephase` side conditions are
discharged by `le_refl 0` / `zero_le_one`. The genuine `QubitState` layer
(`purity_le_one`, `dephase` positivity, coherence decay, plus-state
benchmarks) is unchanged.

**Vol27 naming.** `substrateindependence` →
`bridge_integratedInformation_eq_impedance` (both sides are
`|asymmetryTensor|`; identity by `rfl`) with protocol wrapper
`bridge_substrate_independence`.

**Recurrence replacement sharpened.** The `schrodinger_from_discrete_limit`
replacement is restated in successor form (`ψ t.succ = H (ψ t)`) so the
uniqueness induction and the `Function.iterate_succ_apply'` application are
syntactic matches rather than defeq bets on `n + 1` vs `n.succ`; the iterate
proof rewrites with Mathlib's lemma directly and closes definitionally.

**Additional naming fixes.** `Vol09.bh_entropy_is_holographic` — whose banner
announced a "GENUINE PROOF" of the holographic dictionary while the body is
`dsimp` on two names for the same Bekenstein-Hawking expression — is now
`bridge_bh_entropy_is_holographic` (referenced from `ProofRegression`) with a
banner stating the definitional content. `Vol24.quantum_advantage_from_phi` (a
duplicate of `bell_violation` under a Φ-flavoured name) is retired.
`OmegaProtocol.critical_density` (`rfl`, because `Vol07.CriticalDensity` is
*defined* as `3H²/(8πG)`) is `bridge_critical_density`. `APPA`'s
`low_le_all`/`high_le_high` and `Vol08.kms_exterior_vacuum` gain docstrings
stating that they hold by the model definitions (`LE` instance;
`KMSState ≡ True`).

**Kernel-name inventory.** One kernel-audit target was renamed
(`OmegaProtocol.Vol09.bridge_bh_entropy_is_holographic`); the target count is
unchanged at 164, no target was deleted, and every other edit touches unlisted
declarations plus the renamed `bridge_*` witnesses and the
`Vol01`/`Vol23`/`Vol24`/`Vol27` retirements.

Local validation: `audit_vacuity.py` with all eight zero-ratchets plus the
alias baseline (including
`--max-decorative-hypotheses 0 --max-trivial-hypotheses 0 --max-identity-proofs 0`)
exits 0 with every count at zero; `audit_axioms.py --max 0` → 0; 47
Python/tooling tests pass; ruff and mypy clean; the CI grep gate is clean. The
pinned `lake build ToE` and the transitive kernel-axiom gate run in Lean CI on
this branch (no local Lean toolchain exists in this environment), so kernel
acceptance of the edited declarations — `bridge_isFrozen_iff` (`Iff.rfl` at a
new statement), `discrete_recurrence_unique`/`discrete_recurrence_iterate`
(successor form), `complete_decoherence_vanishes`
(`le_refl 0`/`zero_le_one`), and the `rfl`/`abs_nonneg` bridges — is pending
that build.

`txt_proofs/` snapshots are regenerated from `lean_proofs/`, so the plain-text
companions no longer cite retired names; the stale case-variant
`txt_proofs/Vol22_ERequalsEPR.txt` is removed.

## Eleventh pass: the four degenerate-model stacks redesigned

The tenth pass closed the *naming* debt (`axiom_*` → `law_*`, `*_axiom` →
content names); the eleventh pass closes the *statement* debt it left open —
the four places where a physical name sat on a definitional restatement. Each
site was replaced by a genuine statement; none was merely renamed.

1. **Vol02 electromagnetism.** `ExteriorDerivative _ := 0`,
   `HodgeStar _ := 0`, `J := 0` and the constructed witnesses
   (`ExteriorDerivative_linear`, `ExteriorDerivative_sq_zero`) are gone.
   Forms are Mathlib `ContinuousAlternatingMap`s on `EuclideanSpace ℝ (Fin 4)`;
   `d` is Mathlib's `extDeriv`; `d_squared_zero` is `extDeriv_extDeriv`
   (symmetry of second derivatives) under a genuine `ContDiff ℝ ∞` hypothesis;
   `contDiff_d`, `d_add`, `d_smul` are derived from the `fderiv` API
   (`alternatizeUncurryFinCLM`); gauge invariance and gauge composition follow
   from `d² = 0`. The inhomogeneous law `d⋆F = ⋆J` is carried explicitly as
   model-law data (`SourcedField.law_dual_maxwell`) and documented as such,
   because Mathlib has no Hodge star.  (Note: the form variable is named `η`
   because `open scoped ContDiff` makes `ω` a notation for the top of `ℕ∞ω`.)
2. **Vol13 quantum gravity.** `H_matter := 0`, `H_gravity := 0`, `H_total` and
   the `simp`-proved constraint are retired; `wheeler_dewitt_balance` takes the
   constraint as a hypothesis over arbitrary operators, and `MiniSuperspace`
   exhibits a satisfiable, non-automatic instance with genuine `p²/(2a³)` and
   `-k·a` terms.
3. **`KMSState`.** The concrete modular model's KMS field is the trace equation
   `ω_ρ (A * B) = ω_ρ (B * A)` — a genuine predicate, proved *for the model*
   by `ω_ρ_trace` (Mathlib's basis-independent `LinearMap.trace_mul_comm`)
   rather than absorbed into `True`; a non-tracial functional falsifies it.
   The model's failure to determine a temperature is a theorem
   (`Vol03.kms_temperature_uniqueness_fails`), and Vol08 proves both
   `kms_exterior_vacuum` (KMS at `β = 2π/κ`) and the reciprocal temperature law
   `kms_beta_hawking` (`(2π/κ)·T_H = 1`). Scope: this is the type-I tracial
   case (`Δ = 1`, identity flow); it is not a faithful type-III modular
   automorphism group, and the docstring says so.
4. **APPA `≤`.** The nested `IntegrityLabel.low_le_all`/`high_le_high`
   declarations that the public names merely re-exported are deleted; the
   public `APPA.low_le_all`/`APPA.high_le_high` are *derivations* by case
   analysis over the two-element label type, and the docstrings no longer
   present the facts as disclosures.

**Retired "Next:" items.** The Vol03 row no longer says the modular-theory
bridge evaluates in the zero model; the Vol13 row no longer says the
Wheeler-DeWitt balance is merely retained; the APPA/KMS "these hold by the
model definitions" caveats are gone. What remains open is stated, not
disguised: a Hodge-star development (not in Mathlib), a microscopic derivation
of the Clausius balance, a derivation of the minisuperspace constraint from a
gravitational action, and a faithful type-III modular group. The disclosed
model choices are `StateSpace := ℂ`/`QRegion := Unit`, the placeholder
functional calculus `op_pow A z := A` exercised by the modular-operator law,
the model postulate `PhotonMass := 0`, and the toy minisuperspace.

**Kernel and tooling status.** The redesigned declarations are in the kernel
audit (173 selected targets, including the ten new ones
`Vol02.d_squared_zero`, `Vol03.{kms_holds_at_every_temperature,
kms_temperature_uniqueness_fails, zeroth_law, clausius_inequality}`,
`Vol08.{kms_exterior_vacuum, kms_beta_hawking}`,
`Vol13.wheeler_dewitt_balance`, `APPA.{low_le_all, high_le_high}`; the retired
`kms_transitivity` name was replaced, not left dangling). Local:
`audit_axioms.py --max 0` → 0; `audit_vacuity.py` with all eight zero-ratchets
plus the alias baseline → exit 0 with every count zero; 47 Python/tooling
tests pass; CI grep gate clean; ruff/mypy clean. The pinned `lake build ToE`
and the transitive kernel-axiom gate run in Lean CI on the branch (see the
Lean CI runs for `f99c792`…`9b7aa5a`); the compile errors that CI surfaced
(`Module`/`Decidable` metavariables, a no-goals tactic, the `ω` scope clash,
noncomputable real arithmetic in Vol13, and a form-degree mismatch in the
sourced-Maxwell carrier) were fixed by the follow-up commits; Lean CI is **green on `7a5fbf2`** — push run `37588987044` (job
"Lean build (mathlib cache)", all steps success) and PR runs
`37588993997`/`37588994016` — i.e. the pinned `lake build ToE` and the
173-declaration transitive-axiom gate both pass on the redesign.

## Twelfth and Thirteenth passes: non-trivial `QRegion`, zero `Unit` definitions corpus-wide, non-tracial 2×2 KMS, unitary gate matrices, subobject classifier, and verified stack compiler

1. **Twelfth pass (`QRegion` upgrade, PR #57).** Upgraded `QRegion` from `Unit`
   to the compact probability interval `{ p : ℝ // 0 ≤ p ∧ p ≤ 1 }` with
   non-zero von Neumann entropy, overlap density, mutual information, pair
   distance, COD profile, and asymmetry flux. Expanded `kernel_audit_targets.json`
   from 173 to 226 targets.
2. **Thirteenth pass (eliminating the remaining `Unit`/zero stub layer and
   completing all volume frontiers):**
   - **Zero `Unit` definitions across all 69 `.lean` files:** `StateType`,
     `PureState`, `TraceOp`, `ConnesInvariant`, `III₁`, `Observable`, and
     `commutator` in `OmegaAxioms.lean` are now substantive non-`Unit`
     types/structures (`no_pure_qregion_states`, `no_finite_trace_of_infinite_identity`,
     `connes_III1_ne_I1`, `concreteTypeIII1Algebra`), and `audit_vacuity.py`
     enforces `--max-unit-types 0` across every `.lean` file in `lean_proofs/`
     (removing the former `Vol*`-only filter).
   - **Parametric Fisher-information / KL Hessian (`OmegaUnifiedFoundation.lean`):**
     proved via Mathlib `HasDerivAt` (`klSecondOrder_first_deriv`,
     `klSecondOrder_hessian_eq_fisher`) that the second derivative of the
     second-order Kullback–Leibler expansion equals the Fisher metric $1/\theta$.
   - **Weyl correspondence (`Vol01_ClassicalMechanics.lean`):** replaced `Unit`
     observable helpers with the symplectic bilinear form on `Observable` and
     proved `weyl_commutator_quotient_eq_poisson` for all $\hbar \neq 0$.
   - **Non-tracial $2\times 2$ KMS state (`Vol03_Thermodynamics.lean`):**
     constructed the non-commutative $2\times 2$ matrix algebra `Obs2` and
     two-level Gibbs state `gibbsState`, proving non-traciality
     (`gibbsState_not_tracial`), modular scaling group law (`modularScale_add`),
     the two-level KMS identity (`twoLevel_kms_holds`), unique inverse
     temperature determination (`twoLevel_kms_iff_eq : IsTwoLevelKMS ΔE β γ ↔ γ = β`
     for $\Delta E > 0$), and the KMS-derived Zeroth Law (`twoLevel_kms_zeroth_law`).
   - **Differential covariant divergence (`Vol05_GeneralRelativity.lean`):**
     upgraded `Geometry.spacetime` to `ℝ` and proved derivative-level
     conservation of energy-momentum (`real_conservation_of_energy_momentum`).
   - **Unitary $2\times 2$ gate matrices (`Vol34_QuantumComputing.lean`):**
     constructed `GateMatrix` with `matH`, `matX`, `matZ`, proving `matH_unitary`,
     `hadamard_conjugates_X_to_Z`, `pauli_XZ_noncommutative`,
     `interpGate_compose`, `interpGate_injective`, and `matH_preserves_norm`.
   - **Pullback subobject classifier (`Vol36_ToposTheory.lean`):** proved
     `skel_subobject_classifier` and `skel_subobject_pullback_universal`.
   - **Verified stack compiler (`Vol53_UniversalCompiler.lean`):** added the
     input-reading expression language `Expr` and stack machine `Instr`, proving
     compositional substitution (`evalExpr_subst`, `subst_assoc`) and
     McCarthy–Painter compiler correctness (`compile_correct_stack`,
     `compile_correct`).
   - **Volumes 40–43, 45–47, 50–52:** closed all remaining "Next:" items
     (`survivalProb_le_one`, `pathCost_ge_direct`, `shellArea_closed_form`,
     `two_hop_walk_symm`, `branchMeasure_split`, `hostOps_strict_growth`,
     `kardashevPower_strictMono`, `no_surjective_subset_indexing`,
     `relaxIter_converges`, `omegaTimeMap_lt_horizon`).
   - **Kernel inventory:** expanded from 226 to **260** declarations in
     `kernel_audit_targets.json` (recounted on 2026-10-12; the pass note
     originally said 262).
