    Omega Theory: Independent Technical Review
     Derivations, Lean 4 proofs, and the calculation that decides the programme

                                     Prepared for Jacob See

                                        15 December 2026


                                              Abstract

    The repository is in better formal shape than most attempts at a theory of everything, and
    in worse physical shape than its volume count suggests. Those two statements describe the
    same fact from opposite sides. The Lean corpus is genuinely kernel-checked: zero sorry,
    zero axiom, zero native_decide across 77 files and 14,677 lines. The derivations in the
    technical note are correct as written. What the corpus does not contain is the step that
    would make it a theory rather than a framework: a construction of the field Φ from Q-region
    data, and a derivation of the radial coeﬀicient κ(Φ) that the two-factor law requires. The
    two explicit benchmarks built to supply that coeﬀicient return the wrong sign. This review
    verifies the derivations independently, audits the Lean corpus at source level, and argues that
    the negative result is narrower than it is currently presented as being: the benchmarks hold
    the Q-region lattice spacing fixed, and the two-factor law does not. The shortest path to a
    decision is one calculation with a spacing derived from the state, not another volume.


Contents
1 Verdict                                                                                              2

2 What the corpus actually contains                                                                    2

3 Derivation audit                                                                                     3

4 Lean audit                                                                                           5

5 The load-bearing problem                                                                             8

6 Repair plan                                                                                          9

7 What “fundamental” would require                                                                    10

A Independent numerical checks                                                                        11

B Lean corpus at a glance                                                                             12




                                                  1
1    Verdict
The repository is unusually honest about its own status, and that honesty is the most useful
thing in it. The README opens by calling the programme exploratory and not a validated
theory of everything; the technical note carries a claim-by-claim ledger; the roadmap measures
the distance to a theory of everything in open choices and carried laws. I checked the ledger and
the derivations independently and I agree with the self-assessment. The purpose of this review
is not to repeat it but to sharpen it, because one item in it is stated less precisely than it could
be, and that item is the one that matters.
Three findings organise everything else.
First, the derivations are correct. Every equation I checked in the technical note and the radial-
metric note reproduces: the logarithmic chain distance, the two-factor law, the obstruction, the
Schwarzschild dictionary, and the golden-ratio bound. The Markov benchmark table reproduces
to seven decimals. This is not a corpus with arithmetic errors in it. It is a corpus whose load-
bearing statements are conditional on hypotheses the theory has not derived, and which says
so.
Second, the Lean proofs are real and they are not physics. There are no sorrys, no axioms,
and no native_decide escapes. But the concrete model lives on a one-dimensional Hilbert
space C, which forces every operator to be scalar, the algebra to be commutative, and every
functional to be a trace. The modular-theory pillar is therefore the trivial case, and the physics
enters as sixteen carried law_* structure fields that #print axioms cannot see. The theorems
are theorems about chosen functions. That is a legitimate thing to kernel-check, and it is not
evidence for the theory.
Third, and decisively, the map from Q-region data to the metric is missing, and the two attempts
to build it fail. The two-factor law needs the radial coeﬀicient κ to grow and diverge as Φ → 1.
Both explicit benchmarks make it shrink. The repository records this correctly as a negative
consistency result. What it does not record is that the result is a statement about a homogeneous
lattice: both benchmarks hold the site spacing a fixed, and the two-factor law’s κ is a coeﬀicient
per unit coordinate length, which is not the same quantity. The missing object is a(Φ), and
it must come from the state rather than from a fit. Section 5 works out what that derivation
would have to produce.
The four obligations a theory of everything must discharge are all unmet: specify the basic
object without a free function, derive the metric from it, derive the gravity and Standard Model
bridges rather than assume them, and produce one number computable before measurement.
The repository’s own census puts the distance at fourteen open choices and sixteen carried laws.
That is the honest measure of the programme. It is not a large number, and it cannot be reduced
by writing another volume; it can only be reduced by deriving one of the fourteen.


2    What the corpus actually contains
The repository presents three layers that are easy to conflate and should not be. The first layer
is the prose derivations: the technical note and the radial-metric note. These are conditional
mathematics, mostly correct, and explicitly labelled as exploratory. The second layer is the Lean
corpus: seventy-seven files, fourteen thousand lines, a thousand theorems. The third layer is
the simulation suite: seven scripts, five executable, each exercising a chosen model rather than
deriving one.
The fifty-four volumes are the part most likely to be over-read. They are not fifty-four derivations
of physics. They are toy models with physics names, and the repository says so in the fine print.
Volume 05, “General Relativity”, instantiates the QFIMGeometry structure with every component

                                                 2
zero, so the Einstein equation it checks is 0 = 0; the Schwarzschild material in the same file
supplies the lapse function f (r) = 1−2GM/r and the Kretschmann scalar as stipulated formulas,
neither derived from the metric. Volume 10, “Standard Model”, is a real scalar with a quartic
potential and vacuum expectation value set to one, with the gauge group written as a definitional
product SU3 × SU2 × U1 and the generation count set to three by rfl. There is no gauge field,
no fermion, and no Yukawa coupling anywhere in it.
This is acceptable as scaffolding. It becomes a problem only when the volume count is treated
as evidence of coverage. The roadmap is right that structure does not accumulate into physics
by accumulation, and the corpus would be stronger if the volume names were prefixed with the
word “model” wherever they appear in the table of contents.

Layer                        What it is                              What it is not
Technical and radial notes   Conditional mathematics, correctly      A derivation of spacetime
                             labelled
Lean corpus                  Kernel-checked algebra of chosen        A formal proof of the physical the-
                             functions                               ory
Simulations                  Executable toy models                   Empirical evidence or derivations
Vol. 05 “General Relativ-    Zero-curvature instance plus stipu-     Einstein’s equations derived
ity”                         lated Schwarzschild formulas
Vol. 10 “Standard Model”     Real scalar, quartic potential, defi-   The Standard Model
                             nitional gauge product
Cross-volume theorems        Structural consistency inside one       Unification of physical domains
                             formal corpus

Table 1: The three layers and two representative volumes. The right-hand column is the reading
the repository itself disclaims; it is repeated here because the volume titles invite the opposite
reading.



3     Derivation audit
I re-derived every result in the two notes that carries physical content and checked the algebra
numerically with SymPy. The summary is that the mathematics is sound and the claims are
correctly scoped. The table below records the status of each load-bearing statement.


3.1   The logarithmic distance

The result in Section 2 of the technical note is a correct solution of a conditional Cauchy equation.
If a positive kernel composes multiplicatively along a chain and the length is additive and regular
in the link kernel, then d = −ℓP ln K is the unique positive solution. The proof is standard
and the stated hypotheses are the right ones: without regularity the additive equation admits
pathological solutions, and the note says so.
The more valuable result is the negative one. The repository’s own Lean file proves that
the stronger multiplicative bound does not follow from the data-processing inequality:
upper_multiplicative_bound_fails is a machine-checked counterexample. An earlier prose
argument, held outside the repository, claimed the triangle inequality followed from DPI alone.
It does not, and the Lean version carries the bound as a hypothesis rather than hiding it. This
is exactly how a formal development should behave, and it is worth saying plainly: the corpus
is more rigorous than the prose it accompanies.




                                                  3
#     Claim                          Status                  Independent check
D1    I(i : j) = Si + Sj − Sij         Standard definition   Not in dispute
D2    d = −ℓP ln K is the positive Correct, conditional      Cauchy equation; verified
      additive solution under (M),
      (A), (R)
D3    The data-processing inequal- Correct negative re-      Lean proves the failure
      ity does not supply the multi- sult
      plicative bound
D4    Two-factor law h = ℓ2P γ, grr = Correct under (M),     Algebra verified
      ℓ2P κ2               √           (A), (L), (R), (G)
D5    ℓP alone: R =          ρ2 − A2 , Correct               All four rows verified
      gRR = (1 − Φ2 )2 , MADM = 0,
      MMS < 0
D6    Φ-form Schwarzschild with Correct algebra; an          Transform verified
      Φ = M/(2ρ)                       identification
D7    Required √      κ/κ0          = Correct consequence    Verified to 4 × 10−11
      (1 + Φ)2 / 1 − Φ2
D8    Golden-ratio
              √       bottleneck at Correct                  Verified; f ′′ < 0 at the critical point
      Φ∗ = ( 5 − 1)/2
D9    Markov benchmark: κ strictly Correct for that fam-     Table reproduced to 7 decimals
      decreases with Φ                 ily
D10   Entangled-chain benchmark: Reported; consistent        Not independently reproduced
      same sign                        with D9

Table 2: Derivation audit. “Correct, conditional” means the implication holds under hypotheses
the theory does not derive.

3.2   The two-factor law and the obstruction

The two-factor law is correct under its five assumptions, and the fifth assumption is doing all the
work. Assumptions (M), (A), (L), and (R) are statements about a discrete chain. Assumption
(G) asserts that a smooth, positive-definite quadratic form exists in the continuum limit. That is
the entire claim that the chain is a spatial geometry, and it is assumed rather than derived. The
note labels it correctly; a reader who skims the boxed formula will miss that the box contains
an assumption.
The obstruction in Section 4 is the strongest result in the corpus and deserves more prominence
than it receives. If ℓP (Φ) is the only Φ-dependence
                                          √             of the spatial metric, then with a harmonic
                                              2 − A2 , the radial component is g
                                                                                 RR = (1 − Φ ) ≤ 1,
profile Φ = A/ρ the areal radius is  R  =   ρ                                                2 2
                                   √
the ADM mass vanishes because 1 − Φ2 = 1−A2 /(2ρ2 )+· · · has no 1/ρ term, and the Misner–
Sharp mass is strictly negative. I verified all four rows. The physical reading is unambiguous:
the canonical profile can serve as a microscopic resolution scale, but it cannot by itself produce
gravitational attraction. The information metric has to supply the mass. This is a genuine no-go
result for the naive reading, and it is the reason the two-factor law needs κ.


3.3   The Schwarzschild dictionary

The dictionary in Section 5 is correct and it is an identification. With Φ := ψ − 1, where ψ is
the isotropic conformal factor, the exact vacuum solution is
                         (        )
                           1−Φ 2 2                 (              )         M
                 ds = −
                   2
                                     dt + (1 + Φ)4 dρ2 + ρ2 dΩ2 ,       Φ=     .            (1)
                           1+Φ                                              2ρ
I checked the coordinate transform: the areal radius is R = ρ(1 + Φ)2 , its derivative is dR/dρ =
1 − Φ2 , the areal radial component is ((1 + Φ)/(1 − Φ))2 , and −gtt = 1 − 2M/R identically. The

                                                 4
horizon sits at Φ = 1, where ρ = M/2, R = 2M , and the area is 16πM 2 . All of this is the
textbook isotropic Schwarzschild metric written in a different variable, which is why it is exact.
The note is careful to say that this is a dictionary, not a derivation. The care is justified: the
same algebra would hold for any field renamed to Φ, and nothing in the construction ties Φ to
Q-region data. The required coeﬀicient follows immediately from the two-factor law:
                                         κ   (1 + Φ)2
                                            =√        ,                                        (2)
                                         κ0    1 − Φ2
which is strictly increasing and diverges as (1 − Φ)−1/2 at the horizon. The product ℓP κ is
exactly (1 + Φ)2 , so the microscopic scale and the correlation rate compensate exactly. That
compensation is the whole content of the two-factor law, and it is the reason the sign of κ(Φ) is
the deciding question.


3.4   The golden-ratio bound
                                                                       √
The bound in Section 8 is correct and the proof is elegant. With Φ∗ = ( 5−1)/2 and t = Φ−Φ∗ ,

                        1 − Φ2 = Φ∗ (1 − 2t) − t2 ≤ Φ∗ (1 − 2t) ≤ Φ∗ e−2t ,                    (3)
                        ∗
so e2Φ (1 − Φ2 ) ≤ Φ∗ e2Φ with equality only at Φ∗ . Numerically the maximum is 2.127305 and
the second derivative   at the critical point is −15.39, confirming a maximum. The bottleneck
              ∗ √
constant e−Φ / Φ∗ = 0.68562 matches the note. The result is a property of the chosen disformal
factor, not a prediction; the note says so, and the robustness formula Φ∗ (a, p) shows the golden
value is special to the unit-rate choice. It should not be quoted as evidence for the theory.


3.5   The negative results

Both Q-region benchmarks are correct as stated, and their scope is narrower than the prose
suggests. The Markov benchmark defines a classical-diagonal qubit chain, computes the exact
pair mutual information In = ln 2 − h2 ((1 + λn )/2), normalises the excess over a chosen baseline,
and derives
                                 1                dκ           D
                        κ(Φ) = − ln λ(Φ),             =−              < 0.                      (4)
                                 a                dΦ      a λ atanh λ
The table in the note reproduces exactly: at Φ = 0.9 the benchmark gives κ/κ0 = 0.0293 while
the Schwarzschild dictionary requires 8.28. The entangled-chain benchmark reports the same
sign across N = 8, 10, 12, 14.
Both results are statements about a chain whose sites sit at fixed coordinate spacing a. That
is the assumption I want to isolate, because it is not innocuous. In the two-factor law, κ is
the coeﬀicient in dσ = κ dr: it counts correlation deficit per unit coordinate length. In the
benchmarks, κeﬀ is the decay rate per unit site. The two coincide only when a is constant. The
benchmarks therefore test the fixed-spacing identification of κ with 1/ξ, not the two-factor law
itself.


4     Lean audit
I audited the corpus at source level; I did not run lake build, because no Lean toolchain is
installed in this environment. The kernel check is the repository’s CI claim, not mine. What
follows is a source audit, and it is unusually clean.
The remediation history matters. Earlier revisions contained True := trivial bodies and
*_axiom theorems whose proofs were ⟨()⟩. Those were removed in a sequence of honesty passes,

                                                5
                        Metric                                     Count
                        Lean files (including lakefile.lean)           77
                        Lines of Lean source                       14,677
                        Named theorems and lemmas                   1,009
                        Definitions and abbreviations                 455
                        Structures                                     78
                        Anonymous examples                            177
                        sorry in code                                   0
                        axiom declarations in code                      0
                        native_decide                                   0
                        admit, sorryAx, ofReduceBool                    0
                        implemented_by, extern, unsafe, opaque          0
                        law_* fields (raw count)                       26
                        Carried law_* fields (repository census)       16

Table 3: Corpus-level audit. The zero counts are real and are the product of a documented
remediation pass, not an accident.

and the current cleanliness is the result. The residual risk is not hidden sorry; it is that the
assumptions were relocated into structure fields rather than eliminated.


4.1   The model is one-dimensional

The concrete carrier is StateSpace := C. On a one-dimensional Hilbert space every operator is
scalar multiplication, the algebra is commutative, and every functional is a trace. The repository
proves these consequences rather than assuming them, which is the right thing to do, and it
also states the consequence plainly in its scope warning: the modular theory is the tracial case,
the modular operator is the identity, and the modular flow is trivial. A faithful type III1 model
would need a higher-dimensional carrier.
This has a precise cost. The “type III1 algebra” pillar is a structure whose connes_invariant
field is set to III1 by rfl. The label is checked; the factor is not constructed. The KMS
condition reduces to the trace equation, which is genuinely satisfied, but it is satisfied because
the model is trivial, not because the modular structure is rich.


4.2   The physics is carried as data

The sixteen carried law_* fields are the actual postulates of the packaged model: the modular
flow group law, the KMS characterisation, relative entropy monotonicity, the Einstein equations,
the Bianchi identity, the cosmological constant, and the metric-equals-QFIM identification. They
are fields of structures, so every instance must supply them, and the repository is explicit that
they are model laws rather than Lean axioms. That is a defensible design choice. It also means
that “zero axioms” is true and misleading: the assumption load has not gone away, it has moved
into the type system where #print axioms cannot report it.
The same applies at the level of the region model. QRegion is a structure with entropy and
density fields, each carrying a positivity proof. The entropy is not computed from a state; it is
supplied. The mutual information is defined as
                                                                            S1 + S2
               mutualInformation R1 R2 = Φ(R1 , R2 ) (1 − Φ(R1 , R2 ))              ,          (5)
                                                                               2
which is a model law, not the quantum mutual information S1 + S2 − S12 . The theorem
mutualInformation_le_quarter is a true statement about this chosen function. It is not a
theorem about quantum information, and the file says so.

                                                6
 Declaration                  What it is                         What it is not
 StateSpace := C              One-dimensional Hilbert space,     A type III1 factor
                              type I1
 QRegion                      Structure with entropy and den-    A region of a quantum state
                              sity fields
 mutualInformation            Φ(1 − Φ)(S1 + S2 )/2               S1 + S2 − S12
 law_* fields                 Postulates carried as data         Theorems
 Vol. 05 Geometry             All-zero curvature instance        Einstein’s equations
 Vol. 10 SM_Gauge_Group       Definitional product of carriers   The Standard Model gauge group

Table 4: The gap between the declaration names and their types. Every row is documented in
the corpus; the table exists so that a reader does not have to reconstruct it.


4.3   Specific defects

The following are concrete and fixable. None of them invalidates a proof; each of them makes a
proof say less than its name suggests.

L1. OmegaUnifiedFoundation.lean, EmergentPhaseSpace: the field law_commutator_to_
    poisson has the type “for every region, the von Neumann entropy is nonnegative”. The
    name promises the ℏ → 0 commutator-to-Poisson limit; the type is entropy nonnegativity.
    Either retype the field or rename it.
L2. Vol04_QuantumMechanics.lean: time_derivative is defined to be 0. Any dynamical
    statement phrased through it is vacuous. Replace it with a genuine parameter or delete
    the dependent theorems.
L3. Vol02_Electromagnetism.lean: PhotonMass := 0 followed by photonMass_eq_zero :=
    rfl. The theorem is the postulate unfolded; the docstring already concedes this. Rename
    it to a definition.
L4. Vol04_QuantumMechanics.lean: hbar := 1. Setting ℏ = 1 is a unit choice, but it strips
    the dimensionful content from any statement that quantifies over it.
L5. Nineteen copies of bridge_volNN_entropy_nonneg across Volumes 45, 47, 50, 52, 53, 54
    and others, each restating QRegion.entropy_pos. Collapse them into one lemma and
    import it.
                                                                         √
L6. Vol24_NonLocality.lean: bell_violation is the arithmetic fact 2 2 > 2. No hidden-
    variable model is quantified over, so the theorem does not express Bell’s theorem.
L7. OmegaAxioms.lean: maxMutualInformation := 1 while the proved bound is 1/4. Valid,
    but the weaker theorem is the one exported.
L8. OmegaAxioms.lean: freezeBoundaryThreshold := 0.012 is a magic number, and the the-
    orems near it are Iff.rfl because the threshold is the definition. It is the most falsifiable-
    looking constant in the corpus and the least derived.


4.4   What would make the Lean corpus meaningful

The corpus would become evidence rather than bookkeeping if it formalised a Q-region state
family rather than a Q-region record. A bounded project that would do it:

1. Define the Markov family ρN (λ) on (C2 )⊗N as a genuine density matrix, and prove the
   pair spectrum, the composition law Cn+m = Cn Cm , and the failure of mutual-information
   composition. This is finite-dimensional linear algebra and is well within Mathlib’s reach.

                                                7
2. Define Φ from I1 and prove that κ(Φ) is strictly decreasing. That converts the current
   negative result from a Python finding into a theorem.
3. Introduce a site-spacing function a(ρ) and prove κphys = κeﬀ /a. This is the identity that the
   current benchmarks cannot express because they hold a fixed.
4. Only then state the continuum limit and check whether the Schwarzschild coeﬀicient follows.
   If it does not, the failure is a theorem rather than a simulation output.

The point of the sequence is that each step is small, checkable, and forces a decision that the
prose currently leaves open.


5     The load-bearing problem
Everything in the programme reduces to one question. Does a Q-region state family exist whose
correlation structure produces
                                   κphys (Φ)   (1 + Φ)2
                                             =√                                           (6)
                                      κ0         1 − Φ2
when Φ is defined operationally from that family, without fitting the answer? The two bench-
marks say no for two specific homogeneous families. The rest of this section explains why that
answer is not yet decisive, and what the deciding calculation looks like.


5.1   Two different quantities

In the two-factor law, κ is defined by dσ = κ dr, where r is the coordinate along the chain. It is
a correlation deficit per unit coordinate length. In the benchmarks, the reported κeﬀ is a decay
rate per unit site: the slope of ln |Cr | against the integer separation r. The relation between
them is
                                                     κeﬀ
                                           κphys =       ,                                     (7)
                                                    a(Φ)
where a(Φ) is the physical spacing between Q-regions. The benchmarks set a constant. Under
that choice, a decreasing κeﬀ is a decreasing κphys , and the Schwarzschild requirement fails. That
is a correct statement about the fixed-spacing model.
But the two-factor law does not require constant spacing. It requires that the product
ℓP (Φ)κphys (Φ) equal (1 + Φ)2 . Since ℓP vanishes like (1 − Φ)1/2 at the horizon, the product can
stay finite only if κphys diverges like (1 − Φ)−1/2 . A diverging κphys with a decreasing κeﬀ is
arithmetically possible; it requires a(Φ) to vanish faster than κeﬀ does. The question is whether
anything in the theory fixes a(Φ).


5.2   Where the spacing would come from

The only non-circular source of a(Φ) is the Q-region definition itself. If each Q-region is defined
to carry a fixed amount of entropy s0 , then the number of regions per unit length is the local
entropy density divided by s0 , and the spacing is
                                                      s0
                                          a(Φ) =          .                                      (8)
                                                     s(Φ)

Nothing in this relation refers to Schwarzschild. It refers only to the local entropy density of the
state, which is a property of the state family, not a fit to the metric.




                                                 8
For a thermal atmosphere outside a horizon, the Tolman relation gives the local temperature in
terms of the lapse,
                                          TH         1+Φ
                                T (Φ) = √       = TH       ,                               (9)
                                          −gtt       1−Φ
and the entropy density of a conformal field in three spatial dimensions scales as T 3 . Hence
                                 (       )                (       )
                                   1+Φ 3                     1−Φ 3
                         s(Φ) ∝              ,    a(Φ) ∝             .                       (10)
                                   1−Φ                       1+Φ
Substituting into (7) and using the required (2) gives the consistency condition
                               κeﬀ (Φ) ∝ (1 − Φ)5/2 (1 + Φ)−3/2 .                            (11)
This is the sharp form of the missing derivation. It says that the lattice-unit decay rate must
vanish like (1 − Φ)5/2 near the horizon, not merely decrease. The current benchmarks cannot
test this: they vary a global parameter (λ or h/J), so they produce one κeﬀ per uniform state,
not a radial profile κeﬀ (ρ).
Two caveats belong with (11). First, the entropy-density argument assumes a three-dimensional
thermal atmosphere, and the theory has not derived its transverse structure; in a one-dimensional
chain the exponent would differ. Second, the Tolman temperature is itself a property of the
Schwarzschild metric, so the argument establishes consistency, not derivation. It shows what
shape the missing a(Φ) must have if the mechanism is to work. It does not show that the
mechanism works.

5.3   Why this is the decisive calculation

The programme has three possible futures, and the inhomogeneous benchmark distinguishes
them.
If a state family with an entropy-derived spacing produces (11) and the resulting κphys repro-
duces the Schwarzschild coeﬀicient, then the two-factor law survives its first real test and the
programme has a derivation rather than a dictionary. That would be the first genuinely new
result in the corpus.
If the spacing is derived and the coeﬀicient still has the wrong sign, then the mechanism is dead
for that model class. The failure should be recorded in the ledger in those words, not as “open”.
If the spacing cannot be derived without reference to the Schwarzschild answer, then Φ is a
parameter and the programme is a framework. That is a legitimate thing to be, but it should
be described as one everywhere, and the theory-of-everything language should be retired.
The calculation is small enough to be done. It requires a radial state family, an entropy density,
and a decay rate, all computed without looking at the Schwarzschild target. The repository
already has the two ingredients separately; what it lacks is the radial inhomogeneous model that
combines them.


6     Repair plan
The plan is ordered by value per unit of work, and each step has an exit gate. It deliberately
does not include writing another volume.

P0: Lean hygiene (days)

Fix the eight defects in Section 4.3. Add #print axioms for every exported theorem to the CI
job, so that the claim “zero axioms” is kernel-checked rather than source-grepped. Retype or

                                                9
rename law_commutator_to_poisson. Replace the zero-valued primitives (time_derivative,
QFIM, Hessian, state_at, tangent_at, vacuum_at) with explicit witness placeholders or with
real parameters. Collapse the nineteen duplicate entropy bridges. Prefix each volume name with
the word model wherever it appears in the table of contents.
Exit gate: the source audit and the kernel audit agree, and no declaration’s name promises
more than its type.


P1: The inhomogeneous benchmark (weeks)

Specify a radial Q-region chain with four ingredients, none of which may be fitted to
Schwarzschild: a state family ρ(ρ), a local entropy density s(ρ), a spacing a(ρ) = s0 /s(ρ), and a
decay rate κeﬀ (ρ). Compute κphys = κeﬀ /a and compare with (2). Report the exponent in (11)
rather than a single number.
Exit gate: either the Schwarzschild coeﬀicient is reproduced within a stated error budget, or
the sign is wrong and the mechanism is recorded as falsified for that family.


P2: Derive the spacing (months)

Replace the entropy-density ansatz with a derivation from the Q-region definition. The question
is what fixes the number of regions per unit length when the state is not thermal. This is the
actual theory work, and it is the step that would make Φ a functional rather than a label.
Exit gate: a(Φ) is derived from a state family and its own definition, with no reference to the
metric.


P3: The continuum limit

State the limit narrowly enough to be checked: which Q-region geometry, which scaling of region
size and number, which error control. Then check whether the Schwarzschild coeﬀicient follows.
If the limit cannot be stated, that is itself the finding and should be recorded as such.


P4: One number

Register one prediction with a number and a kill criterion, in the format the repository already
uses for PRED-WZ-01, before looking at the data. A registered prediction with a number is worth
more to this programme than the rest of the corpus, because it is the only kind of statement
the corpus cannot absorb.


7   What “fundamental” would require
A theory is fundamental when its basic objects are not chosen but forced, and when its conse-
quences are computed rather than matched. Measured against that standard, the corpus has
three specific gaps.
The first is the free function. Φ is a functional of Q-region data with no construction, ℓP (Φ) is
a chosen profile with checked algebraic properties, and the action is a candidate rather than a
derivation. Two inequivalent Planck-scale laws coexist, one driven by Φ and one by information
density, and nothing relates them. A fundamental theory cannot carry two versions of the same
quantity.



                                               10
The second is the carried law. Sixteen postulates enter the formal layer as structure fields: the
Einstein equations, the cosmological constant, the Bekenstein–Hawking relation, the modular
structure, and the Maxwell bridge among them. They are honestly labelled, but they are still
postulates. A theory that assumes Einstein’s equations has not unified gravity with anything;
it has packaged the assumption in a type.
The third is the absent number. The programme has two registered predictions, both external
or conditional, neither carrying a number computed on this side. A theory of everything that
cannot produce one number before measurement is a research programme, not a theory.
None of these gaps is a defect of effort. They are the ordinary distance between a framework and
a theory, and the repository documents that distance more carefully than most. The point of
this review is that the distance is measurable, that the ratchet in theory_ledger.json already
measures it, and that the shortest path to reducing it is one calculation with a derived lattice
spacing, not another volume.


Recommendation
Spend the next block of work on P1. Do not add volumes, do not strengthen the Lean corpus
further until the physical map is settled, and do not treat the current negative result as a
refutation. Treat it as what it is: a correct statement about a homogeneous lattice, which the
two-factor law does not require. Build the inhomogeneous benchmark with a spacing derived
from the state, and let it decide.


A Independent numerical checks
The following checks were run with SymPy against the formulas in the technical and radial notes.
Values are quoted to the precision at which they were computed.

   Quantity                                  Computed                     Stated
            √
   Φ∗ = ( 5 − 1)/2                           0.6180339887                 0.618034
                                                                                 ∗
   max e2Φ (1 − Φ2 )                         2.1273055                    Φ∗ e2Φ
   f ′′ (Φ∗√
           )                                 −15.3933                     negative
         ∗
   e−Φ / Φ∗                                  0.6856225                    0.6856
   dR/dρ at Φ = M/(2ρ)                       1 − Φ2                       1 − Φ2
   gRR areal                                 ((1 + Φ)/(1 − Φ))2           same
   −gtt                                      1 − 2M/R                     same
                                                      2
   ℓP κGR                                    (1
                                             √ + Φ)                       same
    R for ℓP -only                              ρ 2 − A2                  same
   g√RR for ℓP -only                         (1 − Φ2 )2                   same
      1 − Φ2 series                          1 − A2 /(2ρ2 ) + · · ·       no 1/ρ term
    MMS at Φ = 0.9                           −5.8193                      negative
    Markov κ/κ0 at Φ = 0.9                   0.0292951                    0.0292951
    Required κ/κ0 at Φ = 0.9                 8.2816                       8.282
    Required κ/κ0 at Φ = 0.99                28.07                        28.07

          Table 5: Independent checks. Every row agrees with the source document.

The Markov table was reproduced by bisection on I1−1 with λv = 1/2; the values match the
published table to seven decimals. The entangled-chain benchmark was not independently re-
produced; its reported trend is consistent with the Markov result and its code is in the repository.



                                                11
B     Lean corpus at a glance

    File                              Scale                   Note
    OmegaAxioms.lean                  1,181 LOC, 84 theo-     C carrier; region fields
                                      rems
    OmegaProtocol.lean                926 LOC, 126 theo-      113 bridge_* restatements
                                      rems
    OmegaUnifiedFoundation.lean       336 LOC, 7 theorems     26 law_* fields
    RadialMetric.lean                 236 LOC, 14 theorems    Golden bound, chain law
    RadialDilation.lean               313 LOC, 20 theorems    Obstruction and reconciliation
    LogCorrelationMetric.lean         70 LOC, 11 theorems     Conditional metric
    ProofRegression.lean              751 LOC, 0 named the-   174 anonymous examples
                                      orems
    Vol05_GeneralRelativity.lean      250 LOC, 16 theorems    Zero-curvature instance
    Vol10_StandardModel.lean          105 LOC, 8 theorems     Real scalar, VEV = 1

              Table 6: Representative modules. The full audit covered all 77 files.




                                               12
