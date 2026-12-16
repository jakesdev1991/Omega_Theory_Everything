# Causal Informational History and Perspective-Relative Reality

**Status:** foundational semantic proposal and Lean toy model; not an established
physical law. **Last updated:** 2026-12-16.

This note records the current correction to Omega Theory's treatment of
observers, inherited history, and measurement. It is intentionally narrower
than a solution to the quantum measurement problem. Its job is to define which
information differences are available to a perspective and to prevent causal
ancestry, signal propagation, and observer-side uptake from being treated as
synonyms.

## 1. Working consciousness definition

The current working definition is:

> **Consciousness is the ability to retain and communicate information.**

“Communicate” is not restricted to language or deliberate speech. An
information-bearing physical state can communicate a difference when it can
produce a recoverable output for another system. Interpretation and
self-reflection are not prerequisites in this definition. The rock example is
therefore a useful limit case: erosion leaves a retained structural record,
and that structure can communicate the record to a reader capable of
recovering it.

This is a proposed definition, not a settled scientific measurement of
consciousness. Capabilities are signal- and task-specific: an observer may fail
to resolve one subtle distinction while retaining and communicating other
information. The descendant example must not be read as a claim that the
descendant has no consciousness in general.

## 2. Four relations that must stay separate

For source event `e`, receiving event `f`, and two possible signals `s₀`, `s₁`,
keep these questions distinct:

1. **Causal inheritance / historical continuity** — does `f` belong to a
   continuing inherited history from `e`? This is a lineage relation, not a
   synonym for every physical causal influence in the universe.
2. **Signal availability and provenance** — are records for the alternatives
   `s₀` and `s₁` accessible to `f`, and what semantic route label supplies each
   record? The Lean toy structure requires a route witness for each available
   signal. Its labels (such as inherited-record access or archive access) are
   bookkeeping tags only: they do not encode a physical path, transmission
   dynamics, or a causal graph.
3. **Perspective processing** — can the receiving perspective distinguish the
   alternatives, retain the distinction, and produce a communicable output
   that preserves it?
4. **Perspective manifestation** — does the distinction survive that
   observer-indexed processing pipeline? In this proposal, it is this
   perspective-specific manifestation, not ancestry alone, that makes the
   difference part of the receiver's informational reality.

These relations allow both important cases: a descendant may inherit a history
without manifesting one of its subtle distinctions; an alien may lack inherited
lineage yet acquire a record later and make its distinction effective in a new
informational history.

## 3. Minimal operational model

Represent a perspective by three maps:

\[
P=(D_P,R_P,C_P),
\]

where `D` decodes an available signal into an internal state, `R` retains that
state, and `C` maps the retained state to an information-bearing output. For a
signal pair, the proposed full manifestation condition is

\[
D_P(s_0)\ne D_P(s_1),\qquad
R_P(D_P(s_0))\ne R_P(D_P(s_1)),\qquad
C_P(R_P(D_P(s_0)))\ne C_P(R_P(D_P(s_1))).
\]

The first inequality captures discrimination; the second captures retention;
the third captures communicability. The current Lean interface calls their
conjunction `Perspective.manifestsDifference`. The stages are modeled
separately: `decoding_does_not_guarantee_retention` has distinct decoded states
that are merged by memory, while `retention_does_not_guarantee_communication`
retains distinct states that the output map merges. `perspectiveEquivalent`
says the two signals produce equal decoded, retained, and communicable states
for that perspective. It is an observer-indexed equivalence relation over
signal records, not a claim that the underlying global physical states are
identical.

`CausalInformationalHistory` keeps the lineage relation separate from
`signalAvailable`, which existentially requires a `signalAvailableVia` witness.
The two alternatives may have distinct route labels. The example uses
`inheritedRecord` for the descendant and `archiveAccess` for the alien; these
are semantic provenance tags only, not modeled transmission histories.
`effectiveInformationConnection` requires both alternatives to be available
and the receiver to manifest their difference. An
`effectiveInheritedConnection` additionally requires causal/historical
inheritance. These are definitions in an abstract model, not experimentally
validated laws.

### Descendant case

The Lean example has a grandfather experiment, a descendant perspective, and
two possible outcome records. It stipulates that:

- the descendant event is in the grandfather's inherited lineage;
- both outcome records have an `inheritedRecord` availability witness at the
  descendant event;
- the descendant's decoder maps both subtle outcomes to the same unresolved
  state, so the distinction is neither retained nor communicable;
- a separate ordinary record remains distinguishable to the descendant.

The formal result is therefore: causal inheritance and the stipulated
semantic signal availability hold, but there is no effective outcome
connection in the limited descendant perspective. This is the intended
correction—not merely “the descendant has not learned the outcome yet.” It is
also not a theorem that no physical interaction or bodily consequence can
occur.

### Alien/archive case

The toy history separately stipulates no inherited lineage from the original
event to an alien researcher's acquisition event, while an `archiveAccess`
route label supplies the record there. A perspective that decodes, retains,
and communicates the outcome can form a new effective information connection.
The alien's later acquisition is a new semantic acquisition event, not
retroactive inheritance of the grandfather's perspective; the Lean model does
not construct a physical archive or its transmission dynamics.

## 4. What this does *not* claim about quantum mechanics

The Lean model contains no Hilbert-space measurement instrument, Born-rule
calculation, unitary interaction, decoherence derivation, objective-collapse
dynamics, or no-signalling theorem. It does not show that cognitive ability
changes a global quantum state, prevents decoherence, or reverses a collapse.
A physical record may affect a body or environment without being understood or
reported. Whether that counts as an effect on an observer's *perspective*
requires the operational definition above; whether it counts as an effect on
the global physical state is a separate question.

Accordingly, the grandfather/descendant result is an internal semantic model
result only. It must not be advertised as an established interpretation or
prediction of quantum mechanics. A physical version would have to specify the
measurement interaction and record, define capabilities from measurable
physical variables, preserve standard quantum predictions and no-signalling
where required, and state what experiment could distinguish the proposal.

## 5. Relationship to COD / RCOD and existing proofs

This specification does **not** define RCOD as `1 − COD`, and it does not
relabel existing Q-region formulas as causal-history measures. In particular:

- `OmegaAxioms.chainOverlapDensity` is the model's entropy-normalized pair
  mutual-information scalar;
- `OmegaAxioms.reverseFlux` is the model's entropy-normalized information
  deficit;
- `DynamicCODScale` uses the existing Q-region pair scalar `Φ` as input to a
  chosen Planck-scale profile;
- none of these quantities currently represents inherited lineage, a
  perspective's ability to resolve/retain/communicate a record, or the new
  effective-information relation.

A COD/RCOD reconstruction needs an explicit operational quantity with domain,
range, directionality, provenance, and a test against the descendant and
archive cases. Until then, the existing formulas remain separate model
quantities.

### Lean anchors

- `lean_proofs/CausalInformationalHistory.lean` — the abstract maps, observer-
  indexed equivalence, capability predicate, inherited/effective relations,
  explicit semantic route witnesses, and the grandfather/descendant and
  alien/archive toy results.
- `lean_proofs/Vol23_MeasurementProblem.lean` — re-exports the two observer-
  acquisition examples while keeping them separate from qubit dephasing.
- `lean_proofs/Vol27_Consciousness.lean` — exposes retention/communication
  capacity and keeps the IIT-style integrated-information example separate.
- `lean_proofs/OmegaProtocol.lean` — cross-module capability wrapper; the
  former consciousness↔reference-frame label has been removed because the old
  statement did not establish that relation.

All results are conditional on the definitions in the toy model. Kernel
verification of the Lean statements does not validate those definitions as a
physical account.

## 6. Six-layer research architecture

The update adds a foundational information/history layer; it does not permit a
later layer to be silently assumed by an earlier one:

1. **Information:** signals, recoverability, retention, communication, and
   provenance.
2. **Causal informational histories:** event ordering/lineage and the routes
   by which records become available.
3. **Perspectives:** observer-specific decoding, retention, output, and
   equivalence classes of signals.
4. **Quantum structure:** states, measurement instruments, correlations, and
   any eventual COD/RCOD definition.
5. **Emergent geometry and time:** must be derived from the preceding
   information structure; may not import the metric/lapse it is meant to
   produce.
6. **Observable physics:** predictions, uncertainty, calibration, and
   comparison with measurements.

The current Lean module only sketches Layers 1–3. Layers 4–6 are not supplied
by the descendant toy result.

## 7. Open formal and empirical questions

1. What physically measurable structure instantiates `decode`, `retain`, and
   `communicate` for a specified observer and signal pair?
2. Is actual communication required for a distinction to enter the receiver's
   own perspective, or only for its onward propagation? The current definition
   uses the stronger conjunctive gate; this should remain an explicit model
   choice until tested.
3. How should physical route provenance, channel noise, finite resolution,
   memory loss, uncertainty, and imperfect recovery be represented? The current
   route tags are not transmission channels, and a Boolean “same/different” toy
   is not a quantitative RCOD measure.
4. How does the perspective-indexed equivalence relation interact with quantum
   measurement, decoherence, and histories that later exchange records, without
   contradictions or signalling?
5. Does the framework predict any outcome beyond standard quantum mechanics,
   or does it provide only an operational vocabulary for observer-relative
   descriptions?
6. Can the same non-circular information construction later yield a Q-region
   spacing and metric without importing a gravitational lapse or coordinate
   convention?

The next scientific milestone is a measured, finite-resolution receiver model
with a physical signal channel and a preregistered discriminator—not an
assertion that a formal observer model has solved collapse.
