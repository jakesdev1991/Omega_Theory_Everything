import Lean

/-!
# Causal informational histories and observer-relative manifestation

This module formalizes a **semantic proposal** for Omega Theory, not a law of
quantum mechanics. It keeps four questions separate:

1. Is there continuity of causal/historical inheritance between two events?
2. Is an outcome-dependent signal available at a later event?
3. Can that perspective distinguish and retain the signal difference?
4. Can it produce a communicable difference from what it retained?

Causal inheritance and signal availability do not, by themselves, answer the
last two questions. Here `causalInheritance` means continuity of a historical
chain, not every physical causal influence in the universe. Signal availability
has an explicit semantic route label (for example, inherited-record access or
archive acquisition); those labels are provenance metadata, not measured
physical paths or a causal graph.

The model deliberately does not assert that a person's cognitive capacity
changes a global quantum state, causes objective collapse, or removes physical
interactions. `manifestsDifference` means only that the difference survives the
observer-indexed processing pipeline defined here. The processing maps are
abstract: this file does not decide whether a capacity is implemented by an
observer's physical state, its information-processing structure, or the
relation between that structure and a signal.
-/

namespace OmegaProtocol
namespace CausalInformation

universe u v w x y z

/-- An operational perspective: a received signal is decoded, retained as a
memory state, then mapped to an information-bearing output. `communicate` is a
capability/output map; it does not assert that a message was actually received
by another observer. -/
structure Perspective (Signal : Type u) (Decoded : Type v)
    (Memory : Type w) (Message : Type x) where
  decode : Signal → Decoded
  retain : Decoded → Memory
  communicate : Memory → Message

namespace Perspective

variable {Signal : Type u} {Decoded : Type v} {Memory : Type w}
  {Message : Type x}

/-- The perspective can resolve two signals when they produce different
immediate decoded states. -/
def distinguishes (P : Perspective Signal Decoded Memory Message)
    (left right : Signal) : Prop :=
  P.decode left ≠ P.decode right

/-- The difference survives the observer's retention map. -/
def retainsDifference (P : Perspective Signal Decoded Memory Message)
    (left right : Signal) : Prop :=
  P.retain (P.decode left) ≠ P.retain (P.decode right)

/-- The retained difference can be expressed as distinguishable outputs. This
is an operational, not necessarily linguistic, notion of communication. -/
def communicatesDifference (P : Perspective Signal Decoded Memory Message)
    (left right : Signal) : Prop :=
  P.communicate (P.retain (P.decode left)) ≠
    P.communicate (P.retain (P.decode right))

theorem retainsDifference_requires_distinction
    (P : Perspective Signal Decoded Memory Message) {left right : Signal}
    (h : P.retainsDifference left right) : P.distinguishes left right := by
  unfold retainsDifference at h
  unfold distinguishes
  intro hdecode
  apply h
  rw [hdecode]

theorem communicatesDifference_requires_retention
    (P : Perspective Signal Decoded Memory Message) {left right : Signal}
    (h : P.communicatesDifference left right) : P.retainsDifference left right := by
  unfold communicatesDifference at h
  unfold retainsDifference
  intro hretain
  exact h (congrArg P.communicate hretain)

/-- A signal difference participates in this perspective only when it is
resolved, retained, and communicable. This is the current model rule, not an
empirical theorem about every physical observer. -/
def manifestsDifference (P : Perspective Signal Decoded Memory Message)
    (left right : Signal) : Prop :=
  P.distinguishes left right ∧
    P.retainsDifference left right ∧
    P.communicatesDifference left right

/-- Two signals are equivalent for a perspective when they yield the same
decoded, retained, and communicable state. This induces observer-indexed
equivalence classes over signals. -/
def perspectiveEquivalent (P : Perspective Signal Decoded Memory Message)
    (left right : Signal) : Prop :=
  P.decode left = P.decode right ∧
    P.retain (P.decode left) = P.retain (P.decode right) ∧
    P.communicate (P.retain (P.decode left)) =
      P.communicate (P.retain (P.decode right))

theorem perspectiveEquivalent_refl
    (P : Perspective Signal Decoded Memory Message) (signal : Signal) :
    P.perspectiveEquivalent signal signal := by
  exact ⟨rfl, rfl, rfl⟩

theorem perspectiveEquivalent_symm
    (P : Perspective Signal Decoded Memory Message) {left right : Signal}
    (h : P.perspectiveEquivalent left right) :
    P.perspectiveEquivalent right left := by
  rcases h with ⟨hdecode, hretain, hcommunicate⟩
  exact ⟨hdecode.symm, hretain.symm, hcommunicate.symm⟩

theorem perspectiveEquivalent_trans
    (P : Perspective Signal Decoded Memory Message) {left middle right : Signal}
    (h₁ : P.perspectiveEquivalent left middle)
    (h₂ : P.perspectiveEquivalent middle right) :
    P.perspectiveEquivalent left right := by
  rcases h₁ with ⟨hdecode₁, hretain₁, hcommunicate₁⟩
  rcases h₂ with ⟨hdecode₂, hretain₂, hcommunicate₂⟩
  exact ⟨hdecode₁.trans hdecode₂, hretain₁.trans hretain₂,
    hcommunicate₁.trans hcommunicate₂⟩

theorem manifestsDifference_not_equivalent
    (P : Perspective Signal Decoded Memory Message) {left right : Signal}
    (h : P.manifestsDifference left right) :
    ¬ P.perspectiveEquivalent left right := by
  intro heq
  exact h.1 heq.1

/-- The user's working consciousness definition, stated as a capability over
at least one pair of signals: the system can retain and communicate an
information difference. No human-like interpretation or verbal report is
required by this definition. -/
def consciousnessCapacity (P : Perspective Signal Decoded Memory Message) : Prop :=
  ∃ left right : Signal, left ≠ right ∧
    P.retainsDifference left right ∧ P.communicatesDifference left right

theorem consciousnessCapacity_of_manifestsDifference
    (P : Perspective Signal Decoded Memory Message) {left right : Signal}
    (hne : left ≠ right) (h : P.manifestsDifference left right) :
    P.consciousnessCapacity := by
  exact ⟨left, right, hne, h.2.1, h.2.2⟩

end Perspective

/-- A causal informational history records continuity of inherited history
separately from which possible signals are available at a later event. -/
structure CausalInformationalHistory (Event : Type u) (Signal : Type v) where
  /-- A semantic provenance label for signal acquisition. The type does not
  encode a physical trajectory or guarantee a causal transmission mechanism. -/
  route : Type z
  causalInheritance : Event → Event → Prop
  signalAvailableVia : Event → Event → Signal → route → Prop

namespace CausalInformationalHistory

variable {Event : Type u} {Signal : Type v} {Decoded : Type w}
  {Memory : Type x} {Message : Type y}

/-- A signal is available when at least one semantic acquisition route supplies
it at the receiver. Different alternatives may have different route witnesses. -/
def signalAvailable (H : CausalInformationalHistory Event Signal)
    (source receiver : Event) (signal : Signal) : Prop :=
  ∃ route : H.route, H.signalAvailableVia source receiver signal route

theorem signalAvailable_of_route
    (H : CausalInformationalHistory Event Signal)
    (source receiver : Event) (signal : Signal) (route : H.route)
    (h : H.signalAvailableVia source receiver signal route) :
    H.signalAvailable source receiver signal :=
  ⟨route, h⟩

/-- Effective informational connection for a particular distinction: both
signal alternatives are available and the receiver resolves, retains, and can
communicate their difference. This definition does not require inherited
lineage; a later archive discovery can be a new acquisition. -/
def effectiveInformationConnection
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal) : Prop :=
  H.signalAvailable source receiver left ∧
    H.signalAvailable source receiver right ∧
    P.manifestsDifference left right

/-- An effective information connection carried along an inherited historical
lineage. Inheritance is an additional relation, not a substitute for
receiver-side capacity. -/
def effectiveInheritedConnection
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal) : Prop :=
  H.causalInheritance source receiver ∧
    H.effectiveInformationConnection P source receiver left right

theorem effectiveConnection_requires_signalAvailability
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal)
    (h : H.effectiveInformationConnection P source receiver left right) :
    H.signalAvailable source receiver left ∧
      H.signalAvailable source receiver right := by
  exact ⟨h.1, h.2.1⟩

/-- An effective distinction carries explicit route witnesses for both
signal alternatives, though those routes need not be the same. -/
theorem effectiveConnection_has_route_witnesses
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal)
    (h : H.effectiveInformationConnection P source receiver left right) :
    ∃ leftRoute rightRoute : H.route,
      H.signalAvailableVia source receiver left leftRoute ∧
      H.signalAvailableVia source receiver right rightRoute ∧
      P.manifestsDifference left right := by
  change (∃ leftRoute : H.route,
      H.signalAvailableVia source receiver left leftRoute) ∧
    (∃ rightRoute : H.route,
      H.signalAvailableVia source receiver right rightRoute) ∧
    P.manifestsDifference left right at h
  rcases h with ⟨⟨leftRoute, hleft⟩, ⟨rightRoute, hright⟩, hmanifest⟩
  exact ⟨leftRoute, rightRoute, hleft, hright, hmanifest⟩

theorem effectiveConnection_requires_perspectiveCapacity
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal)
    (h : H.effectiveInformationConnection P source receiver left right) :
    P.manifestsDifference left right :=
  h.2.2

theorem effectiveInheritedConnection_requires_inheritance
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal)
    (h : H.effectiveInheritedConnection P source receiver left right) :
    H.causalInheritance source receiver :=
  h.1

theorem effectiveInheritedConnection_requires_effectiveInformation
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal)
    (h : H.effectiveInheritedConnection P source receiver left right) :
    H.effectiveInformationConnection P source receiver left right :=
  h.2

theorem noEffectiveConnection_of_noManifestedDifference
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal)
    (h : ¬ P.manifestsDifference left right) :
    ¬ H.effectiveInformationConnection P source receiver left right := by
  intro heffective
  exact h (H.effectiveConnection_requires_perspectiveCapacity
    P source receiver left right heffective)

theorem noEffectiveInheritedConnection_of_noManifestedDifference
    (H : CausalInformationalHistory Event Signal)
    (P : Perspective Signal Decoded Memory Message)
    (source receiver : Event) (left right : Signal)
    (h : ¬ P.manifestsDifference left right) :
    ¬ H.effectiveInheritedConnection P source receiver left right := by
  intro heffective
  exact noEffectiveConnection_of_noManifestedDifference H P source receiver left right h
    heffective.2

end CausalInformationalHistory

/-! ## Grandfather/descendant and later-acquisition toy cases

The two quantum-outcome records are available at both the descendant's and an
alien researcher's event. Only the descendant has inherited lineage from the
grandfather in this example. The history assigns semantic route labels:
inherited-record access for the descendant and archive access for the alien.
These tags distinguish the toy cases but do not encode a transmission path or
physical archive. The grandfather's decoder retains and communicates the
outcome distinction; the limited descendant decoder maps both outcomes to the
same unresolved state. The alien can distinguish its archived record. A
separate ordinary record remains distinguishable to the descendant. Thus this
is a difference-specific semantic model, not a claim that the descendant has
no consciousness or that no physical effect occurs.
-/

inductive ExampleEvent where
  | grandfatherExperiment
  | descendantPerspective
  | alienDiscovery
  deriving DecidableEq, Repr

inductive ExampleSignal where
  | quantumOutcomeZero
  | quantumOutcomeOne
  | ordinaryRecord
  deriving DecidableEq, Repr

inductive ExampleCode where
  | outcomeZero
  | outcomeOne
  | unresolvedOutcome
  | ordinaryRecord
  deriving DecidableEq, Repr

/-- Provenance labels for this semantic example. These are not physical paths. -/
inductive ExampleAcquisitionRoute where
  | inheritedRecord
  | archiveAccess
  deriving DecidableEq, Repr

/-- A perspective that resolves, retains, and communicates the experiment's
outcome distinction. -/
def grandfatherPerspective : Perspective ExampleSignal ExampleCode ExampleCode ExampleCode where
  decode := fun signal =>
    match signal with
    | .quantumOutcomeZero => .outcomeZero
    | .quantumOutcomeOne => .outcomeOne
    | .ordinaryRecord => .ordinaryRecord
  retain := id
  communicate := id

/-- A limited perspective that maps the two subtle outcome records to the same
internal state, but can still process an unrelated ordinary record. -/
def limitedDescendantPerspective : Perspective ExampleSignal ExampleCode ExampleCode ExampleCode where
  decode := fun signal =>
    match signal with
    | .quantumOutcomeZero => .unresolvedOutcome
    | .quantumOutcomeOne => .unresolvedOutcome
    | .ordinaryRecord => .ordinaryRecord
  retain := id
  communicate := id

/-- A perspective that decodes the subtle outcome distinction but loses it
when writing to memory. This makes decoding failure and retention failure
separate cases. -/
def retentionLossPerspective :
    Perspective ExampleSignal ExampleCode ExampleCode ExampleCode where
  decode := fun signal =>
    match signal with
    | .quantumOutcomeZero => .outcomeZero
    | .quantumOutcomeOne => .outcomeOne
    | .ordinaryRecord => .ordinaryRecord
  retain := fun decoded =>
    match decoded with
    | .outcomeZero => .unresolvedOutcome
    | .outcomeOne => .unresolvedOutcome
    | .unresolvedOutcome => .unresolvedOutcome
    | .ordinaryRecord => .ordinaryRecord
  communicate := id

/-- A perspective that decodes and retains the subtle outcome distinction,
but whose communication channel maps both memories to the same output. -/
def communicationLossPerspective :
    Perspective ExampleSignal ExampleCode ExampleCode ExampleCode where
  decode := fun signal =>
    match signal with
    | .quantumOutcomeZero => .outcomeZero
    | .quantumOutcomeOne => .outcomeOne
    | .ordinaryRecord => .ordinaryRecord
  retain := id
  communicate := fun memory =>
    match memory with
    | .outcomeZero => .unresolvedOutcome
    | .outcomeOne => .unresolvedOutcome
    | .unresolvedOutcome => .unresolvedOutcome
    | .ordinaryRecord => .ordinaryRecord

/-- An alien researcher who encounters an archive and can resolve its recorded
outcome. This does not mean the alien has inherited the grandfather's
perspective. -/
def alienPerspective : Perspective ExampleSignal ExampleCode ExampleCode ExampleCode :=
  grandfatherPerspective

/-- The history carries inherited lineage only to the descendant. Both outcome
records are available to the descendant and to the alien, by distinct routes. -/
def grandfatherDescendantHistory :
    CausalInformationalHistory ExampleEvent ExampleSignal where
  route := ExampleAcquisitionRoute
  causalInheritance := fun source receiver =>
    source = .grandfatherExperiment ∧ receiver = .descendantPerspective
  signalAvailableVia := fun source receiver _ route =>
    match route with
    | .inheritedRecord =>
        source = .grandfatherExperiment ∧ receiver = .descendantPerspective
    | .archiveAccess =>
        source = .grandfatherExperiment ∧ receiver = .alienDiscovery

namespace Example

theorem grandfather_inherits_causally_to_descendant :
    grandfatherDescendantHistory.causalInheritance
      .grandfatherExperiment .descendantPerspective := by
  exact ⟨rfl, rfl⟩

theorem descendant_outcome_records_via_inherited_route :
    grandfatherDescendantHistory.signalAvailableVia
        .grandfatherExperiment .descendantPerspective .quantumOutcomeZero
        .inheritedRecord ∧
    grandfatherDescendantHistory.signalAvailableVia
        .grandfatherExperiment .descendantPerspective .quantumOutcomeOne
        .inheritedRecord := by
  exact ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩⟩

theorem alien_outcome_records_via_archive_route :
    grandfatherDescendantHistory.signalAvailableVia
        .grandfatherExperiment .alienDiscovery .quantumOutcomeZero
        .archiveAccess ∧
    grandfatherDescendantHistory.signalAvailableVia
        .grandfatherExperiment .alienDiscovery .quantumOutcomeOne
        .archiveAccess := by
  exact ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩⟩

theorem descendant_has_both_outcome_records_available :
    grandfatherDescendantHistory.signalAvailable
      .grandfatherExperiment .descendantPerspective .quantumOutcomeZero ∧
    grandfatherDescendantHistory.signalAvailable
      .grandfatherExperiment .descendantPerspective .quantumOutcomeOne := by
  exact ⟨⟨.inheritedRecord, descendant_outcome_records_via_inherited_route.1⟩,
    ⟨.inheritedRecord, descendant_outcome_records_via_inherited_route.2⟩⟩

theorem grandfather_manifests_outcome_difference :
    grandfatherPerspective.manifestsDifference
      .quantumOutcomeZero .quantumOutcomeOne := by
  simp [Perspective.manifestsDifference, Perspective.distinguishes,
    Perspective.retainsDifference, Perspective.communicatesDifference,
    grandfatherPerspective]

theorem descendant_cannot_distinguish_outcomes :
    ¬ limitedDescendantPerspective.distinguishes
      .quantumOutcomeZero .quantumOutcomeOne := by
  simp [Perspective.distinguishes, limitedDescendantPerspective]

theorem descendant_cannot_communicate_outcome_difference :
    ¬ limitedDescendantPerspective.communicatesDifference
      .quantumOutcomeZero .quantumOutcomeOne := by
  simp [Perspective.communicatesDifference, limitedDescendantPerspective]

theorem decoding_does_not_guarantee_retention :
    retentionLossPerspective.distinguishes
        .quantumOutcomeZero .quantumOutcomeOne ∧
    ¬ retentionLossPerspective.retainsDifference
        .quantumOutcomeZero .quantumOutcomeOne ∧
    ¬ retentionLossPerspective.manifestsDifference
        .quantumOutcomeZero .quantumOutcomeOne := by
  simp [Perspective.distinguishes, Perspective.retainsDifference,
    Perspective.manifestsDifference, Perspective.communicatesDifference,
    retentionLossPerspective]

theorem retention_does_not_guarantee_communication :
    communicationLossPerspective.distinguishes
        .quantumOutcomeZero .quantumOutcomeOne ∧
    communicationLossPerspective.retainsDifference
        .quantumOutcomeZero .quantumOutcomeOne ∧
    ¬ communicationLossPerspective.communicatesDifference
        .quantumOutcomeZero .quantumOutcomeOne ∧
    ¬ communicationLossPerspective.manifestsDifference
        .quantumOutcomeZero .quantumOutcomeOne := by
  simp [Perspective.distinguishes, Perspective.retainsDifference,
    Perspective.manifestsDifference, Perspective.communicatesDifference,
    communicationLossPerspective]

theorem descendant_equates_outcomes_in_his_perspective :
    limitedDescendantPerspective.perspectiveEquivalent
      .quantumOutcomeZero .quantumOutcomeOne := by
  exact ⟨rfl, rfl, rfl⟩

theorem descendant_has_no_manifested_outcome_difference :
    ¬ limitedDescendantPerspective.manifestsDifference
      .quantumOutcomeZero .quantumOutcomeOne := by
  intro h
  exact descendant_cannot_distinguish_outcomes h.1

theorem descendant_can_still_manifest_an_ordinary_difference :
    limitedDescendantPerspective.manifestsDifference
      .quantumOutcomeZero .ordinaryRecord := by
  simp [Perspective.manifestsDifference, Perspective.distinguishes,
    Perspective.retainsDifference, Perspective.communicatesDifference,
    limitedDescendantPerspective]

theorem descendant_still_has_information_capacity :
    limitedDescendantPerspective.consciousnessCapacity := by
  exact Perspective.consciousnessCapacity_of_manifestsDifference
    limitedDescendantPerspective
    (left := .quantumOutcomeZero) (right := .ordinaryRecord) (by decide)
    descendant_can_still_manifest_an_ordinary_difference

theorem descendant_has_causal_inheritance_without_effective_outcome_connection :
    grandfatherDescendantHistory.causalInheritance
      .grandfatherExperiment .descendantPerspective ∧
    grandfatherDescendantHistory.signalAvailable
      .grandfatherExperiment .descendantPerspective .quantumOutcomeZero ∧
    grandfatherDescendantHistory.signalAvailable
      .grandfatherExperiment .descendantPerspective .quantumOutcomeOne ∧
    ¬ grandfatherDescendantHistory.effectiveInformationConnection
      limitedDescendantPerspective .grandfatherExperiment .descendantPerspective
      .quantumOutcomeZero .quantumOutcomeOne := by
  refine ⟨grandfather_inherits_causally_to_descendant,
    descendant_has_both_outcome_records_available.1,
    descendant_has_both_outcome_records_available.2, ?_⟩
  exact CausalInformationalHistory.noEffectiveConnection_of_noManifestedDifference
    grandfatherDescendantHistory limitedDescendantPerspective
    .grandfatherExperiment .descendantPerspective
    .quantumOutcomeZero .quantumOutcomeOne
    descendant_has_no_manifested_outcome_difference

theorem alien_has_records_without_inherited_lineage :
    ¬ grandfatherDescendantHistory.causalInheritance
        .grandfatherExperiment .alienDiscovery ∧
    grandfatherDescendantHistory.signalAvailable
        .grandfatherExperiment .alienDiscovery .quantumOutcomeZero ∧
    grandfatherDescendantHistory.signalAvailable
        .grandfatherExperiment .alienDiscovery .quantumOutcomeOne ∧
    grandfatherDescendantHistory.effectiveInformationConnection alienPerspective
        .grandfatherExperiment .alienDiscovery
        .quantumOutcomeZero .quantumOutcomeOne := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [grandfatherDescendantHistory]
  · exact ⟨.archiveAccess, alien_outcome_records_via_archive_route.1⟩
  · exact ⟨.archiveAccess, alien_outcome_records_via_archive_route.2⟩
  · exact ⟨⟨.archiveAccess, alien_outcome_records_via_archive_route.1⟩,
      ⟨.archiveAccess, alien_outcome_records_via_archive_route.2⟩,
      grandfather_manifests_outcome_difference⟩

end Example

end CausalInformation
end OmegaProtocol
