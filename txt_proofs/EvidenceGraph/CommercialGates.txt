import Mathlib

import EvidenceGraph.Types

/-!
# Capability gate soundness

Each capability has its own proof obligations and cannot inherit readiness
from another capability. The gate only consumes other results; it never
manufactures evidence or upgrades confidence. These are rule-level checks,
not a commercial claim or a proof of external truth.

In addition to the generic obligation kernel below, this module carries a
production-shaped decision model for the eight capabilities actually reported
by `commercial/evidence_graph.py`. The finite gate vectors are regression
witnesses for the implemented decision table, not a proof that Python is
correct on all inputs.
-/

namespace EvidenceGraph.CommercialGates

/-- Evidence obligations consumed by the gate. -/
structure Obligations where
  assessed : Bool
  provenancePreserved : Bool
  independentOriginsIdentified : Bool
  relationshipsPermitted : Bool
  falsePositiveControlsEvaluated : Bool
  artifactDenominatorsMeasured : Bool
  humanReviewComplete : Bool
  appendOnlyRosterVerified : Bool
  redistributionApproved : Bool
  limitationsDocumented : Bool
  manualReviewPending : Bool
  deriving DecidableEq, Repr

/-- Capability-specific obligations, kept separate by construction. -/
def requiredObligations (cap : Capability) : List (Obligations → Bool) :=
  match cap with
  | .evidenceAggregation =>
      [fun o => o.assessed, fun o => o.provenancePreserved]
  | .crossSourceIntelligence =>
      [fun o => o.assessed, fun o => o.independentOriginsIdentified]
  | .caseReconstruction =>
      [fun o => o.assessed, fun o => o.relationshipsPermitted]
  | .entityAttribution =>
      [fun o => o.assessed, fun o => o.falsePositiveControlsEvaluated]
  | .artifactBackedReporting =>
      [fun o => o.assessed, fun o => o.artifactDenominatorsMeasured]
  | .litigationSupportEvidence =>
      [fun o => o.assessed, fun o => o.humanReviewComplete,
        fun o => o.provenancePreserved]
  | .rosterMonitoring =>
      [fun o => o.assessed, fun o => o.appendOnlyRosterVerified]
  | .publicCommercialDelivery =>
      [fun o => o.assessed, fun o => o.redistributionApproved]

/-- All obligations for one capability must hold at once. -/
def allRequired (cap : Capability) (o : Obligations) : Bool :=
  (requiredObligations cap).all (fun p => p o)

/-- Fail-closed status assignment: unassessed first, then unmet obligations,
then manual review, then documented limitations, and only then READY. -/
def gateStatus (cap : Capability) (o : Obligations) : GateStatus :=
  if !o.assessed then .notAssessed
  else if !allRequired cap o then .notReady
  else if o.manualReviewPending then .manualReviewRequired
  else if o.limitationsDocumented then .readyWithLimitations
  else .ready

/-- READY is impossible unless every capability-specific obligation holds. -/
theorem ready_requires_all_capability_obligations (cap : Capability)
    (o : Obligations) (h : gateStatus cap o = .ready) : allRequired cap o = true := by
  unfold gateStatus at h
  by_cases ha : o.assessed = true
  · simp [ha] at h
    by_cases hr : allRequired cap o = true
    · exact hr
    · simp [hr] at h
  · simp [ha] at h

/-- Pending manual review cannot produce READY for any capability. -/
theorem manual_review_blocks_ready (cap : Capability) (o : Obligations)
    (h : o.manualReviewPending = true) : gateStatus cap o ≠ .ready := by
  intro hready
  unfold gateStatus at hready
  by_cases ha : o.assessed = true
  · by_cases hr : allRequired cap o = true <;> simp [ha, h, hr] at hready
  · simp [ha] at hready

/-- READY_WITH_LIMITATIONS still requires all capability obligations. -/
theorem limitations_ready_requires_all_capability_obligations (cap : Capability)
    (o : Obligations) (h : gateStatus cap o = .readyWithLimitations) :
    allRequired cap o = true := by
  unfold gateStatus at h
  by_cases ha : o.assessed = true
  · simp [ha] at h
    by_cases hr : allRequired cap o = true
    · exact hr
    · simp [hr] at h
  · simp [ha] at h

/-!
## Production-shaped gate decisions

The fields below mirror the inputs consumed by production `compute_gates`.
Numerators and denominators stay separate so zero denominators cannot be
silently reported as full coverage.
-/

/-- One production-shaped evidence snapshot for the eight capability gates. -/
structure GateEvidence where
  -- evidence aggregation
  rowsPreserved : Bool
  identityConflictCount : Nat
  -- cross-source intelligence
  validatedCategoryCount : Nat
  validatedIndependentOriginCount : Nat
  -- case reconstruction
  validClusterCount : Nat
  invalidClusterCount : Nat
  invalidRelationshipCount : Nat
  validatedCrossSourceLinkCount : Nat
  -- entity attribution
  evaluationAssessed : Bool
  entitySeparationPass : Bool
  falsePositiveCount : Nat
  manuallyAuditedCaseCount : Nat
  distinctEvidencedSecondReviews : Nat
  realPrecisionRecallAvailable : Bool
  resolvableDenominator : Nat
  -- artifact-backed reporting, as exact numerator/denominator pairs
  artifactRecordNumerator : Nat
  artifactRecordDenominator : Nat
  artifactCaseNumerator : Nat
  artifactCaseDenominator : Nat
  -- fixed capability obligations
  humanReviewComplete : Bool
  appendOnlyRosterVerified : Bool
  redistributionApproved : Bool
  deriving DecidableEq, Repr

/-- Full coverage requires a positive denominator and an exact match. -/
def fullCoverage (numerator denominator : Nat) : Bool :=
  denominator != 0 && numerator == denominator

/-- Cross-source readiness needs two validated categories and two validated
independent origins, never repeated derived or aggregated sources. -/
def crossSourceEvidenceSufficient (e : GateEvidence) : Bool :=
  decide (2 <= e.validatedCategoryCount && 2 <= e.validatedIndependentOriginCount)

/-- Case reconstruction needs at least one valid cluster and no invalid
cluster or identity conflict. -/
def caseClustersValid (e : GateEvidence) : Bool :=
  decide (0 < e.validClusterCount && e.invalidClusterCount == 0 &&
    e.identityConflictCount == 0)

/-- Every relationship must be permitted by the rule whitelist. -/
def relationshipsValid (e : GateEvidence) : Bool :=
  e.invalidRelationshipCount == 0

/-- Entity attribution obligations, including evidenced independent review and
a nonzero resolvable denominator for real precision/recall. -/
def entityAttributionObligationsMet (e : GateEvidence) : Bool :=
  e.evaluationAssessed && e.entitySeparationPass &&
    e.falsePositiveCount == 0 &&
    decide (25 <= e.manuallyAuditedCaseCount) &&
    decide (10 <= e.distinctEvidencedSecondReviews) &&
    e.realPrecisionRecallAvailable &&
    decide (0 < e.resolvableDenominator)

/-- The production decision table, one status per capability. -/
def productionGateStatus (cap : Capability) (e : GateEvidence) : GateStatus :=
  match cap with
  | .evidenceAggregation =>
      if e.rowsPreserved && e.identityConflictCount == 0 then .ready else .notReady
  | .crossSourceIntelligence =>
      if crossSourceEvidenceSufficient e then .readyWithLimitations else .notReady
  | .caseReconstruction =>
      if !caseClustersValid e || !relationshipsValid e then .notReady
      else if decide (0 < e.validatedCrossSourceLinkCount) then .readyWithLimitations
      else .manualReviewRequired
  | .entityAttribution =>
      if entityAttributionObligationsMet e then .readyWithLimitations else .manualReviewRequired
  | .artifactBackedReporting =>
      if fullCoverage e.artifactRecordNumerator e.artifactRecordDenominator &&
          fullCoverage e.artifactCaseNumerator e.artifactCaseDenominator then .ready
      else .readyWithLimitations
  | .litigationSupportEvidence => .manualReviewRequired
  | .rosterMonitoring => .notAssessed
  | .publicCommercialDelivery => .manualReviewRequired

/-- Stable production capability names. -/
def capabilityCode : Capability → String
  | .evidenceAggregation => "Evidence aggregation"
  | .crossSourceIntelligence => "Cross-source intelligence"
  | .caseReconstruction => "Case reconstruction"
  | .entityAttribution => "Entity attribution"
  | .artifactBackedReporting => "Artifact-backed reporting"
  | .litigationSupportEvidence => "Litigation-support evidence"
  | .rosterMonitoring => "Roster monitoring"
  | .publicCommercialDelivery => "Public commercial delivery"

/-- Stable production gate status codes. -/
def gateStatusCode : GateStatus → String
  | .ready => "READY"
  | .readyWithLimitations => "READY_WITH_LIMITATIONS"
  | .manualReviewRequired => "MANUAL_REVIEW_REQUIRED"
  | .notReady => "NOT_READY"
  | .notAssessed => "NOT_ASSESSED"

/-- The statuses a capability is allowed to emit. A capability never borrows a
higher status from a different capability's evidence. -/
def capabilityAllowedStatuses (cap : Capability) : List GateStatus :=
  match cap with
  | .evidenceAggregation => [.ready, .notReady]
  | .crossSourceIntelligence => [.readyWithLimitations, .notReady]
  | .caseReconstruction => [.readyWithLimitations, .manualReviewRequired, .notReady]
  | .entityAttribution => [.readyWithLimitations, .manualReviewRequired]
  | .artifactBackedReporting => [.ready, .readyWithLimitations]
  | .litigationSupportEvidence => [.manualReviewRequired]
  | .rosterMonitoring => [.notAssessed]
  | .publicCommercialDelivery => [.manualReviewRequired]

/-- Per-capability ceiling as a proposition over the emitted status. -/
def statusWithinCapabilityCeiling (cap : Capability) (s : GateStatus) : Prop :=
  match cap, s with
  | .evidenceAggregation, .ready => True
  | .evidenceAggregation, .notReady => True
  | .crossSourceIntelligence, .readyWithLimitations => True
  | .crossSourceIntelligence, .notReady => True
  | .caseReconstruction, .readyWithLimitations => True
  | .caseReconstruction, .manualReviewRequired => True
  | .caseReconstruction, .notReady => True
  | .entityAttribution, .readyWithLimitations => True
  | .entityAttribution, .manualReviewRequired => True
  | .artifactBackedReporting, .ready => True
  | .artifactBackedReporting, .readyWithLimitations => True
  | .litigationSupportEvidence, .manualReviewRequired => True
  | .rosterMonitoring, .notAssessed => True
  | .publicCommercialDelivery, .manualReviewRequired => True
  | _, _ => False

/-- Production gate decisions respect their capability-specific ceiling. -/
theorem production_gate_respects_capability_ceiling (cap : Capability) (e : GateEvidence) :
    statusWithinCapabilityCeiling cap (productionGateStatus cap e) := by
  cases cap <;> simp only [productionGateStatus] <;> try (repeat' split) <;>
    simp [statusWithinCapabilityCeiling]

/-- Evidence aggregation is READY exactly for row preservation with zero
identity conflicts. -/
theorem evidence_aggregation_status_iff (e : GateEvidence) :
    productionGateStatus .evidenceAggregation e = .ready ↔
      e.rowsPreserved = true ∧ e.identityConflictCount = 0 := by
  simp [productionGateStatus]

/-- Cross-source readiness requires both validated categories and validated
independent origins. -/
theorem cross_source_requires_validated_categories_and_origins (e : GateEvidence)
    (h : productionGateStatus .crossSourceIntelligence e = .readyWithLimitations) :
    2 <= e.validatedCategoryCount ∧ 2 <= e.validatedIndependentOriginCount := by
  have h' : 2 <= e.validatedCategoryCount ∧ 1 < e.validatedIndependentOriginCount := by
    simpa [productionGateStatus, crossSourceEvidenceSufficient] using h
  exact ⟨h'.1, by omega⟩

/-- Valid clusters with no validated cross-source link require manual review. -/
theorem case_reconstruction_zero_links_manual_review (e : GateEvidence)
    (hc : caseClustersValid e = true) (hr : relationshipsValid e = true)
    (hz : e.validatedCrossSourceLinkCount = 0) :
    productionGateStatus .caseReconstruction e = .manualReviewRequired := by
  simp [productionGateStatus, hc, hr, hz]

/-- An invalid relationship blocks a qualified case-reconstruction gate. -/
theorem case_reconstruction_invalid_relationship_not_ready (e : GateEvidence)
    (hr : relationshipsValid e = false) :
    productionGateStatus .caseReconstruction e ≠ .readyWithLimitations := by
  simp [productionGateStatus, hr]

/-- Entity attribution is qualified exactly when all of its strict
obligations hold. -/
theorem entity_attribution_ready_iff (e : GateEvidence) :
    productionGateStatus .entityAttribution e = .readyWithLimitations ↔
      entityAttributionObligationsMet e = true := by
  simp [productionGateStatus]

/-- Full coverage cannot be claimed with a zero denominator. -/
theorem full_coverage_requires_positive_denominator {n d : Nat}
    (h : fullCoverage n d = true) : 0 < d := by
  simp [fullCoverage] at h
  omega

/-- Artifact-backed reporting is READY only for full record and case coverage. -/
theorem artifact_reporting_ready_requires_full_coverage (e : GateEvidence)
    (h : productionGateStatus .artifactBackedReporting e = .ready) :
    fullCoverage e.artifactRecordNumerator e.artifactRecordDenominator = true ∧
      fullCoverage e.artifactCaseNumerator e.artifactCaseDenominator = true := by
  by_cases hr : fullCoverage e.artifactRecordNumerator e.artifactRecordDenominator = true
  · by_cases hc : fullCoverage e.artifactCaseNumerator e.artifactCaseDenominator = true
    · exact ⟨hr, hc⟩
    · simp [productionGateStatus, hr, hc] at h
  · simp [productionGateStatus, hr] at h

/-- Litigation support always remains a human-review gate. -/
theorem litigation_gate_always_manual_review (e : GateEvidence) :
    productionGateStatus .litigationSupportEvidence e = .manualReviewRequired := rfl

/-- Roster monitoring is never assessed by this module. -/
theorem roster_gate_always_not_assessed (e : GateEvidence) :
    productionGateStatus .rosterMonitoring e = .notAssessed := rfl

/-- Public delivery requires separate redistribution review. -/
theorem public_delivery_gate_always_manual_review (e : GateEvidence) :
    productionGateStatus .publicCommercialDelivery e = .manualReviewRequired := rfl

/-- One independent gate vector. -/
structure GateVector where
  id : String
  capability : Capability
  evidence : GateEvidence
  expected : GateStatus
  deriving DecidableEq, Repr

/-- Empty production evidence: every count is zero and every obligation unmet. -/
def emptyGateEvidence : GateEvidence where
  rowsPreserved := false
  identityConflictCount := 0
  validatedCategoryCount := 0
  validatedIndependentOriginCount := 0
  validClusterCount := 0
  invalidClusterCount := 0
  invalidRelationshipCount := 0
  validatedCrossSourceLinkCount := 0
  evaluationAssessed := false
  entitySeparationPass := false
  falsePositiveCount := 0
  manuallyAuditedCaseCount := 0
  distinctEvidencedSecondReviews := 0
  realPrecisionRecallAvailable := false
  resolvableDenominator := 0
  artifactRecordNumerator := 0
  artifactRecordDenominator := 0
  artifactCaseNumerator := 0
  artifactCaseDenominator := 0
  humanReviewComplete := false
  appendOnlyRosterVerified := false
  redistributionApproved := false

/-- Gate vectors covering every capability, zero/partial/full coverage,
unmet obligations, documented limitations, pending review, and not-assessed
states. Each vector is checked against the production decision table. -/
def gateVectors : List GateVector :=
  [ { id := "aggregation-zero-preservation", capability := .evidenceAggregation,
      evidence := emptyGateEvidence, expected := .notReady }
  , { id := "aggregation-full-preservation", capability := .evidenceAggregation,
      evidence := { emptyGateEvidence with
        rowsPreserved := true, identityConflictCount := 0 }, expected := .ready }
  , { id := "aggregation-conflict-blocks-ready", capability := .evidenceAggregation,
      evidence := { emptyGateEvidence with
        rowsPreserved := true, identityConflictCount := 1 }, expected := .notReady }
  , { id := "cross-source-zero-coverage", capability := .crossSourceIntelligence,
      evidence := emptyGateEvidence, expected := .notReady }
  , { id := "cross-source-partial-coverage", capability := .crossSourceIntelligence,
      evidence := { emptyGateEvidence with
        validatedCategoryCount := 2, validatedIndependentOriginCount := 1 }, expected := .notReady }
  , { id := "cross-source-full-coverage", capability := .crossSourceIntelligence,
      evidence := { emptyGateEvidence with
        validatedCategoryCount := 2, validatedIndependentOriginCount := 3 },
      expected := .readyWithLimitations }
  , { id := "case-no-clusters", capability := .caseReconstruction,
      evidence := emptyGateEvidence, expected := .notReady }
  , { id := "case-invalid-cluster", capability := .caseReconstruction,
      evidence := { emptyGateEvidence with
        validClusterCount := 1, invalidClusterCount := 1 }, expected := .notReady }
  , { id := "case-invalid-relationship", capability := .caseReconstruction,
      evidence := { emptyGateEvidence with
        validClusterCount := 1, invalidRelationshipCount := 1 }, expected := .notReady }
  , { id := "case-identity-conflict", capability := .caseReconstruction,
      evidence := { emptyGateEvidence with
        validClusterCount := 1, identityConflictCount := 1 }, expected := .notReady }
  , { id := "case-zero-links-pending-review", capability := .caseReconstruction,
      evidence := { emptyGateEvidence with validClusterCount := 1 },
      expected := .manualReviewRequired }
  , { id := "case-validated-link", capability := .caseReconstruction,
      evidence := { emptyGateEvidence with
        validClusterCount := 1, validatedCrossSourceLinkCount := 1 },
      expected := .readyWithLimitations }
  , { id := "entity-unmet-obligations", capability := .entityAttribution,
      evidence := emptyGateEvidence, expected := .manualReviewRequired }
  , { id := "entity-partial-audits", capability := .entityAttribution,
      evidence := { emptyGateEvidence with
        evaluationAssessed := true, entitySeparationPass := true,
        manuallyAuditedCaseCount := 24, distinctEvidencedSecondReviews := 10,
        realPrecisionRecallAvailable := true, resolvableDenominator := 100 },
      expected := .manualReviewRequired }
  , { id := "entity-partial-second-reviews", capability := .entityAttribution,
      evidence := { emptyGateEvidence with
        evaluationAssessed := true, entitySeparationPass := true,
        manuallyAuditedCaseCount := 25, distinctEvidencedSecondReviews := 9,
        realPrecisionRecallAvailable := true, resolvableDenominator := 100 },
      expected := .manualReviewRequired }
  , { id := "entity-zero-denominator", capability := .entityAttribution,
      evidence := { emptyGateEvidence with
        evaluationAssessed := true, entitySeparationPass := true,
        manuallyAuditedCaseCount := 25, distinctEvidencedSecondReviews := 10,
        realPrecisionRecallAvailable := true },
      expected := .manualReviewRequired }
  , { id := "entity-full-obligations", capability := .entityAttribution,
      evidence := { emptyGateEvidence with
        evaluationAssessed := true, entitySeparationPass := true,
        manuallyAuditedCaseCount := 25, distinctEvidencedSecondReviews := 10,
        realPrecisionRecallAvailable := true, resolvableDenominator := 100 },
      expected := .readyWithLimitations }
  , { id := "artifact-zero-coverage", capability := .artifactBackedReporting,
      evidence := emptyGateEvidence, expected := .readyWithLimitations }
  , { id := "artifact-partial-coverage", capability := .artifactBackedReporting,
      evidence := { emptyGateEvidence with
        artifactRecordNumerator := 1, artifactRecordDenominator := 2,
        artifactCaseNumerator := 1, artifactCaseDenominator := 2 },
      expected := .readyWithLimitations }
  , { id := "artifact-full-coverage", capability := .artifactBackedReporting,
      evidence := { emptyGateEvidence with
        artifactRecordNumerator := 278, artifactRecordDenominator := 278,
        artifactCaseNumerator := 231, artifactCaseDenominator := 231 },
      expected := .ready }
  , { id := "litigation-pending-human-review", capability := .litigationSupportEvidence,
      evidence := emptyGateEvidence, expected := .manualReviewRequired }
  , { id := "roster-not-assessed", capability := .rosterMonitoring,
      evidence := emptyGateEvidence, expected := .notAssessed }
  , { id := "public-delivery-pending-review", capability := .publicCommercialDelivery,
      evidence := emptyGateEvidence, expected := .manualReviewRequired } ]

/-- Every permanent gate vector matches the production decision table. -/
theorem gate_vectors_match_production_semantics :
    gateVectors.all (fun v =>
      decide (productionGateStatus v.capability v.evidence == v.expected)) = true := by
  decide

end EvidenceGraph.CommercialGates
