import Mathlib

/-!
# Evidence graph rule kernel: object types

This module mirrors the object model of the approved Python evidence-graph
rules: source records, case clusters, entity attribution outcomes, artifact
statuses, and capability gate statuses. It is a finite decision model, not a
claim about external registry truth, legal identity, document authenticity,
source independence in the world, or benchmark-label correctness.
-/

namespace EvidenceGraph

/-- Source-independence classes used by the production adapter mapping. -/
inductive SourceClass where
  | primaryOrigin
  | independentPrimary
  | secondaryDerived
  | aggregated
  | unknownDependency
  deriving DecidableEq, BEq, Repr

/-- Only an original or documented independent origin may be counted. -/
def SourceClass.independent : SourceClass → Bool
  | .primaryOrigin => true
  | .independentPrimary => true
  | .secondaryDerived => false
  | .aggregated => false
  | .unknownDependency => false

/-- The five artifact-reference statuses of the production classifier. -/
inductive ArtifactStatus where
  | hashMatch
  | hashMismatch
  | missingArtifact
  | unreadableArtifact
  | unsupportedFormat
  deriving DecidableEq, BEq, Repr

/-- True only for a byte-integrity match against the preserved reference. -/
def ArtifactStatus.isHashMatch : ArtifactStatus → Bool
  | .hashMatch => true
  | _ => false

/-- The six deterministic entity-resolution outcomes. -/
inductive Outcome where
  | verifiedOfficialId
  | verifiedNameAddress
  | uniqueLocalOnly
  | candidateAmbiguous
  | individualExcluded
  | noRecordFound
  deriving DecidableEq, BEq, Repr

/-- The eight capabilities gated by the production report. -/
inductive Capability where
  | evidenceAggregation
  | crossSourceIntelligence
  | caseReconstruction
  | entityAttribution
  | artifactBackedReporting
  | litigationSupportEvidence
  | rosterMonitoring
  | publicCommercialDelivery
  deriving DecidableEq, BEq, Repr

/-- Gate statuses, deliberately distinct from resolution outcomes. -/
inductive GateStatus where
  | ready
  | readyWithLimitations
  | manualReviewRequired
  | notReady
  | notAssessed
  deriving DecidableEq, BEq, Repr

/-- A source-native row retained by the graph. `folioKey` is the normalized
case key component: present for folio-split early-stage rows, absent otherwise.
`claimKey` identifies the material claim used by artifact accounting, and
`conflicts` lists visible contradictions attached to this row. -/
structure SourceRecord where
  id : Nat
  source : Nat
  caseId : Nat
  folioKey : Option Nat
  eligible : Bool
  independence : SourceClass
  artifact : ArtifactStatus
  claimKey : Nat
  conflicts : List Nat
  deriving DecidableEq, BEq, Repr

/-- Projection onto the eligibility predicate used by every denominator. -/
def isEligible (r : SourceRecord) : Bool :=
  r.eligible

/-- Eligible records are the only ones entering graph and coverage denominators. -/
def eligibleRecords (records : List SourceRecord) : List SourceRecord :=
  records.filter (fun r => r.eligible)

/-- Case-key projection `(source, case, normalized folio)`. -/
def caseKey (r : SourceRecord) : Nat × Nat × Option Nat :=
  (r.source, r.caseId, r.folioKey)

/-- Distinct case keys, in first-appearance order. -/
def caseKeys (records : List SourceRecord) : List (Nat × Nat × Option Nat) :=
  (records.map caseKey).eraseDups

/-- All records for one case key; no source row or variation is dropped. -/
def clusterMembers (records : List SourceRecord)
    (key : Nat × Nat × Option Nat) : List SourceRecord :=
  records.filter (fun r => caseKey r = key)

/-- A case cluster never collapses into an entity cluster or a source record. -/
structure CaseCluster where
  key : Nat × Nat × Option Nat
  members : List SourceRecord
  deriving DecidableEq, BEq, Repr

/-- Case reconstruction preserves every source-native row, eligible or not, in
its own key group. Ineligible rows stay in the case denominator even though
they contribute no material claim. -/
def buildCases (records : List SourceRecord) : List CaseCluster :=
  (caseKeys records).map (fun k => ⟨k, clusterMembers records k⟩)

/-- Distinct claim keys among eligible rows. -/
def claimKeys (records : List SourceRecord) : List Nat :=
  ((eligibleRecords records).map SourceRecord.claimKey).eraseDups

/-- Rows supporting one material claim. -/
def claimRecords (records : List SourceRecord) (key : Nat) : List SourceRecord :=
  (eligibleRecords records).filter (fun r => r.claimKey = key)

/-- A claim is covered only when at least one supporting artifact has a
byte-integrity hash match. This proves no authenticity or factual correctness. -/
def claimCovered (records : List SourceRecord) (key : Nat) : Bool :=
  0 < ((claimRecords records key).filter
      (fun r => decide (r.artifact = ArtifactStatus.hashMatch))).length

/-- A material claim used by case-level artifact accounting. -/
structure Claim where
  key : Nat
  recordIds : List Nat
  covered : Bool
  deriving DecidableEq, BEq, Repr

/-- Claims are reconstructed from eligible rows only, with exact denominators. -/
def buildClaims (records : List SourceRecord) : List Claim :=
  (claimKeys records).map (fun k =>
    { key := k
      recordIds := (claimRecords records k).map SourceRecord.id
      covered := claimCovered records k })

/-- Rows of a reconstructed case that are eligible for material accounting. -/
def caseEligibleMembers (cluster : CaseCluster) : List SourceRecord :=
  cluster.members.filter isEligible

/-- Distinct claim keys material to one reconstructed case. Only eligible
members contribute claims; excluded rows still belong to the case denominator. -/
def caseClaimKeys (cluster : CaseCluster) : List Nat :=
  ((caseEligibleMembers cluster).map SourceRecord.claimKey).eraseDups

/-- Full case coverage requires every material claim to have a verified artifact.
Cases without claims are deliberately not counted as fully covered. -/
def caseFullyCovered (cluster : CaseCluster) (claims : List Claim) : Bool :=
  decide (0 < (caseClaimKeys cluster).length) &&
    (caseClaimKeys cluster).all (fun k =>
      decide (((claims.find? (fun c => c.key == k)).map (fun c => c.covered)) = some true))

/-- All source categories observed in eligible records. -/
def allSourceSet (records : List SourceRecord) : Finset Nat :=
  records.toFinset.image (fun r => r.source)

/-- Independent-origin set: derived, aggregated, and unknown-dependency rows
are excluded even when they repeat many times. -/
def independentSourceSet (records : List SourceRecord) : Finset Nat :=
  (records.toFinset.filter (fun r => r.independence.independent = true)).image
    (fun r => r.source)

/-- The independent-origin count reported separately from source categories. -/
def independentOriginCount (records : List SourceRecord) : Nat :=
  (independentSourceSet records).card

end EvidenceGraph
