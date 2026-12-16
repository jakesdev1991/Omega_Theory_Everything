import Mathlib

import EvidenceGraph.Types

/-!
# Deterministic entity-resolution rules

The abstract fields mirror the approved Python decision branches: individual
exclusion, DBA without legal-entity bridge, official identifier within one
jurisdiction, parent/subsidiary or multiple-match ambiguity, name plus
independently provenanced address, then local-only uniqueness. The
`addressIndependent` flag is the pre-match, candidate-only structural validation
of address provenance; separation from the sole matched registry origin is a
separate post-match origin check. Status is carried but never used to change a
tier. No claim is made that a registry row is authentic or that a local
candidate proves registry-wide uniqueness.
-/

namespace EvidenceGraph.Resolution

/-- Abstract decision input; each field corresponds to a check in the approved
Python `resolve_entity`. Counts are exact cardinalities of matching rows. -/
structure ResolutionInput where
  individual : Bool
  dbaWithoutBridge : Bool
  officialIdPresent : Bool
  jurisdictionPresent : Bool
  officialMatchCount : Nat
  parentAmbiguous : Bool
  nameAddressMatchCount : Nat
  addressIndependent : Bool
  registryOriginDistinct : Bool
  provenanceOriginDistinct : Bool
  addressConflict : Bool
  localCandidateCount : Nat
  statusActive : Bool
  deriving DecidableEq, Repr

/-- Boolean evidence check for the official-identifier tier. -/
def verifiedOfficialEvidenceBool (i : ResolutionInput) : Bool :=
  i.officialIdPresent && i.jurisdictionPresent && (i.officialMatchCount == 1)

/-- Boolean evidence check for the name-plus-independent-address tier. -/
def verifiedNameAddressEvidenceBool (i : ResolutionInput) : Bool :=
  i.nameAddressMatchCount == 1 && i.addressIndependent && i.registryOriginDistinct &&
    i.provenanceOriginDistinct && !i.addressConflict

/-- Boolean disjunction of every ambiguity condition that blocks a verified tier.
Only provenance that passed the pre-match candidate-only validation can fail the
post-match origin check and become ambiguity. An initial validation failure
alone leaves the verified tier unavailable but does not fail closed. -/
def ambiguityConditionBool (i : ResolutionInput) : Bool :=
  i.parentAmbiguous || decide (2 ≤ i.officialMatchCount) ||
    decide (2 ≤ i.nameAddressMatchCount) || i.addressConflict ||
      (i.addressIndependent && (!i.registryOriginDistinct || !i.provenanceOriginDistinct))

/-- Evidence required by the official-identifier tier. -/
def VerifiedOfficialEvidence (i : ResolutionInput) : Prop :=
  verifiedOfficialEvidenceBool i = true

/-- Evidence required by the name-plus-independent-address tier. -/
def VerifiedNameAddressEvidence (i : ResolutionInput) : Prop :=
  verifiedNameAddressEvidenceBool i = true

/-- An ambiguity condition still present after official-identifier evidence
has failed; this is the "unresolved candidates" case. -/
def UnresolvedAmbiguity (i : ResolutionInput) : Prop :=
  ambiguityConditionBool i = true ∧ verifiedOfficialEvidenceBool i = false

/-- Fail-closed tier selection. Inactive status cannot alter the result. -/
def resolve (i : ResolutionInput) : Outcome :=
  if i.individual then .individualExcluded
  else if i.dbaWithoutBridge then
    if i.localCandidateCount = 0 then .noRecordFound else .candidateAmbiguous
  else if verifiedOfficialEvidenceBool i then .verifiedOfficialId
  else if ambiguityConditionBool i then .candidateAmbiguous
  else if verifiedNameAddressEvidenceBool i then .verifiedNameAddress
  else if 1 < i.localCandidateCount then .candidateAmbiguous
  else if i.localCandidateCount = 1 then .uniqueLocalOnly
  else .noRecordFound

/-- A verified official-identifier tier requires its declared evidence. -/
theorem verified_official_match_sound (i : ResolutionInput)
    (h : resolve i = .verifiedOfficialId) : VerifiedOfficialEvidence i := by
  unfold VerifiedOfficialEvidence
  unfold resolve at h
  by_cases hi : i.individual
  · simp [hi] at h
  by_cases hd : i.dbaWithoutBridge
  · by_cases hc : i.localCandidateCount = 0 <;> simp [hi, hd, hc] at h
  · by_cases ho : verifiedOfficialEvidenceBool i
    · exact ho
    · by_cases ha : ambiguityConditionBool i <;>
        by_cases hn : verifiedNameAddressEvidenceBool i <;>
        by_cases h1 : 1 < i.localCandidateCount <;>
        by_cases h2 : i.localCandidateCount = 1 <;>
        simp [hi, hd, ho, ha, hn, h1, h2] at h

/-- A verified name-plus-address tier requires independently provenanced
address evidence and a distinct registry origin. -/
theorem verified_name_address_match_sound (i : ResolutionInput)
    (h : resolve i = .verifiedNameAddress) : VerifiedNameAddressEvidence i := by
  unfold VerifiedNameAddressEvidence
  unfold resolve at h
  by_cases hi : i.individual
  · simp [hi] at h
  by_cases hd : i.dbaWithoutBridge
  · by_cases hc : i.localCandidateCount = 0 <;> simp [hi, hd, hc] at h
  · by_cases ho : verifiedOfficialEvidenceBool i
    · simp [hi, hd, ho] at h
    · by_cases ha : ambiguityConditionBool i
      · simp [hi, hd, ho, ha] at h
      · by_cases hn : verifiedNameAddressEvidenceBool i
        · exact hn
        · by_cases h1 : 1 < i.localCandidateCount <;>
            by_cases h2 : i.localCandidateCount = 1 <;>
            simp [hi, hd, ho, ha, hn, h1, h2] at h

/-- Unresolved multiple candidates cannot yield either verified tier. -/
theorem ambiguity_not_verified (i : ResolutionInput) (hamb : UnresolvedAmbiguity i) :
    resolve i ≠ .verifiedOfficialId ∧ resolve i ≠ .verifiedNameAddress := by
  rcases hamb with ⟨ha, ho⟩
  unfold resolve
  by_cases hi : i.individual
  · simp [hi]
  · by_cases hd : i.dbaWithoutBridge
    · by_cases hc : i.localCandidateCount = 0 <;> simp [hi, hd, hc]
    · simp [hi, hd, ho, ha]

/-- Multiple local candidates cannot produce either verified tier when both
verified-evidence predicates are false, even if no ambiguity flag was raised.
Local multiplicity is itself fail-closed. -/
theorem multiple_local_candidates_not_verified (i : ResolutionInput)
    (hm : 1 < i.localCandidateCount)
    (ho : verifiedOfficialEvidenceBool i = false)
    (hn : verifiedNameAddressEvidenceBool i = false) :
    resolve i ≠ .verifiedOfficialId ∧ resolve i ≠ .verifiedNameAddress := by
  unfold resolve
  by_cases hi : i.individual
  · simp [hi]
  · by_cases hd : i.dbaWithoutBridge
    · by_cases hc : i.localCandidateCount = 0 <;> simp [hi, hd, hc]
    · by_cases ha : ambiguityConditionBool i <;> simp [hi, hd, ho, hn, hm, ha]

/-- An inactive or revoked status cannot upgrade or downgrade a tier. -/
theorem status_is_neutral (i : ResolutionInput) (active : Bool) :
    resolve { i with statusActive := active } = resolve i := by
  rfl

end EvidenceGraph.Resolution
