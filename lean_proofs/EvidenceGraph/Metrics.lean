import Mathlib

import EvidenceGraph.Types

/-!
# Exact accounting and independent-origin coverage

Record coverage uses eligible rows; case coverage uses every reconstructed
case as its denominator while material claims derive from eligible members.
A hash match proves byte-level integrity relative to a preserved reference;
it proves no authenticity, authority, factual correctness, or admissibility.
-/

namespace EvidenceGraph.Metrics

/-- Number of eligible rows carrying one artifact status. -/
def statusCount (records : List SourceRecord) (s : ArtifactStatus) : Nat :=
  (records.filter (fun r => r.eligible && decide (r.artifact = s))).length

/-- Numerator of record coverage `A_r`. -/
def hashMatchCount (records : List SourceRecord) : Nat :=
  statusCount records .hashMatch

/-- Record coverage uses eligible rows as its denominator. A zero denominator
evaluates to zero, matching the fail-closed Python implementation. -/
def recordCoverage (records : List SourceRecord) : ℚ :=
  (hashMatchCount records : ℚ) / (eligibleRecords records).length

/-- Full case coverage uses all reconstructed cases, including cases made only
of excluded rows, as its denominator. Claims are still built from eligible rows
only, so a claimless case stays in the denominator and out of the numerator. -/
def caseCoverage (records : List SourceRecord) : ℚ :=
  let clusters := buildCases records
  let claims := buildClaims records
  ((clusters.filter (fun c => caseFullyCovered c claims)).length : ℚ) /
    (clusters.length : ℚ)

/-- A generic filter cannot increase list length. -/
private theorem filter_length_le (p : α → Bool) : ∀ l : List α, (l.filter p).length ≤ l.length
  | [] => by simp
  | a :: l => by
      by_cases h : p a = true <;> simp [h] <;> have ih := filter_length_le p l <;> omega

/-- Every eligible row belongs to exactly one artifact status class. -/
private theorem status_partition_all : ∀ records : List SourceRecord,
    (records.filter (fun r => r.eligible && decide (r.artifact = .hashMatch))).length +
      (records.filter (fun r => r.eligible && decide (r.artifact = .hashMismatch))).length +
      (records.filter (fun r => r.eligible && decide (r.artifact = .missingArtifact))).length +
      (records.filter (fun r => r.eligible && decide (r.artifact = .unreadableArtifact))).length +
      (records.filter (fun r => r.eligible && decide (r.artifact = .unsupportedFormat))).length =
        (records.filter (fun r => r.eligible)).length
  | [] => by simp
  | r :: records => by
      rcases r with ⟨rid, src, cid, folio, eligible, indep, artifact, claim, conflicts⟩
      have ih := status_partition_all records
      cases eligible <;> cases artifact <;>
        simp [List.filter] at ih ⊢ <;> omega

/-- Every artifact reference belongs to exactly one status class. -/
theorem artifact_status_partition (records : List SourceRecord) :
    statusCount records .hashMatch + statusCount records .hashMismatch +
      statusCount records .missingArtifact + statusCount records .unreadableArtifact +
        statusCount records .unsupportedFormat = (eligibleRecords records).length := by
  simpa [statusCount, eligibleRecords] using status_partition_all records

/-- Hash-match rows are a subset of eligible rows. -/
private theorem hash_match_subset_eligible : ∀ records : List SourceRecord,
    (records.filter (fun r => r.eligible && decide (r.artifact = .hashMatch))).length ≤
      (records.filter (fun r => r.eligible)).length
  | [] => by simp
  | r :: records => by
      rcases r with ⟨rid, src, cid, folio, eligible, indep, artifact, claim, conflicts⟩
      have ih := hash_match_subset_eligible records
      cases eligible <;> cases artifact <;>
        simp [List.filter] at ih ⊢ <;> omega

/-- The `A_r` numerator never exceeds the eligible-record denominator. -/
theorem record_coverage_denominator (records : List SourceRecord) :
    hashMatchCount records ≤ (eligibleRecords records).length := by
  simpa [hashMatchCount, statusCount, eligibleRecords] using
    hash_match_subset_eligible records

/-- The `A_c` numerator never exceeds the full reconstructed-case denominator,
which includes cases built only from excluded rows. -/
theorem case_coverage_denominator (records : List SourceRecord) :
    ((buildCases records).filter
        (fun c => caseFullyCovered c (buildClaims records))).length ≤
      (buildCases records).length := by
  exact filter_length_le _ _

/-- Excluded rows cannot create material claims for a reconstructed case. -/
theorem case_claim_keys_eligible_members (cluster : CaseCluster) :
    caseClaimKeys cluster =
      ((caseEligibleMembers cluster).map SourceRecord.claimKey).eraseDups := rfl

/-- A case with no material claims stays in the denominator but never in the
fully-covered numerator, matching the production artifact accounting. -/
theorem claimless_case_not_fully_covered (cluster : CaseCluster) (claims : List Claim)
    (h : caseClaimKeys cluster = []) : caseFullyCovered cluster claims = false := by
  simp [caseFullyCovered, h]

/-- A non-independent record cannot enter the filtered set used for the
independent-origin count. -/
private theorem nonindependent_not_in_filtered (records : List SourceRecord)
    (r : SourceRecord) (h : r.independence.independent = false) :
    (insert r records.toFinset).filter
        (fun a => a.independence.independent = true) =
      records.toFinset.filter (fun a => a.independence.independent = true) := by
  classical
  rw [Finset.filter_insert]
  simp [h]

/-- Derived, aggregated, and unknown-dependency duplicates do not change the
independent-origin set or its count. -/
theorem nonindependent_origin_preserves_independent_count
    (records : List SourceRecord) (r : SourceRecord)
    (h : r.independence.independent = false) :
    independentSourceSet (r :: records) = independentSourceSet records := by
  classical
  simp [independentSourceSet]
  exact congrArg (fun s : Finset SourceRecord => s.image (fun r => r.source))
    (nonindependent_not_in_filtered records r h)

/-- Independent origins are a subset of observed source categories. -/
theorem independent_origins_subset_sources (records : List SourceRecord) :
    independentSourceSet records ⊆ allSourceSet records := by
  classical
  intro s hs
  simp [independentSourceSet, allSourceSet] at hs ⊢
  rcases hs with ⟨r, hr, hs⟩
  exact ⟨r, hr.1, hs⟩

end EvidenceGraph.Metrics
