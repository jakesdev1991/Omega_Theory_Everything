import Mathlib

import EvidenceGraph.Types

/-!
# Record and identifier preservation

Lean proves only the graph-construction contract: an eligible source-native
row is represented in exactly one reconstructed case key group, and every
eligible row identifier survives in the graph. It does not prove that any
external record, folio, or case relationship is true.
-/

namespace EvidenceGraph.Preservation

/-- Every eligible row is represented in a case cluster of the full graph,
whose denominator also contains clusters made only from excluded rows. -/
theorem eligible_record_preserved (records : List SourceRecord) (r : SourceRecord)
    (hr : r ∈ records) (he : r.eligible = true) :
    ∃ c ∈ buildCases records, r ∈ c.members ∧ r ∈ caseEligibleMembers c := by
  have hk : caseKey r ∈ caseKeys records := by
    simp [caseKeys]
    exact ⟨r, hr, rfl⟩
  refine ⟨⟨caseKey r, clusterMembers records (caseKey r)⟩, ?_, ?_⟩
  · exact List.mem_map.mpr ⟨caseKey r, hk, rfl⟩
  · simp [caseEligibleMembers, clusterMembers, isEligible, hr, he]

/-- No eligible row identifier is lost by case reconstruction of all rows. -/
theorem eligible_ids_preserved (records : List SourceRecord) :
    (eligibleRecords records).map SourceRecord.id ⊆
      (buildCases records).flatMap (fun c => c.members.map SourceRecord.id) := by
  intro rid hrid
  rcases List.mem_map.mp hrid with ⟨r, hr, rfl⟩
  have hrow' : r ∈ records ∧ r.eligible = true := by
    simpa [eligibleRecords, isEligible] using hr
  rcases eligible_record_preserved records r hrow'.1 hrow'.2 with ⟨c, hc, hrc, _⟩
  rw [List.mem_flatMap]
  exact ⟨c, hc, List.mem_map.mpr ⟨r, hrc, rfl⟩⟩

/-- Every conflict attached to an eligible source record remains represented in
a reconstructed case cluster containing that record. -/
theorem contradictions_preserved (records : List SourceRecord) (r : SourceRecord)
    (hr : r ∈ records) (he : r.eligible = true) :
    ∀ k ∈ r.conflicts,
      ∃ c ∈ buildCases records,
        r ∈ c.members ∧ r ∈ caseEligibleMembers c ∧
          k ∈ c.members.flatMap SourceRecord.conflicts := by
  intro k hk
  rcases eligible_record_preserved records r hr he with ⟨c, hc, hrc, hrcElig⟩
  refine ⟨c, hc, hrc, hrcElig, ?_⟩
  rw [List.mem_flatMap]
  exact ⟨r, hrc, hk⟩

end EvidenceGraph.Preservation
