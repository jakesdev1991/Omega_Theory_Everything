import Mathlib

import EvidenceGraph.Types
import EvidenceGraph.Resolution
import EvidenceGraph.Metrics

/-!
# Conformance decision model and reproducibility manifest

The executable decision here is the same kernel checked in `Resolution`, so
independent synthetic vectors can compare Python and Lean results for identical
rule inputs. Conformance over finitely many vectors is not a proof of total
Python correctness. Manifest completeness is a structural check on required
fields and output hashes, not a claim that the hashed artifacts are true.
-/

namespace EvidenceGraph.Conformance

/-- Stable string codes shared with the conformance checker. -/
def outcomeCode : Outcome → String
  | .verifiedOfficialId => "VERIFIED_OFFICIAL_ENTITY_ID"
  | .verifiedNameAddress => "VERIFIED_NAME_AND_INDEPENDENT_ADDRESS"
  | .uniqueLocalOnly => "UNIQUE_IN_LOCAL_INGESTION_ONLY"
  | .candidateAmbiguous => "CANDIDATE_ONLY_AMBIGUOUS"
  | .individualExcluded => "SOLE_PROPRIETOR_OR_INDIVIDUAL_EXCLUDED"
  | .noRecordFound => "NO_RECORD_FOUND"

/-- The rule decision evaluated for each conformance vector. -/
def decision (input : Resolution.ResolutionInput) : Outcome :=
  Resolution.resolve input

/-- A verified conformance result must satisfy the verified-match evidence rule. -/
theorem conformance_verified_official_requires_evidence (input : Resolution.ResolutionInput)
    (h : decision input = .verifiedOfficialId) :
    Resolution.VerifiedOfficialEvidence input :=
  Resolution.verified_official_match_sound input h

/-- A verified name-address conformance result requires independent provenance. -/
theorem conformance_verified_name_address_requires_evidence
    (input : Resolution.ResolutionInput)
    (h : decision input = .verifiedNameAddress) :
    Resolution.VerifiedNameAddressEvidence input :=
  Resolution.verified_name_address_match_sound input h

/-- One executed mismatch between the abstracted raw vector, production, and
Lean evaluation. A passing manifest must carry none. -/
structure Discrepancy where
  vectorId : String
  category : String
  detail : String
  deriving DecidableEq, Repr

/-- Multiple local candidates with no verified evidence cannot yield a verified
conformance tier. -/
theorem conformance_multiple_local_candidates_not_verified
    (input : Resolution.ResolutionInput) (hm : 1 < input.localCandidateCount)
    (ho : Resolution.verifiedOfficialEvidenceBool input = false)
    (hn : Resolution.verifiedNameAddressEvidenceBool input = false) :
    decision input ≠ .verifiedOfficialId ∧ decision input ≠ .verifiedNameAddress :=
  Resolution.multiple_local_candidates_not_verified input hm ho hn

/-- Stable exact-rational code shared with the metric conformance checker. -/
def ratCode (q : Rat) : String :=
  toString q.num ++ "/" ++ toString q.den

/-- Decidable form of eligible-row preservation over the full case graph. -/
def eligibleIdsPreservedBool (records : List SourceRecord) : Bool :=
  (eligibleRecords records).map SourceRecord.id |>.all (fun rid =>
    (buildCases records).any (fun c => c.members.any (fun r => r.id == rid)))

/-- Decidable form of conflict-marker retention for one row and marker. -/
def contradictionKept (records : List SourceRecord) (rid : Nat) (k : Nat) : Bool :=
  ((records.find? (fun r => r.id == rid)).map (fun _ =>
    (buildCases records).any (fun c =>
      (c.members.any (fun s => s.id == rid)) &&
        (c.members.flatMap SourceRecord.conflicts).any (fun x => x == k)))) ==
    some true

/-- All declared conflict markers of a vector must survive case reconstruction. -/
def contradictionsKept (records : List SourceRecord) (pairs : List (Nat × Nat)) : Bool :=
  pairs.all (fun p => contradictionKept records p.1 p.2)

/-- One comparable snapshot of artifact, case, origin, preservation, and
conflict accounting. Ratios are exact and never rounded by Lean. -/
def metricCode (records : List SourceRecord) (conflictPairs : List (Nat × Nat)) : String :=
  let clusters := buildCases records
  let claims := buildClaims records
  let covered := (clusters.filter (fun c => caseFullyCovered c claims)).length
  let claimless := (clusters.filter (fun c => caseClaimKeys c = [])).length
  "C:" ++ toString clusters.length ++
    "|COV:" ++ toString covered ++
    "|NOCLAIM:" ++ toString claimless ++
    "|AR:" ++ ratCode (Metrics.recordCoverage records) ++
    "|AC:" ++ ratCode (Metrics.caseCoverage records) ++
    "|CLAIMS:" ++ toString claims.length ++
    "|CLAIMCOV:" ++ toString (claims.filter (fun c => c.covered)).length ++
    "|ORIG:" ++ toString (independentOriginCount records) ++
    "|IDS:" ++ toString (eligibleIdsPreservedBool records) ++
    "|CONTRA:" ++ toString (contradictionsKept records conflictPairs)

/-- A reproducibility manifest with full production lineage. Hash pairs carry
(file, sha256) entries; expected hashes are computed independently. -/
structure Manifest where
  inputDatasetId : String
  inputDatasetVersion : String
  inputHashes : List (String × String)
  vectorVersion : String
  leanRulesetHash : String
  leanModuleHashes : List (String × String)
  pythonRulesetVersion : String
  parserVersion : String
  graphBuilderVersion : String
  entityResolutionRulesetVersion : String
  developmentDatasetVersion : String
  evaluationDatasetVersion : String
  benchmarkDatasetVersion : String
  executionTimestamp : String
  conformanceResult : String
  outputFiles : List String
  outputHashes : List (String × String)
  expectedOutputHashes : List (String × String)
  theoremRefs : List String
  discrepancies : List Discrepancy
  deriving DecidableEq, Repr

/-- The six production outputs that are not the manifest itself. -/
def nonSelfOutputFiles : List String :=
  [ "case_graph.json"
  , "entity_resolution_benchmark.json"
  , "capability_summary.json"
  , "exceptions.json"
  , "capability_report.html"
  , "commercial_capability_gate.json" ]

/-- The exact seven production output declarations. -/
def requiredOutputFiles : List String :=
  nonSelfOutputFiles ++ ["reproducibility_manifest.json"]

/-- One output file has a nonempty hash entry among the recorded hashes. -/
def outputHashCovered (f : String) (hashes : List (String × String)) : Bool :=
  hashes.any (fun d => d.1 == f && !d.2.isEmpty)

/-- The recorded hash value of one file, if present. -/
def hashValue (f : String) (hashes : List (String × String)) : Option String :=
  (hashes.find? (fun d => d.1 == f)).map (fun d => d.2)

/-- A hash list is lineage only when every entry has a nonempty path/hash. -/
def hashListNonempty (hashes : List (String × String)) : Bool :=
  !hashes.isEmpty && hashes.all (fun d => !d.1.isEmpty && !d.2.isEmpty)

/-- A manifest declaring the exact seven production outputs, with no extra or
missing declaration. -/
def exactOutputDeclarations (m : Manifest) : Bool :=
  m.outputFiles.eraseDups.length == requiredOutputFiles.length &&
    requiredOutputFiles.all (fun f => m.outputFiles.any (fun x => x == f))

/-- All six non-self outputs must carry a nonempty recorded hash. -/
def nonSelfHashComplete (m : Manifest) : Bool :=
  nonSelfOutputFiles.all (fun f => outputHashCovered f m.outputHashes)

/-- Recorded output hashes must agree with independently computed hashes; a
stale hash is not completeness. -/
def outputHashesCurrent (m : Manifest) : Bool :=
  nonSelfOutputFiles.all (fun f =>
    match hashValue f m.outputHashes, hashValue f m.expectedOutputHashes with
    | some recorded, some computed => !recorded.isEmpty && recorded == computed
    | _, _ => false)

/-- Output hashes are complete and current for all six non-self outputs. -/
def outputHashComplete (m : Manifest) : Bool :=
  nonSelfHashComplete m && outputHashesCurrent m

/-- A complete manifest carries every production lineage field: input dataset
identity/version/hashes, tool versions, all benchmark dataset versions, Lean
ruleset/module hashes, theorem references, execution timestamp, and a PASS
conformance result. -/
def requiredFieldsBool (m : Manifest) : Bool :=
  !m.inputDatasetId.isEmpty && !m.inputDatasetVersion.isEmpty &&
    hashListNonempty m.inputHashes &&
  !m.vectorVersion.isEmpty && !m.leanRulesetHash.isEmpty &&
    hashListNonempty m.leanModuleHashes &&
  !m.pythonRulesetVersion.isEmpty && !m.parserVersion.isEmpty &&
  !m.graphBuilderVersion.isEmpty && !m.entityResolutionRulesetVersion.isEmpty &&
  !m.developmentDatasetVersion.isEmpty && !m.evaluationDatasetVersion.isEmpty &&
  !m.benchmarkDatasetVersion.isEmpty && !m.executionTimestamp.isEmpty &&
  m.conformanceResult == "PASS" && 0 < m.theoremRefs.length

/-- A passing manifest must report an explicit empty discrepancy array. -/
def noDiscrepancies (m : Manifest) : Bool :=
  m.discrepancies.isEmpty

/-- Strong completeness: all lineage, exact outputs, current non-self hashes,
and an explicit empty discrepancy array. -/
def manifestComplete (m : Manifest) : Bool :=
  requiredFieldsBool m && exactOutputDeclarations m && outputHashComplete m &&
    noDiscrepancies m

/-- Structural completeness code shared with the conformance checker. -/
def manifestCompleteCode (m : Manifest) : String :=
  if manifestComplete m then "COMPLETE" else "INCOMPLETE"

/-- Manifest completeness entails current output-hash coverage. -/
theorem reproducibility_complete_requires_output_hashes (m : Manifest)
    (h : manifestComplete m = true) : outputHashComplete m = true := by
  have hparts : requiredFieldsBool m = true ∧ exactOutputDeclarations m = true ∧
      outputHashComplete m = true ∧ noDiscrepancies m = true := by
    simpa [manifestComplete, and_assoc] using h
  exact hparts.2.2.1

/-- Manifest completeness entails all required version and lineage fields. -/
theorem reproducibility_complete_requires_versions (m : Manifest)
    (h : manifestComplete m = true) :
    !m.inputDatasetId.isEmpty ∧ !m.inputDatasetVersion.isEmpty ∧
      hashListNonempty m.inputHashes = true ∧
    !m.vectorVersion.isEmpty ∧ !m.leanRulesetHash.isEmpty ∧
      hashListNonempty m.leanModuleHashes = true ∧
    !m.pythonRulesetVersion.isEmpty ∧ !m.parserVersion.isEmpty ∧
    !m.graphBuilderVersion.isEmpty ∧ !m.entityResolutionRulesetVersion.isEmpty ∧
    !m.developmentDatasetVersion.isEmpty ∧ !m.evaluationDatasetVersion.isEmpty ∧
    !m.benchmarkDatasetVersion.isEmpty ∧ !m.executionTimestamp.isEmpty ∧
    m.conformanceResult == "PASS" ∧ 0 < m.theoremRefs.length := by
  have hparts : requiredFieldsBool m = true ∧ exactOutputDeclarations m = true ∧
      outputHashComplete m = true ∧ noDiscrepancies m = true := by
    simpa [manifestComplete, and_assoc] using h
  have hfields := hparts.1
  simpa [requiredFieldsBool, and_assoc] using hfields

/-- Manifest completeness entails an explicit empty discrepancy list. -/
theorem reproducibility_complete_requires_no_discrepancies (m : Manifest)
    (h : manifestComplete m = true) : noDiscrepancies m = true := by
  have hparts : requiredFieldsBool m = true ∧ exactOutputDeclarations m = true ∧
      outputHashComplete m = true ∧ noDiscrepancies m = true := by
    simpa [manifestComplete, and_assoc] using h
  exact hparts.2.2.2

/-- Manifest completeness entails the exact seven output declarations. -/
theorem reproducibility_complete_requires_exact_outputs (m : Manifest)
    (h : manifestComplete m = true) : exactOutputDeclarations m = true := by
  have hparts : requiredFieldsBool m = true ∧ exactOutputDeclarations m = true ∧
      outputHashComplete m = true ∧ noDiscrepancies m = true := by
    simpa [manifestComplete, and_assoc] using h
  exact hparts.2.1

/-- One manifest completeness vector. -/
structure ManifestVector where
  id : String
  manifest : Manifest
  expectedComplete : Bool
  deriving DecidableEq, Repr

/-- A fully lineage-complete manifest with current hashes and no discrepancies. -/
def completeManifest : Manifest where
  inputDatasetId := "final-v9"
  inputDatasetVersion := "v9"
  inputHashes := [("vectors.json", "a"), ("check.py", "b")]
  vectorVersion := "evidence-graph-conformance-2.0.0"
  leanRulesetHash := "lean-ruleset"
  leanModuleHashes := [("EvidenceGraph/Types.lean", "c"), ("EvidenceGraph/Conformance.lean", "d")]
  pythonRulesetVersion := "entity-resolution-1.0.0"
  parserVersion := "parser-1.0.0"
  graphBuilderVersion := "evidence-graph-builder-1.0.0"
  entityResolutionRulesetVersion := "entity-resolution-1.0.0"
  developmentDatasetVersion := "dev-1"
  evaluationDatasetVersion := "eval-1"
  benchmarkDatasetVersion := "benchmark-1"
  executionTimestamp := "2026-11-28T00:00:00+00:00"
  conformanceResult := "PASS"
  outputFiles := requiredOutputFiles
  outputHashes := [("case_graph.json", "h1"), ("entity_resolution_benchmark.json", "h2"),
    ("capability_summary.json", "h3"), ("exceptions.json", "h4"),
    ("capability_report.html", "h5"), ("commercial_capability_gate.json", "h6")]
  expectedOutputHashes := [("case_graph.json", "h1"), ("entity_resolution_benchmark.json", "h2"),
    ("capability_summary.json", "h3"), ("exceptions.json", "h4"),
    ("capability_report.html", "h5"), ("commercial_capability_gate.json", "h6")]
  theoremRefs := ["EvidenceGraph.CommercialGates.gate_vectors_match_production_semantics"]
  discrepancies := []

/-- Manifest completeness vectors: complete, empty output, missing lineage,
missing non-self hash, stale hash, and explicit discrepancy cases. -/
def manifestVectors : List ManifestVector :=
  [ { id := "manifest-complete", manifest := completeManifest, expectedComplete := true }
  , { id := "manifest-empty-output",
      manifest := { completeManifest with
        outputFiles := ([] : List String), outputHashes := ([] : List (String × String)),
        expectedOutputHashes := ([] : List (String × String)) }, expectedComplete := false }
  , { id := "manifest-missing-lineage",
      manifest := { completeManifest with parserVersion := "" }, expectedComplete := false }
  , { id := "manifest-missing-nonself-hash",
      manifest := { completeManifest with
        outputHashes := completeManifest.outputHashes.filter (fun d => d.1 != "exceptions.json") },
      expectedComplete := false }
  , { id := "manifest-stale-hash",
      manifest := { completeManifest with
        expectedOutputHashes := completeManifest.expectedOutputHashes.map
          (fun d => if d.1 == "capability_report.html" then (d.1, "stale") else d) },
      expectedComplete := false }
  , { id := "manifest-discrepancy",
      manifest := { completeManifest with
        discrepancies := [⟨"V1", "resolution", "mismatch"⟩] }, expectedComplete := false } ]

/-- Every permanent manifest vector matches the strong completeness predicate. -/
theorem manifest_vectors_match_completeness :
    manifestVectors.all (fun v =>
      decide (manifestComplete v.manifest == v.expectedComplete)) = true := by
  decide

end EvidenceGraph.Conformance
