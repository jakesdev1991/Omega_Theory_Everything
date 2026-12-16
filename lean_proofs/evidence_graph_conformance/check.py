#!/usr/bin/env python3
"""Independent conformance check for the Evidence Graph rule kernel.

This checker runs two independent vector families:

1. resolution: the approved production ``resolve_entity`` on hand-authored raw
   candidate/registry vectors, with abstract ``ResolutionInput`` flags derived
   locally (pre-match candidate-only provenance validation, plus separate
   matched-registry origin checks);
2. metrics/preservation/origins/contradictions: the approved production graph
   functions on raw source rows, with abstract Lean records derived locally.

Both families are compared with the vector expectations and with the compiled
Lean kernel by ``#eval``. Every executed mismatch is recorded as an explicit
discrepancy and fails the run; the manifest always reports the discrepancy
array. Finite vectors are conformance evidence, not proof of total Python
correctness.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LEAN_ROOT = HERE.parent
WORKSPACE = LEAN_ROOT.parent
PROD_ROOT = Path("/home/jake/master_dork_engine/solar_leads/commercial")
VECTORS_PATH = HERE / "vectors.json"
METRIC_VECTORS_PATH = HERE / "metric_vectors.json"
GATE_VECTORS_PATH = HERE / "gate_vectors.json"
MANIFEST_VECTORS_PATH = HERE / "manifest_vectors.json"
MANIFEST_PATH = HERE / "manifest.json"
VECTOR_VERSION = "evidence-graph-conformance-2.0.0"

FLAG_KEYS = (
    "individual",
    "dbaWithoutBridge",
    "officialIdPresent",
    "jurisdictionPresent",
    "officialMatchCount",
    "parentAmbiguous",
    "nameAddressMatchCount",
    "addressIndependent",
    "registryOriginDistinct",
    "provenanceOriginDistinct",
    "addressConflict",
    "localCandidateCount",
    "statusActive",
)

THEOREM_REFS = (
    "EvidenceGraph.Preservation.eligible_record_preserved",
    "EvidenceGraph.Preservation.contradictions_preserved",
    "EvidenceGraph.Preservation.eligible_ids_preserved",
    "EvidenceGraph.Resolution.verified_official_match_sound",
    "EvidenceGraph.Resolution.verified_name_address_match_sound",
    "EvidenceGraph.Resolution.ambiguity_not_verified",
    "EvidenceGraph.Resolution.multiple_local_candidates_not_verified",
    "EvidenceGraph.Resolution.status_is_neutral",
    "EvidenceGraph.Metrics.artifact_status_partition",
    "EvidenceGraph.Metrics.record_coverage_denominator",
    "EvidenceGraph.Metrics.case_coverage_denominator",
    "EvidenceGraph.Metrics.case_claim_keys_eligible_members",
    "EvidenceGraph.Metrics.claimless_case_not_fully_covered",
    "EvidenceGraph.Metrics.nonindependent_origin_preserves_independent_count",
    "EvidenceGraph.Metrics.independent_origins_subset_sources",
    "EvidenceGraph.CommercialGates.ready_requires_all_capability_obligations",
    "EvidenceGraph.CommercialGates.manual_review_blocks_ready",
    "EvidenceGraph.CommercialGates.limitations_ready_requires_all_capability_obligations",
    "EvidenceGraph.CommercialGates.production_gate_respects_capability_ceiling",
    "EvidenceGraph.CommercialGates.evidence_aggregation_status_iff",
    "EvidenceGraph.CommercialGates.cross_source_requires_validated_categories_and_origins",
    "EvidenceGraph.CommercialGates.case_reconstruction_zero_links_manual_review",
    "EvidenceGraph.CommercialGates.case_reconstruction_invalid_relationship_not_ready",
    "EvidenceGraph.CommercialGates.entity_attribution_ready_iff",
    "EvidenceGraph.CommercialGates.full_coverage_requires_positive_denominator",
    "EvidenceGraph.CommercialGates.artifact_reporting_ready_requires_full_coverage",
    "EvidenceGraph.CommercialGates.litigation_gate_always_manual_review",
    "EvidenceGraph.CommercialGates.roster_gate_always_not_assessed",
    "EvidenceGraph.CommercialGates.public_delivery_gate_always_manual_review",
    "EvidenceGraph.CommercialGates.gate_vectors_match_production_semantics",
    "EvidenceGraph.Conformance.conformance_verified_official_requires_evidence",
    "EvidenceGraph.Conformance.conformance_verified_name_address_requires_evidence",
    "EvidenceGraph.Conformance.conformance_multiple_local_candidates_not_verified",
    "EvidenceGraph.Conformance.reproducibility_complete_requires_output_hashes",
    "EvidenceGraph.Conformance.reproducibility_complete_requires_versions",
    "EvidenceGraph.Conformance.reproducibility_complete_requires_no_discrepancies",
    "EvidenceGraph.Conformance.reproducibility_complete_requires_exact_outputs",
    "EvidenceGraph.Conformance.manifest_vectors_match_completeness",
)

LIMITATIONS = (
    "Finite hand-authored vectors check conformance; they do not verify the entire Python implementation.",
    "Registry truth, legal identity, document authenticity, and benchmark-label correctness are outside scope.",
    "Source independence is an input classification, not an independently established fact about the world.",
    "Vectors avoid legal-suffix canonicalization edge cases; the abstractor covers the branches exercised here.",
    "Metric vectors map production source rows to abstract Lean records; folio splitting is exercised for early-stage rows and suppressed for lifecycle rows.",
    "Manifest completeness is structural and does not certify the truth of hashed artifacts.",
    "Gate vectors check the production decision table on finite inputs; they do not verify every Python branch.",
    "Lean verification covers rule invariants only; the total Python implementation is not verified.",
)

OFFICIAL_ID_KEYS = (
    "official_id",
    "state_registration_number",
    "registration_number",
    "license_number",
    "license_id",
    "entity_id",
)
ORIGIN_KEYS = ("source_id", "source", "origin", "origin_source_id")
EVAL_RE = re.compile(r'"V(\d+)([AB]):([A-Z_]+)"')
METRIC_EVAL_RE = re.compile(r'"MV(\d+):([^"]*)"')
GATE_EVAL_RE = re.compile(r'"GV(\d+):([A-Z_]+)"')
MANIFEST_EVAL_RE = re.compile(r'"MX(\d+):(COMPLETE|INCOMPLETE)"')

ARTIFACT_LEAN = {
    "HASH_MATCH": ".hashMatch",
    "HASH_MISMATCH": ".hashMismatch",
    "MISSING_ARTIFACT": ".missingArtifact",
    "UNREADABLE_ARTIFACT": ".unreadableArtifact",
    "UNSUPPORTED_ARTIFACT_FORMAT": ".unsupportedFormat",
}
INDEPENDENCE_LEAN = {
    "PRIMARY_ORIGIN": ".primaryOrigin",
    "INDEPENDENT_PRIMARY": ".independentPrimary",
    "SECONDARY_DERIVED": ".secondaryDerived",
    "AGGREGATED": ".aggregated",
    "UNKNOWN_DEPENDENCY": ".unknownDependency",
}
INDEPENDENT_CLASSES = {"PRIMARY_ORIGIN", "INDEPENDENT_PRIMARY"}
METRIC_FIELDS = {
    "case_count": "C",
    "cases_all_verified": "COV",
    "cases_without_claims": "NOCLAIM",
    "A_r": "AR",
    "A_c": "AC",
    "claim_count": "CLAIMS",
    "claims_covered": "CLAIMCOV",
    "independent_origins": "ORIG",
    "eligible_ids_preserved": "IDS",
    "contradictions_preserved": "CONTRA",
}
METRIC_DISCREPANCY_CATEGORY = {
    "A_r": "artifact-metrics",
    "A_c": "case-metrics",
    "case_count": "case-metrics",
    "cases_all_verified": "case-metrics",
    "cases_without_claims": "case-metrics",
    "claim_count": "artifact-metrics",
    "claims_covered": "artifact-metrics",
    "independent_origins": "origin-accounting",
    "eligible_ids_preserved": "preservation",
    "contradictions_preserved": "contradiction-retention",
}

GATE_EVIDENCE_FIELDS = (
    "rowsPreserved",
    "identityConflictCount",
    "validatedCategoryCount",
    "validatedIndependentOriginCount",
    "validClusterCount",
    "invalidClusterCount",
    "invalidRelationshipCount",
    "validatedCrossSourceLinkCount",
    "evaluationAssessed",
    "entitySeparationPass",
    "falsePositiveCount",
    "manuallyAuditedCaseCount",
    "distinctEvidencedSecondReviews",
    "realPrecisionRecallAvailable",
    "resolvableDenominator",
    "artifactRecordNumerator",
    "artifactRecordDenominator",
    "artifactCaseNumerator",
    "artifactCaseDenominator",
    "humanReviewComplete",
    "appendOnlyRosterVerified",
    "redistributionApproved",
)
EMPTY_GATE_EVIDENCE = {
    **{key: False for key in GATE_EVIDENCE_FIELDS if key.endswith("Preserved")
       or key.startswith(("evaluation", "entity", "real", "human", "append", "redistribution"))},
    **{key: 0 for key in GATE_EVIDENCE_FIELDS if key not in {
        "rowsPreserved", "evaluationAssessed", "entitySeparationPass",
        "realPrecisionRecallAvailable", "humanReviewComplete",
        "appendOnlyRosterVerified", "redistributionApproved"}},
}
CAPABILITY_LEAN = {
    "Evidence aggregation": "evidenceAggregation",
    "Cross-source intelligence": "crossSourceIntelligence",
    "Case reconstruction": "caseReconstruction",
    "Entity attribution": "entityAttribution",
    "Artifact-backed reporting": "artifactBackedReporting",
    "Litigation-support evidence": "litigationSupportEvidence",
    "Roster monitoring": "rosterMonitoring",
    "Public commercial delivery": "publicCommercialDelivery",
}
MANIFEST_STRING_FIELDS = (
    "inputDatasetId", "inputDatasetVersion", "vectorVersion", "leanRulesetHash",
    "pythonRulesetVersion", "parserVersion", "graphBuilderVersion",
    "entityResolutionRulesetVersion", "developmentDatasetVersion",
    "evaluationDatasetVersion", "benchmarkDatasetVersion", "executionTimestamp",
    "conformanceResult",
)
MANIFEST_PAIR_FIELDS = ("inputHashes", "leanModuleHashes", "outputHashes", "expectedOutputHashes")
NON_SELF_OUTPUTS = (
    "case_graph.json", "entity_resolution_benchmark.json", "capability_summary.json",
    "exceptions.json", "capability_report.html", "commercial_capability_gate.json",
)
REQUIRED_OUTPUTS = (*NON_SELF_OUTPUTS, "reproducibility_manifest.json")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def local_name(path: Path) -> str:
    try:
        return path.relative_to(WORKSPACE).as_posix()
    except ValueError:
        return path.as_posix()


def canon(value: Any) -> str:
    """Subset of production canonicalization sufficient for these vectors."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def official_id(record: dict) -> str | None:
    for key in OFFICIAL_ID_KEYS:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def origin(record: Any) -> str | None:
    if not isinstance(record, dict):
        return None
    for key in ORIGIN_KEYS:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def independent_address_provenance(candidate: dict) -> bool:
    """Pre-match strict structural validation of candidate provenance.

    Production runs this before matching against registry rows. It checks the
    provenance origin against the candidate origin and origins nested in the
    candidate; the matched-registry origin check is a separate later branch.
    """
    prov = None
    for key in (
        "address_provenance",
        "independent_address_provenance",
        "address_provenance_record",
    ):
        if isinstance(candidate.get(key), dict):
            prov = candidate.get(key)
            break
    if not isinstance(prov, dict):
        return False

    source = prov.get("source_id") or prov.get("source")
    artifact = (
        prov.get("url")
        or prov.get("direct_url")
        or prov.get("artifact")
        or prov.get("artifact_path")
        or prov.get("artifact_id")
    )
    digest = prov.get("hash") or prov.get("sha256") or prov.get("digest")
    timestamp = (
        prov.get("retrieved_at")
        or prov.get("retrieval_timestamp")
        or prov.get("timestamp")
    )
    if not all(isinstance(v, str) and v.strip() for v in (source, artifact, digest, timestamp)):
        return False
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest.strip()):
        return False
    try:
        datetime.fromisoformat(timestamp.strip().replace("Z", "+00:00"))
    except ValueError:
        return False

    candidate_origin = origin(candidate)
    if candidate_origin is not None and candidate_origin == source.strip():
        return False
    for record in candidate.get("registry") or []:
        nested_origin = origin(record)
        if nested_origin and nested_origin == source.strip():
            return False
    return True


def local_candidates(candidate: dict, registry: list) -> list[dict]:
    candidate_jurisdiction = canon(candidate.get("jurisdiction"))
    candidate_name = canon(candidate.get("legal_name") or candidate.get("name"))
    candidate_address = canon(candidate.get("address"))
    out: list[dict] = []
    for record in registry:
        if not isinstance(record, dict):
            continue
        record_jurisdiction = record.get("jurisdiction")
        if record_jurisdiction is not None and not isinstance(record_jurisdiction, str):
            continue
        if (
            candidate_jurisdiction
            and record_jurisdiction not in (None, "")
            and canon(record_jurisdiction) not in ("", candidate_jurisdiction)
        ):
            continue
        record_name = canon(record.get("legal_name") or record.get("name"))
        record_dba = canon(record.get("dba_name") or record.get("trade_name"))
        name_match = bool(
            candidate_name and candidate_name in (record_name, record_dba)
        )
        address_match = bool(
            candidate_address and candidate_address == canon(record.get("address"))
        )
        if name_match or address_match:
            out.append(record)
    return out


def dba_without_bridge(candidate: dict, registry: list) -> bool:
    dba = candidate.get("dba_name") or candidate.get("trade_name")
    is_dba = bool(
        candidate.get("is_dba")
        or candidate.get("dba_only")
        or (dba and not candidate.get("legal_name"))
    )
    if not is_dba or candidate.get("legal_entity_bridge"):
        return False
    for record in registry:
        if not isinstance(record, dict):
            continue
        if (
            record.get("dba_name") == dba or record.get("trade_name") == dba
        ) and record.get("legal_entity_bridge"):
            return False
    return True


def abstract_flags(candidate: dict, registry: list, status_active: bool) -> dict:
    """Derive Lean input flags from raw production-shaped data, independently."""
    oid = official_id(candidate)
    candidate_jurisdiction = canon(candidate.get("jurisdiction"))
    candidate_name = canon(candidate.get("legal_name") or candidate.get("name"))
    candidate_address = canon(candidate.get("address"))

    official_matches = 0
    if oid and candidate_jurisdiction:
        for record in registry:
            if not isinstance(record, dict):
                continue
            if (
                str(record.get("official_id") or "").strip() == oid
                and canon(record.get("jurisdiction")) == candidate_jurisdiction
            ):
                official_matches += 1

    parent_ambiguous = bool(
        candidate.get("parent_name")
        or candidate.get("is_subsidiary")
        or candidate.get("parent_or_subsidiary_ambiguous")
    )
    for record in registry:
        if not isinstance(record, dict):
            continue
        if (
            canon(record.get("legal_name") or record.get("name")) == candidate_name
            and (record.get("parent_name") or record.get("is_subsidiary"))
        ):
            parent_ambiguous = True

    name_address_matches: list[dict] = []
    if candidate_name and candidate_address and candidate_jurisdiction:
        for record in registry:
            if not isinstance(record, dict):
                continue
            if (
                canon(record.get("legal_name") or record.get("name")) == candidate_name
                and canon(record.get("address")) == candidate_address
                and canon(record.get("jurisdiction")) == candidate_jurisdiction
            ):
                name_address_matches.append(record)

    address_conflict = False
    if candidate_name and candidate_address:
        for record in registry:
            if not isinstance(record, dict):
                continue
            if (
                canon(record.get("legal_name") or record.get("name")) == candidate_name
                and canon(record.get("jurisdiction")) in ("", candidate_jurisdiction)
            ):
                record_address = canon(record.get("address"))
                if record_address and record_address != candidate_address:
                    address_conflict = True

    candidates = local_candidates(candidate, registry)
    addresses = {
        canon(record.get("address"))
        for record in candidates
        if record.get("address")
    }
    if len(candidates) > 1 and len(addresses) > 1:
        address_conflict = True

    matched_registry = name_address_matches[0] if len(name_address_matches) == 1 else None
    registry_origin_distinct = False
    if matched_registry is not None:
        matched_origin = origin(matched_registry)
        candidate_origin = origin(candidate)
        registry_origin_distinct = bool(matched_origin) and (
            candidate_origin is None or candidate_origin != matched_origin
        )

    provenance_source = None
    for key in (
        "address_provenance",
        "independent_address_provenance",
        "address_provenance_record",
    ):
        if isinstance(candidate.get(key), dict):
            value = candidate[key].get("source_id") or candidate[key].get("source")
            if isinstance(value, str) and value.strip():
                provenance_source = value.strip()
            break
    matched_origin = origin(matched_registry)
    provenance_origin_distinct = not (
        provenance_source is not None
        and matched_origin is not None
        and provenance_source == matched_origin
    )

    is_individual = bool(
        candidate.get("is_individual")
        or candidate.get("entity_type") == "individual"
        or candidate.get("subject_type") == "natural_person"
    )

    return {
        "individual": is_individual,
        "dbaWithoutBridge": dba_without_bridge(candidate, registry),
        "officialIdPresent": bool(oid),
        "jurisdictionPresent": bool(candidate_jurisdiction),
        "officialMatchCount": official_matches,
        "parentAmbiguous": parent_ambiguous,
        "nameAddressMatchCount": len(name_address_matches),
        "addressIndependent": independent_address_provenance(candidate),
        "registryOriginDistinct": registry_origin_distinct,
        "provenanceOriginDistinct": provenance_origin_distinct,
        "addressConflict": address_conflict,
        "localCandidateCount": len(candidates),
        "statusActive": status_active,
    }


def lean_struct(flags: dict) -> str:
    parts = []
    for key in FLAG_KEYS:
        value = flags[key]
        if not isinstance(value, (bool, int)) or isinstance(value, str):
            raise TypeError(f"non-literal flag {key}: {value!r}")
        literal = "true" if value is True else "false" if value is False else str(value)
        parts.append(f"{key} := {literal}")
    return "{ " + ", ".join(parts) + " }"


def evaluate_lean(flag_sets: list[dict]) -> dict[tuple[int, str], str]:
    lake = shutil.which("lake") or str(Path.home() / ".elan/bin/lake")
    if not Path(lake).exists(): lake = None
    if lake is None:
        raise RuntimeError("lake is unavailable; no Lean conformance evaluation was performed")
    build = subprocess.run(
        [lake, "build", "EvidenceGraph"],
        cwd=LEAN_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f"lake build EvidenceGraph failed:\n{build.stdout}")

    lines = ["import EvidenceGraph", "open EvidenceGraph"]
    for index, flags in enumerate(flag_sets):
        flipped = dict(flags)
        flipped["statusActive"] = not flags["statusActive"]
        lines.append(
            f'#eval "V{index}A:" ++ EvidenceGraph.Conformance.outcomeCode '
            f"(EvidenceGraph.Conformance.decision {lean_struct(flags)})"
        )
        lines.append(
            f'#eval "V{index}B:" ++ EvidenceGraph.Conformance.outcomeCode '
            f"(EvidenceGraph.Conformance.decision {lean_struct(flipped)})"
        )

    lake_dir = LEAN_ROOT / ".lake"
    lake_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evidence-graph-conformance-", dir=lake_dir) as temp:
        report = Path(temp) / "ConformanceEval.lean"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = subprocess.run(
            [lake, "env", "lean", str(report)],
            cwd=LEAN_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"Lean conformance evaluation failed:\n{result.stdout}")

    found: dict[tuple[int, str], str] = {}
    for match in EVAL_RE.finditer(result.stdout):
        key = (int(match.group(1)), match.group(2))
        if key in found:
            raise RuntimeError(f"duplicate Lean evaluation for {key}")
        found[key] = match.group(3)
    return found


def distinct_index(values: list[Any]) -> dict[Any, int]:
    """One-based indices in first-appearance order, shared by both abstractions."""
    seen: dict[Any, int] = {}
    for value in values:
        if value is not None and value not in seen:
            seen[value] = len(seen) + 1
    return seen


def production_metric_records(raw_records: list[dict]) -> list[dict]:
    """Build production-shaped rows from the raw metric vector fields."""
    records: list[dict] = []
    for index, raw in enumerate(raw_records, 1):
        record = {
            "source_record_id": raw["source_record_id"],
            "source_id": raw["source_id"],
            "case_id": raw["case_id"],
            "case_type": raw.get("case_type", "CIVIL"),
            "event_date": raw.get("event_date", "2026-01-01"),
            "jurisdiction": raw.get("jurisdiction", "CA"),
            "county_folio": raw.get("county_folio"),
            "eligible": bool(raw["eligible"]),
            "artifact_status": raw["artifact_status"],
            "source_independence_class": raw["source_independence_class"],
            "approved_fields": {"CLAIM": raw["claim_id"]},
            "event": {"lifecycle": {"stage": "filed"}},
            "raw_artifact": f"artifact-{index}",
            "raw_artifact_sha256": "a" * 64,
            "approved_row_sha256": hashlib.sha256(f"row-{index}".encode()).hexdigest(),
        }
        conflict_ref = raw.get("contradiction_ref")
        if conflict_ref is not None:
            record["approved_row_sha256"] = hashlib.sha256(
                f"row-{conflict_ref}-{index}".encode()
            ).hexdigest()
        records.append(record)
    return records


def lean_metric_records(raw_records: list[dict]) -> list[dict]:
    """Derive abstract Lean records independently from the same raw fields."""
    sources = distinct_index([raw["source_id"] for raw in raw_records])
    case_ids = distinct_index([raw["case_id"] for raw in raw_records])
    folios = distinct_index([raw.get("county_folio") for raw in raw_records])
    claims = distinct_index([raw["claim_id"] for raw in raw_records])
    records: list[dict] = []
    for index, raw in enumerate(raw_records, 1):
        folio = raw.get("county_folio")
        split_by_folio = raw["source_id"] == "miami_dade_early_stage"
        records.append(
            {
                "id": index,
                "source": sources[raw["source_id"]],
                "caseId": case_ids[raw["case_id"]],
                "folioKey": folios[folio] if split_by_folio and folio is not None else "none",
                "eligible": bool(raw["eligible"]),
                "independence": INDEPENDENCE_LEAN[raw["source_independence_class"]],
                "artifact": ARTIFACT_LEAN[raw["artifact_status"]],
                "claimKey": claims[raw["claim_id"]],
                "conflicts": [int(k) for k in raw.get("conflicts", [])],
            }
        )
    return records


def lean_record_literal(record: dict) -> str:
    conflicts = ", ".join(str(k) for k in record["conflicts"])
    folio = "none" if record["folioKey"] == "none" else f"some {record['folioKey']}"
    return (
        "{ id := " + str(record["id"])
        + ", source := " + str(record["source"])
        + ", caseId := " + str(record["caseId"])
        + ", folioKey := " + folio
        + ", eligible := " + ("true" if record["eligible"] else "false")
        + ", independence := " + record["independence"]
        + ", artifact := " + record["artifact"]
        + ", claimKey := " + str(record["claimKey"])
        + ", conflicts := [" + conflicts + "] }"
    )


def metric_conflict_pairs(raw_records: list[dict]) -> list[tuple[int, int]]:
    return [
        (index, int(k))
        for index, raw in enumerate(raw_records, 1)
        for k in raw.get("conflicts", [])
    ]


def evaluate_metric_lean(cases: list[dict]) -> dict[int, dict[str, str]]:
    build = subprocess.run(
        [shutil.which("lake") or str(Path.home() / ".elan/bin/lake"), "build", "EvidenceGraph"],
        cwd=LEAN_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f"lake build EvidenceGraph failed:\n{build.stdout}")

    lines = ["import EvidenceGraph", "open EvidenceGraph"]
    for index, case in enumerate(cases):
        records = lean_metric_records(case.get("records") or [])
        literal = "[" + ", ".join(lean_record_literal(record) for record in records) + "]"
        pairs = metric_conflict_pairs(case.get("records") or [])
        pair_literal = "[" + ", ".join(f"({rid}, {k})" for rid, k in pairs) + "]"
        lines.append(
            f'#eval "MV{index}:" ++ EvidenceGraph.Conformance.metricCode '
            f"{literal} {pair_literal}"
        )

    lake_dir = LEAN_ROOT / ".lake"
    lake_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evidence-graph-metrics-", dir=lake_dir) as temp:
        report = Path(temp) / "MetricEval.lean"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = subprocess.run(
            [shutil.which("lake") or str(Path.home() / ".elan/bin/lake"), "env", "lean", str(report)],
            cwd=LEAN_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"Lean metric evaluation failed:\n{result.stdout}")

    found: dict[int, dict[str, str]] = {}
    for match in METRIC_EVAL_RE.finditer(result.stdout):
        index = int(match.group(1))
        if index in found:
            raise RuntimeError(f"duplicate Lean metric evaluation for MV{index}")
        fields = dict(part.split(":", 1) for part in match.group(2).split("|"))
        if set(fields) != set(METRIC_FIELDS.values()):
            raise RuntimeError(f"incomplete Lean metric snapshot for MV{index}: {fields}")
        found[index] = fields
    return found


def production_metric_snapshot(raw_records: list[dict], production: Any) -> dict:
    """Compute the same snapshot from approved production graph functions."""
    records = production_metric_records(raw_records)
    clusters = production.build_case_clusters(records)
    claims = production.build_material_claims(records, clusters)
    metrics = production.compute_artifact_metrics(records, clusters, claims)
    refs = {
        tuple(ref)
        for cluster in clusters
        for ref in cluster.get("source_record_refs") or []
        if isinstance(ref, (list, tuple)) and len(ref) == 2
    }
    eligible_ids_preserved = all(
        (record["source_id"], record["source_record_id"]) in refs
        for record in records
        if record["eligible"]
    )
    contradiction_refs = {
        record["source_record_id"]
        for index, raw in enumerate(raw_records, 1)
        if raw.get("conflicts")
        for record in records[index - 1 : index]
    }
    contradictions_preserved = all(
        any(cluster.get("contradictions") for cluster in clusters
            if (record["source_id"], record["source_record_id"]) in refs)
        for record in records
        if record["source_record_id"] in contradiction_refs
    )
    return {
        "case_count": metrics["case_count"],
        "cases_all_verified": metrics["cases_with_all_verified_artifacts"],
        "cases_without_claims": metrics["cases_without_material_claims"],
        "claim_count": metrics["material_claim_count"],
        "claims_covered": metrics["material_claims_covered_count"],
        "A_r": metrics["A_r"],
        "A_c": metrics["A_c"],
        "independent_origins": len(
            {
                record["source_id"]
                for record in records
                if record["source_independence_class"] in INDEPENDENT_CLASSES
            }
        ),
        "eligible_ids_preserved": eligible_ids_preserved,
        "contradictions_preserved": contradictions_preserved,
    }


def ratio_equal(expected: str, actual: Any) -> bool:
    """Compare exact rational strings with exact or rounded production ratios."""
    try:
        left = Fraction(str(expected))
    except (ValueError, ZeroDivisionError):
        return False
    if isinstance(actual, str):
        try:
            return left == Fraction(actual)
        except (ValueError, ZeroDivisionError):
            return False
    return left == Fraction(float(actual)).limit_denominator(1000)


def values_equal(field: str, expected: Any, actual: Any) -> bool:
    if field in ("A_r", "A_c"):
        return ratio_equal(expected, actual)
    return expected == actual


def lean_snapshot(fields: dict[str, str]) -> dict:
    return {
        "case_count": int(fields["C"]),
        "cases_all_verified": int(fields["COV"]),
        "cases_without_claims": int(fields["NOCLAIM"]),
        "claim_count": int(fields["CLAIMS"]),
        "claims_covered": int(fields["CLAIMCOV"]),
        "A_r": fields["AR"],
        "A_c": fields["AC"],
        "independent_origins": int(fields["ORIG"]),
        "eligible_ids_preserved": fields["IDS"] == "true",
        "contradictions_preserved": fields["CONTRA"] == "true",
    }


def production_constant(path: Path, name: str) -> str:
    match = re.search(rf'^{name}\s*=\s*"([^"]+)"', path.read_text(encoding="utf-8"), re.M)
    if match is None:
        raise RuntimeError(f"missing production constant {name} in {path}")
    return match.group(1)


def manifest_structurally_complete(manifest: dict) -> bool:
    required_strings = (
        "vector_version",
        "lean_ruleset_hash",
        "python_ruleset_version",
        "parser_version",
        "graph_builder_version",
        "entity_resolution_ruleset_version",
        "development_dataset_version",
        "evaluation_dataset_version",
        "benchmark_dataset_version",
        "execution_timestamp",
        "conformance_result",
        "input_dataset_id",
        "input_dataset_version",
    )
    for key in required_strings:
        value = manifest.get(key)
        if not isinstance(value, str) or not value:
            return False
    for key in (
        "input_hashes", "lean_module_hashes", "theorem_refs", "vectors",
        "metric_vectors", "gate_vectors", "manifest_vectors", "discrepancies",
    ):
        if not isinstance(manifest.get(key), list):
            return False
    if not manifest["input_hashes"] or not manifest["lean_module_hashes"]:
        return False
    if not manifest["theorem_refs"] or not manifest["vectors"]:
        return False
    if not manifest["metric_vectors"] or not manifest["gate_vectors"]:
        return False
    if not manifest["manifest_vectors"]:
        return False
    output_files = manifest.get("output_files") or []
    output_hashes = manifest.get("output_hashes") or []
    if not output_files or not output_hashes:
        return False
    for filename in output_files:
        if not any(
            entry.get("path") == filename
            and isinstance(entry.get("sha256"), str)
            and entry["sha256"]
            for entry in output_hashes
        ):
            return False
    return True


def lean_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def lean_pair_list(pairs: list[dict]) -> str:
    entries = []
    for pair in pairs:
        entries.append(f"({lean_string(str(pair['path']))}, {lean_string(str(pair['sha256']))})")
    return "[" + ", ".join(entries) + "]"


def gate_evidence_literal(evidence: dict) -> str:
    parts = []
    for key in GATE_EVIDENCE_FIELDS:
        value = evidence[key]
        if isinstance(value, bool):
            literal = "true" if value else "false"
        elif isinstance(value, int) and not isinstance(value, bool):
            literal = str(value)
        else:
            raise TypeError(f"non-literal gate evidence {key}: {value!r}")
        parts.append(f"{key} := {literal}")
    return "{ " + ", ".join(parts) + " }"


def evaluate_gate_lean(cases: list[dict]) -> dict[int, str]:
    build = subprocess.run(
        [shutil.which("lake") or str(Path.home() / ".elan/bin/lake"), "build", "EvidenceGraph"],
        cwd=LEAN_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f"lake build EvidenceGraph failed:\n{build.stdout}")
    lines = ["import EvidenceGraph", "open EvidenceGraph"]
    for index, case in enumerate(cases):
        cap = CAPABILITY_LEAN[case["capability"]]
        evidence = {**EMPTY_GATE_EVIDENCE, **(case.get("evidence") or {})}
        lines.append(
            f'#eval "GV{index}:" ++ EvidenceGraph.CommercialGates.gateStatusCode '
            f"(EvidenceGraph.CommercialGates.productionGateStatus "
            f".{cap} {gate_evidence_literal(evidence)})"
        )
    lake_dir = LEAN_ROOT / ".lake"
    lake_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evidence-graph-gates-", dir=lake_dir) as temp:
        report = Path(temp) / "GateEval.lean"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = subprocess.run(
            [shutil.which("lake") or str(Path.home() / ".elan/bin/lake"), "env", "lean", str(report)],
            cwd=LEAN_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"Lean gate evaluation failed:\n{result.stdout}")
    found: dict[int, str] = {}
    for match in GATE_EVAL_RE.finditer(result.stdout):
        index = int(match.group(1))
        if index in found:
            raise RuntimeError(f"duplicate Lean gate evaluation for GV{index}")
        found[index] = match.group(2)
    return found


def production_gate_status(case: dict, production_graph: Any) -> str:
    payload = case.get("production") or {}
    outputs = {"case_graph": {
        "case_clusters": payload.get("clusters") or [],
        "source_records": payload.get("records") or [],
        "candidate_links": payload.get("links") or [],
    }}
    metrics = {
        "input_row_count": payload.get("input_row_count"),
        "source_record_count": payload.get("source_record_count"),
        "conflicting_identity_count": payload.get("conflicting_identity_count", 0),
    }
    artifact_metrics = {"A_r": payload.get("A_r", 0.0), "A_c": payload.get("A_c", 0.0)}
    benchmark = {
        "evaluation": payload.get("evaluation") or {},
        "entity_level_separation": payload.get("entity_level_separation") or {},
    }
    gate = production_graph.compute_gates(outputs, {}, metrics, artifact_metrics, benchmark, 0)
    for entry in gate["capabilities"]:
        if entry["capability"] == case["capability"]:
            return entry["status"]
    raise RuntimeError(f"missing production gate for {case['capability']}")


def base_manifest_vector() -> dict:
    hashes = [{"path": name, "sha256": f"h{index}"}
              for index, name in enumerate(NON_SELF_OUTPUTS, 1)]
    return {
        "inputDatasetId": "final-v9",
        "inputDatasetVersion": "v9",
        "inputHashes": [{"path": "vectors.json", "sha256": "a"},
                       {"path": "check.py", "sha256": "b"}],
        "vectorVersion": VECTOR_VERSION,
        "leanRulesetHash": "lean-ruleset",
        "leanModuleHashes": [{"path": "EvidenceGraph/Types.lean", "sha256": "c"},
                            {"path": "EvidenceGraph/Conformance.lean", "sha256": "d"}],
        "pythonRulesetVersion": "entity-resolution-1.0.0",
        "parserVersion": "parser-1.0.0",
        "graphBuilderVersion": "evidence-graph-builder-1.0.0",
        "entityResolutionRulesetVersion": "entity-resolution-1.0.0",
        "developmentDatasetVersion": "dev-1",
        "evaluationDatasetVersion": "eval-1",
        "benchmarkDatasetVersion": "benchmark-1",
        "executionTimestamp": "2026-11-28T00:00:00+00:00",
        "conformanceResult": "PASS",
        "outputFiles": list(REQUIRED_OUTPUTS),
        "outputHashes": [dict(entry) for entry in hashes],
        "expectedOutputHashes": [dict(entry) for entry in hashes],
        "theoremRefs": ["EvidenceGraph.CommercialGates.gate_vectors_match_production_semantics"],
        "discrepancies": [],
    }


def manifest_vector_literal(manifest: dict) -> str:
    parts = []
    for key in MANIFEST_STRING_FIELDS:
        parts.append(f"{key} := {lean_string(manifest[key])}")
    for key in MANIFEST_PAIR_FIELDS:
        parts.append(f"{key} := {lean_pair_list(manifest[key])}")
    parts.append(f"outputFiles := [{', '.join(lean_string(f) for f in manifest['outputFiles'])}]")
    parts.append(
        "theoremRefs := [" + ", ".join(lean_string(r) for r in manifest["theoremRefs"]) + "]"
    )
    discrepancies = ", ".join(
        "⟨" + ", ".join(lean_string(str(d[key])) for key in ("vectorId", "category", "detail")) + "⟩"
        for d in manifest["discrepancies"]
    )
    parts.append(f"discrepancies := [{discrepancies}]")
    return "{ " + ", ".join(parts) + " }"


def evaluate_manifest_lean(cases: list[dict]) -> dict[int, str]:
    build = subprocess.run(
        [shutil.which("lake") or str(Path.home() / ".elan/bin/lake"), "build", "EvidenceGraph"],
        cwd=LEAN_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f"lake build EvidenceGraph failed:\n{build.stdout}")
    lines = ["import EvidenceGraph", "open EvidenceGraph"]
    for index, (_, manifest, _) in enumerate(cases):
        lines.append(
            f'#eval "MX{index}:" ++ EvidenceGraph.Conformance.manifestCompleteCode '
            f"{manifest_vector_literal(manifest)}"
        )
    lake_dir = LEAN_ROOT / ".lake"
    lake_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="evidence-graph-manifests-", dir=lake_dir) as temp:
        report = Path(temp) / "ManifestEval.lean"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = subprocess.run(
            [shutil.which("lake") or str(Path.home() / ".elan/bin/lake"), "env", "lean", str(report)],
            cwd=LEAN_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"Lean manifest evaluation failed:\n{result.stdout}")
    found: dict[int, str] = {}
    for match in MANIFEST_EVAL_RE.finditer(result.stdout):
        index = int(match.group(1))
        if index in found:
            raise RuntimeError(f"duplicate Lean manifest evaluation for MX{index}")
        found[index] = match.group(2)
    return found


def safe_sha_file(path: Path) -> str:
    try:
        return sha256_file(path)
    except OSError:
        return ""


def main() -> int:
    failures: list[str] = []
    discrepancies: list[dict] = []

    def note(vector_id: str, category: str, detail: str) -> None:
        failures.append(f"{vector_id}: {detail}")
        discrepancies.append(
            {"vector_id": vector_id, "category": category, "detail": detail}
        )

    payload: dict = {}
    metric_payload: dict = {}
    gate_payload: dict = {}
    manifest_payload: dict = {}
    vector_results: list[dict] = []
    metric_results: list[dict] = []
    gate_results: list[dict] = []
    manifest_results: list[dict] = []
    covered: set[str] = set()
    ruleset_version = ""
    graph_version = ""
    builder_version = ""
    lean_hash = ""
    production_graph: Any = None

    try:
        payload = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
        metric_payload = json.loads(METRIC_VECTORS_PATH.read_text(encoding="utf-8"))
        gate_payload = json.loads(GATE_VECTORS_PATH.read_text(encoding="utf-8"))
        manifest_payload = json.loads(MANIFEST_VECTORS_PATH.read_text(encoding="utf-8"))
        for name, source in (
            ("vectors.json", payload),
            ("metric_vectors.json", metric_payload),
            ("gate_vectors.json", gate_payload),
            ("manifest_vectors.json", manifest_payload),
        ):
            if source.get("vector_version") != VECTOR_VERSION:
                note(name, "vector-version",
                     f"vector version {source.get('vector_version')!r} != {VECTOR_VERSION!r}")

        cases = payload.get("cases") or []
        metric_cases = metric_payload.get("cases") or []
        if not cases:
            note("vectors.json", "vector-coverage", "no resolution conformance vectors")
        if not metric_cases:
            note("metric_vectors.json", "vector-coverage", "no metric conformance vectors")

        sys.path.insert(0, str(PROD_ROOT.parent))
        sys.path.insert(0, str(PROD_ROOT))
        from entity_resolution import OUTCOMES, RULESET_VERSION, resolve_entity
        import evidence_graph as production_graph

        ruleset_version = RULESET_VERSION
        production_graph_path = PROD_ROOT / "evidence_graph.py"
        graph_version = production_constant(production_graph_path, "GRAPH_VERSION")
        builder_version = production_constant(production_graph_path, "BUILDER_VERSION")

        flag_sets: list[dict] = []
        for case in cases:
            case_id = case.get("id", "<unnamed>")
            candidate = case.get("candidate") or {}
            registry = case.get("registry") or []
            status_active = bool(case.get("status_active", True))
            expected_tier = case.get("expected_tier")
            expected_flags = case.get("expected_flags") or {}

            derived = abstract_flags(candidate, registry, status_active)
            if derived != expected_flags:
                note(
                    case_id,
                    "abstractor",
                    "abstract flags mismatch\n"
                    f"  derived:  {json.dumps(derived, sort_keys=True)}\n"
                    f"  expected: {json.dumps(expected_flags, sort_keys=True)}",
                )
            if set(derived) != set(FLAG_KEYS):
                note(case_id, "abstractor", "abstract flag keys are incomplete")

            resolution = resolve_entity(candidate, registry)
            production_tier = resolution.tier
            if production_tier != expected_tier:
                note(
                    case_id,
                    "resolution-production",
                    f"production tier {production_tier!r} != expected {expected_tier!r}",
                )
            if not resolution.status_neutral:
                note(case_id, "resolution-status", "production status is not neutral")
            flag_sets.append(derived)
            vector_results.append(
                {
                    "id": case_id,
                    "expected_tier": expected_tier,
                    "expected_flags": expected_flags,
                    "derived_flags": derived,
                    "production_tier": production_tier,
                    "production_rationale": resolution.rationale,
                }
            )

        covered = set(result["expected_tier"] for result in vector_results)
        if covered != set(OUTCOMES):
            note(
                "vectors.json",
                "resolution-coverage",
                "outcome coverage incomplete: "
                f"missing={sorted(set(OUTCOMES) - covered)} extra={sorted(covered - set(OUTCOMES))}",
            )

        try:
            lean_results = evaluate_lean(flag_sets)
        except (RuntimeError, OSError) as exc:
            note("resolution", "lean-evaluation", str(exc))
            lean_results = {}

        for index, result in enumerate(vector_results):
            original = lean_results.get((index, "A"))
            flipped = lean_results.get((index, "B"))
            expected = result["expected_tier"]
            if original is None or flipped is None:
                note(result["id"], "lean-evaluation", "missing Lean evaluation")
                continue
            if original != expected:
                note(result["id"], "resolution-lean",
                     f"Lean tier {original!r} != expected {expected!r}")
            if flipped != expected:
                note(result["id"], "resolution-status",
                     f"status-flipped Lean tier {flipped!r} != expected {expected!r}")
            result["lean_tier"] = original
            result["lean_tier_status_flipped"] = flipped

        for case in metric_cases:
            case_id = case.get("id", "<unnamed>")
            expected = case.get("expected") or {}
            raw_records = case.get("records") or []
            production = production_metric_snapshot(raw_records, production_graph)
            entry = {"id": case_id, "expected": expected, "production": production}
            for field, value in expected.items():
                if field not in METRIC_FIELDS:
                    note(case_id, "vector-schema", f"unknown expected metric field {field!r}")
                    continue
                if field not in production:
                    note(case_id, METRIC_DISCREPANCY_CATEGORY[field],
                         f"missing production field {field!r}")
                elif not values_equal(field, value, production[field]):
                    note(case_id, METRIC_DISCREPANCY_CATEGORY[field],
                         f"production {field} {production[field]!r} != expected {value!r}")
            metric_results.append(entry)

        try:
            lean_metrics = evaluate_metric_lean(metric_cases)
        except (RuntimeError, OSError) as exc:
            note("metrics", "lean-evaluation", str(exc))
            lean_metrics = {}

        for index, entry in enumerate(metric_results):
            fields = lean_metrics.get(index)
            if fields is None:
                note(entry["id"], "lean-evaluation", "missing Lean metric evaluation")
                continue
            lean = lean_snapshot(fields)
            entry["lean"] = lean
            for field, value in entry["expected"].items():
                if field not in lean:
                    continue
                if not values_equal(field, value, lean[field]):
                    note(entry["id"], METRIC_DISCREPANCY_CATEGORY[field],
                         f"Lean {field} {lean[field]!r} != expected {value!r}")

        gate_cases = gate_payload.get("cases") or []
        if not gate_cases:
            note("gate_vectors.json", "vector-coverage", "no gate conformance vectors")
        try:
            lean_gates = evaluate_gate_lean(gate_cases)
        except (RuntimeError, OSError, KeyError, TypeError) as exc:
            note("gates", "lean-evaluation", str(exc))
            lean_gates = {}
        for index, case in enumerate(gate_cases):
            case_id = case.get("id", f"GV{index}")
            expected = case.get("expected_status")
            if case.get("capability") not in CAPABILITY_LEAN:
                note(case_id, "gate-schema", f"unknown capability {case.get('capability')!r}")
                continue
            evidence = {**EMPTY_GATE_EVIDENCE, **(case.get("evidence") or {})}
            if set(evidence) != set(GATE_EVIDENCE_FIELDS):
                note(case_id, "gate-schema", "gate evidence fields are incomplete")
            prod_status = production_gate_status(case, production_graph)
            lean_status = lean_gates.get(index)
            if prod_status != expected:
                note(case_id, "gate-production",
                     f"production status {prod_status!r} != expected {expected!r}")
            if lean_status != expected:
                note(case_id, "gate-lean",
                     f"Lean status {lean_status!r} != expected {expected!r}")
            gate_results.append({
                "id": case_id,
                "capability": case["capability"],
                "evidence": evidence,
                "expected_status": expected,
                "production_status": prod_status,
                "lean_status": lean_status,
            })

        manifest_cases: list[tuple[str, dict, bool | None]] = []
        for index, case in enumerate(manifest_payload.get("cases") or []):
            case_id = case.get("id", f"MX{index}")
            manifest = base_manifest_vector()
            overrides = case.get("overrides") or {}
            for key, value in overrides.items():
                if key == "dropOutputHash":
                    manifest["outputHashes"] = [entry for entry in manifest["outputHashes"]
                                                if entry["path"] != value]
                elif key == "staleExpectedHash":
                    manifest["expectedOutputHashes"] = [
                        {"path": entry["path"],
                         "sha256": "stale" if entry["path"] == value else entry["sha256"]}
                        for entry in manifest["expectedOutputHashes"]
                    ]
                else:
                    manifest[key] = value
            manifest_cases.append((case_id, manifest, case.get("expected_complete")))
        if not manifest_cases:
            note("manifest_vectors.json", "vector-coverage", "no manifest conformance vectors")
        try:
            lean_manifests = evaluate_manifest_lean(manifest_cases)
        except (RuntimeError, OSError, KeyError, TypeError) as exc:
            note("manifest-vectors", "lean-evaluation", str(exc))
            lean_manifests = {}
        for index, (case_id, manifest, expected) in enumerate(manifest_cases):
            actual_code = lean_manifests.get(index)
            actual = None if actual_code is None else actual_code == "COMPLETE"
            if actual is None:
                note(case_id, "manifest-lean", "missing Lean manifest evaluation")
            elif expected is None or actual != expected:
                note(case_id, "manifest-lean",
                     f"Lean completeness {actual!r} != expected {expected!r}")
            manifest_results.append({
                "id": case_id,
                "expected_complete": expected,
                "lean_complete": actual,
                "manifest": manifest,
            })

        lean_files = sorted(
            [LEAN_ROOT / "EvidenceGraph.lean", *LEAN_ROOT.glob("EvidenceGraph/*.lean")]
        )
        lean_hash = sha256_bytes(
            b"".join(
                local_name(path).encode("utf-8") + b"\n" + path.read_bytes()
                for path in lean_files
            )
        )
    except Exception as exc:  # preserve a discrepancy manifest for every failure
        note("checker", "exception", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    try:
        lean_files = sorted(
            [LEAN_ROOT / "EvidenceGraph.lean", *LEAN_ROOT.glob("EvidenceGraph/*.lean")]
        )
        production_graph_path = PROD_ROOT / "evidence_graph.py"
        checker_path = HERE / "check.py"
        checked_files = [
            VECTORS_PATH, METRIC_VECTORS_PATH, GATE_VECTORS_PATH, MANIFEST_VECTORS_PATH,
            checker_path, *lean_files,
            PROD_ROOT / "entity_resolution.py", production_graph_path,
        ]
        input_hashes = [{"path": local_name(path), "sha256": safe_sha_file(path)}
                        for path in checked_files]
        output_files = ["vectors.json", "metric_vectors.json", "gate_vectors.json",
                        "manifest_vectors.json", "check.py"]
        output_paths = [VECTORS_PATH, METRIC_VECTORS_PATH, GATE_VECTORS_PATH,
                        MANIFEST_VECTORS_PATH, checker_path]
        output_hashes = [{"path": name, "sha256": safe_sha_file(path)}
                         for name, path in zip(output_files, output_paths)]
        dev_version = ""
        ev_version = ""
        try:
            dev_version = str(json.loads((PROD_ROOT / "benchmark_cases.json").read_text())
                              .get("dataset_version", ""))
            ev_version = str(json.loads((PROD_ROOT / "evaluation_cases.json").read_text())
                             .get("dataset_version", ""))
        except (OSError, ValueError, AttributeError):
            pass
        parser_version = production_constant(
            PROD_ROOT / "official_source_adapter.py", "PARSER_VERSION") if ruleset_version else ""
        manifest = {
            "version": 1,
            "vector_version": VECTOR_VERSION,
            "lean_ruleset_hash": lean_hash,
            "python_ruleset_version": ruleset_version,
            "input_dataset_id": "industrial_power_showcase_final_v9",
            "input_dataset_version": "v9",
            "parser_version": parser_version,
            "graph_builder_version": builder_version,
            "entity_resolution_ruleset_version": ruleset_version,
            "development_dataset_version": dev_version,
            "evaluation_dataset_version": ev_version,
            "benchmark_dataset_version": dev_version,
            "graph_version": graph_version,
            "builder_version": builder_version,
            "execution_timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "conformance_result": "PENDING",
            "discrepancies": [],
            "input_hashes": input_hashes,
            "lean_module_hashes": [
                {"path": local_name(path), "sha256": safe_sha_file(path)}
                for path in lean_files
            ],
            "output_files": output_files,
            "output_hashes": output_hashes,
            "theorem_refs": list(THEOREM_REFS),
            "vector_count": (len(vector_results) + len(metric_results)
                             + len(gate_results) + len(manifest_results)),
            "resolution_vector_count": len(vector_results),
            "metric_vector_count": len(metric_results),
            "gate_vector_count": len(gate_results),
            "manifest_vector_count": len(manifest_results),
            "vector_families": [
                "resolution", "preservation", "origin-accounting",
                "contradiction-retention", "artifact-metrics", "case-metrics",
                "capability-gates", "manifest-completeness",
            ],
            "outcome_coverage": sorted(covered),
            "vectors": vector_results,
            "metric_vectors": metric_results,
            "gate_vectors": gate_results,
            "manifest_vectors": manifest_results,
            "trust_boundary": {
                "rule_invariants_only": True,
                "registry_truth": False,
                "legal_identity": False,
                "document_authenticity": False,
                "assumed_source_independence": False,
                "benchmark_label_correctness": False,
                "total_python_verification": False,
            },
            "limitations": list(LIMITATIONS),
        }
    except Exception as exc:
        note("manifest", "exception", f"{type(exc).__name__}: {exc}")
        manifest = {
            "version": 1,
            "vector_version": VECTOR_VERSION,
            "lean_ruleset_hash": "",
            "python_ruleset_version": ruleset_version,
            "input_dataset_id": "industrial_power_showcase_final_v9",
            "input_dataset_version": "v9",
            "parser_version": "",
            "graph_builder_version": "",
            "entity_resolution_ruleset_version": "",
            "development_dataset_version": "",
            "evaluation_dataset_version": "",
            "benchmark_dataset_version": "",
            "execution_timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "conformance_result": "FAIL",
            "discrepancies": [],
            "input_hashes": [],
            "lean_module_hashes": [],
            "output_files": [],
            "output_hashes": [],
            "theorem_refs": list(THEOREM_REFS),
            "vector_count": 0,
            "resolution_vector_count": 0,
            "metric_vector_count": 0,
            "gate_vector_count": 0,
            "manifest_vector_count": 0,
            "vector_families": [],
            "outcome_coverage": [],
            "vectors": [],
            "metric_vectors": [],
            "gate_vectors": [],
            "manifest_vectors": [],
            "trust_boundary": {"rule_invariants_only": True, "total_python_verification": False},
            "limitations": list(LIMITATIONS),
        }

    if not manifest_structurally_complete(manifest):
        note("manifest", "manifest", "structurally incomplete")
    manifest["discrepancies"] = discrepancies
    manifest["conformance_result"] = "FAIL" if discrepancies else "PASS"

    try:
        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        written = True
    except OSError as exc:
        print(f"FAIL: cannot write failure manifest {MANIFEST_PATH}: {exc}")
        written = False

    if failures:
        print("conformance: FAIL")
        for failure in failures:
            print(f"  {failure}")
        print(f"  {len(discrepancies)} discrepancy record(s) written to {MANIFEST_PATH}"
              if written else "  manifest could not be written")
        return 1
    print(
        f"conformance: PASS ({len(vector_results)} resolution vectors, "
        f"{len(metric_results)} metric vectors, {len(gate_results)} gate vectors, "
        f"{len(manifest_results)} manifest vectors, {len(THEOREM_REFS)} theorem refs, "
        f"0 discrepancies, manifest {MANIFEST_PATH})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
