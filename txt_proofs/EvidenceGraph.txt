import Mathlib

import EvidenceGraph.Types
import EvidenceGraph.Preservation
import EvidenceGraph.Resolution
import EvidenceGraph.Metrics
import EvidenceGraph.CommercialGates
import EvidenceGraph.Conformance

/-!
# Evidence graph rule kernel

Read-only finite decision model for the approved evidence-graph rules. The
kernel proves rule invariants only: record preservation, verified-match
evidence, ambiguity preservation, independent-origin accounting, visible
contradictions, exact artifact denominators, gate obligations, and manifest
completeness. It does not prove registry truth, real legal identity, document
authenticity, assumed source independence, benchmark-label correctness, or the
correctness of the entire Python implementation.
-/
