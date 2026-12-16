# Evidence Graph conformance package

Run from this directory:

```sh
python3 check.py
```

`check.py` compares three independent views for every vector in `vectors.json`:

1. the approved production `resolve_entity` outcome from
   `solar_leads/commercial/entity_resolution.py`;
2. abstract `ResolutionInput` flags recomputed locally from the raw
   candidate/registry data and checked against the recorded flags;
3. the compiled Lean kernel outcome obtained through `lake env lean` and
   `EvidenceGraph.Conformance.outcomeCode`.

It also evaluates each vector with `statusActive` flipped to exercise executable
status neutrality. `manifest.json` is written only when all comparisons pass; it
records hashes, versions, theorem references, the per-vector comparison, and the
trust boundary.

This is finite conformance evidence, not total verification of the Python
implementation. Registry truth, legal identity, document authenticity,
world-source independence, and benchmark-label correctness remain outside scope.
