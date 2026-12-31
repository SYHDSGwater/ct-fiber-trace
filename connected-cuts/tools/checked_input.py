"""Cross-check the public contact list before allowing witness-only planning."""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from grid import conflicts


def bound_pairs(trace, surface):
    trace = Path(trace)
    meta = json.loads((trace / "provenance.json").read_bytes())
    raw = (trace / "witness.json").read_bytes()
    w = json.loads(raw)
    if w["segment"] != meta["segment"] or w["schema"] != "windcheck_topology_benchmark/v1#witness":
        raise ValueError("The contact list and input are from different cases")
    tri = int(2 * surface.ok.sum())
    counts = []
    for key in ("d0", "d1"):
        record = w["bound_to_certificate_census_before"][key]
        if record["triangles"] != tri or record["transverse"] != w["n_contacts_per_diagonal"][key]:
            raise ValueError("Wrong support or an incomplete contact count")
        counts.append(record["transverse"])
    if w["n_contacts_total"] != sum(counts):
        raise ValueError("Inconsistent contact sum")
    if sum(counts):
        with np.load(trace / "witness.npz", allow_pickle=False) as f:
            d = f["diagonal"]
            if (
                d.ndim != 1
                or len(d) != sum(counts)
                or any((d == i).sum() != n for i, n in enumerate(counts))
            ):
                raise ValueError("Missing one of the measured face groups")
            for key in ("tri1", "tri2"):
                a = f[key]
                if a.shape != d.shape or not np.isin(a, (0, 1)).all():
                    raise ValueError("Invalid face labels")
    elif (trace / "witness.npz").exists():
        raise ValueError("Unexpected conflict payload on an empty input")
    return conflicts(trace, surface)
