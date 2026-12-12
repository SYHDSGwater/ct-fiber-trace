"""Cross-check CT Fiber Trace exports with a pinned Villa Python reader.

Reads from the local transfer cache only if --transfer is given. The emitted
file then contains private scan-derived geometry. Do not redistribute it.
See study/INTEROP.md for setup and the corresponding native check.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctfiber.api import trace_chain
from ctfiber.example import phantom
from ctfiber.export import control_indices, proposal
from ctfiber.frames import Frame
from transfer_data import SOURCES, cases

PYTHON_SHA = "60488358e5bcb0ec2aedf9f180c0d098204632b6876dc2e5e1729e89a0949852"


def pinned_parser():
    module = find_spec("vc3d_fiber_format")
    if not module or not module.origin:
        raise ValueError("Set PYTHONPATH to the pinned checkout's vesuvius/src folder")
    raw = Path(module.origin).read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != PYTHON_SHA:
        raise ValueError("Unexpected vc3d_fiber_format revision. See study/INTEROP.md")
    from vc3d_fiber_format import parse_vc3d_fiber_format

    return parse_vc3d_fiber_format


def samples(folder):
    image, paths = phantom()
    for c in paths:
        for rev in (False, True):
            clicks = c.reference[[0, 64, -1]]
            if rev:
                clicks = clicks[::-1]
            for scale, origin in ((1, (0, 0, 0)), (4, (31, 27, 13))):
                yield "phantom", image, clicks, Frame(
                    scale, "synthetic" if scale > 1 else None
                ), origin
    if folder:
        for source, cfg in SOURCES.items():
            volume, links = cases(folder, source)
            for c in links:
                yield source, volume, c.endpoints, Frame(4, cfg.uuid), (0, 0, 0)


def check(parse, volume, clicks, frame, origin, learned):
    points, spans = trace_chain(volume, clicks, learned=learned)
    doc = proposal(points, clicks, origin, grid=frame)
    expected_indices = np.cumsum([0] + [len(v.points) - 1 for v in spans]).tolist()
    if expected_indices != control_indices(doc):
        raise ValueError("Mismatch between span lengths and control positions")
    parsed = parse(json.loads(json.dumps(doc, allow_nan=False)))
    if (
        parsed.version != 4
        or parsed.metadata["uuid"] != doc["uuid"]
        or any(s is not None for s in parsed.control_point_segments)
    ):
        raise ValueError("Unexpected metadata or version")
    for xyz, local in [(parsed.line_points_xyz, points), (parsed.control_points_xyz, clicks)]:
        expected = ((np.asarray(local) + origin) * frame.base_step)[:, ::-1]
        np.testing.assert_array_equal(np.asarray(xyz), expected)
    if frame.volume_id:
        if parsed.metadata["coordinates"] != {"scale_factor": 1, "volume_uuid": frame.volume_id}:
            raise ValueError("Incorrect output coordinate binding")
    return dict(fiber=doc, indices=expected_indices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New local .jsonl file for tools/interop.cpp")
    p.add_argument("--transfer", type=Path, help="Optional full local cache from transfer_data.py")
    args = p.parse_args()
    parse = pinned_parser()
    counts = {}
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        for source, image, controls, frame, origin in samples(args.transfer):
            for learned in (False, True):
                record = check(parse, image, controls, frame, origin, learned)
                out.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                counts.setdefault(source, np.zeros(3, dtype=int))
                counts[source] += np.asarray(
                    [1, len(record["fiber"]["line_points"]), len(controls)]
                )
    for name, row in counts.items():
        print(name, *row.tolist())
    print("Checked proposals, vertices, controls", *np.sum(list(counts.values()), axis=0).tolist())


if __name__ == "__main__":
    main()
