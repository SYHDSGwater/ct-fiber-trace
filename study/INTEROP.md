# Can the other tools read the proposed geometry?

**Yes, at the reader level.** We tested both the
[Villa Python reader](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vc3d_fiber_format/__init__.py)
and the
[native C++ reader](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/volume-cartographer/core/include/vc/fiber_tracer/FiberJson.hpp)
at commit `f182f60bde294c50583515b7a1e97e44386af848`.
The checks use the real parsers, including the native function that maps each
control point to an exact vertex in the line. The graphical editor, object
store ingestion and spiral fitting were outside this test.

| Source | Proposals | Vertices | Controls | Accepted by both |
|---|---:|---:|---:|---:|
| Synthetic | 24 | 1,152 | 72 | 24 |
| PHerc. 0332 | 86 | 2,257 | 172 | 86 |
| PHerc. Paris 4 | 94 | 2,819 | 188 | 94 |
| **Total** | **204** | **6,228** | **432** | **204** |

The synthetic test takes three fibers, adds a central control, traces
in both directions, uses two coordinate frames and runs both solvers.
The other rows use one two-click span per qualifying file in the
[transfer test](../TRANSFER.md), fitted by both solvers. No changes to
the model, reference cases or measured geometry were made for this check.
The counts are format checks. They provide no new evidence of accuracy.

The Python check serializes and parses each document, compares every
coordinate to an independently transformed array, checks the metadata,
and writes a local stream for C++. The native check runs
`parseVc3dFiberJson` and `vc3dControlPointLineIndices`. Indices must match
the cumulative output lengths of the component spans. The output is an
open line bounded by the outer controls. Missing UUID, a slightly shifted
control and an out-of-order pair were each rejected in separate negative
checks. The harness also rejected a deliberately incorrect index.

## Use the checks

From the source directory, set `VILLA` to an existing trusted checkout of
the revision above. The optional check needs its Python format module,
the VC3D and object store headers, a C++20 compiler, OpenCV core headers
and nlohmann/json. These are separate dependencies under their own terms.
Our run used g++ 13.3, OpenCV 4.6.0 headers and nlohmann/json 3.11.3.
The Python reader's normalized SHA-256 is checked before import.
A normal tracing installation does not require any of these tools.

In a POSIX shell choose an unused directory and adjust the include path
for OpenCV on your machine.

```sh
mkdir -p work/interop
PYTHONPATH="$VILLA/vesuvius/src" python tools/interop.py work/interop/phantom.jsonl
g++ -std=c++20 -O1 -I"$VILLA/volume-cartographer/core/include" \
  -I"$VILLA/vc_object_store/include" -isystem /usr/include/opencv4 \
  tools/interop.cpp -o work/interop/check-fiber
work/interop/check-fiber < work/interop/phantom.jsonl
```

Expect 24 proposals, 1,152 vertices and 72 controls. If the
[full transfer cache](../REPRODUCE.md) is already available, include the
private scan-derived proposals with

```sh
PYTHONPATH="$VILLA/vesuvius/src" python tools/interop.py work/interop/all.jsonl --transfer work/transfer
work/interop/check-fiber < work/interop/all.jsonl
```

Keep `all.jsonl` local. See the [data terms](https://dl.ash2txt.org/LICENSE.txt).
The files contain geometry and expected indices. UUIDs are fresh on each
run. No external source, header or scan-derived proposal is bundled here.

## What the export means

An exported v4 fiber records geometry with a new identifier. Its controls
have no native tracing or Lasagna segment provenance. Some upstream readers
have a legacy optimization-mode default when the field is absent. Do not
infer a native trace from it. In particular, the native evaluation reference
builder requires per-span tracing metadata. It cannot use these proposals
as native ground truth. Review them on the original volume before use.

Both the CLI and viewer check for exact, strictly increasing control
indices in level-0 XYZ. Split a closed or retraced path into open proposals.
If the file is for a different volume or scan, transform it into the
correct frame first. A successful parse cannot establish registration or
fiber identity.
