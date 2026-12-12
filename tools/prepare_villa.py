"""Prepare the optional Trace2CP transfer comparison from pinned MIT source.

Reads only the listed public source files and creates a local CPU subset.
This is unnecessary for running CT Fiber Trace. Never run against edited code.
"""

import argparse
import ast
from pathlib import Path
import hashlib
import json
from urllib.request import urlopen

PIN = "f182f60bde294c50583515b7a1e97e44386af848"
PREFIX = "vesuvius/src/vesuvius/neural_tracing/"
TRACE = PREFIX + "fiber_trace_3d/trace2cp_tool.py"
HEADER = """from __future__ import annotations
import math, sys, time
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol, Sequence
import numpy as np
import torch
import torch.nn.functional as F

_EPS = 1e-12
_CONE_OFFSET_TABLE_CACHE = {}
"""


def select_functions(text):
    """Keep exact functions reachable from the two-click API, without CLI bindings."""
    tree = ast.parse(text)
    definitions = {
        node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    keep = {"trace_native_3d_pair", "NativeTrace2CpConfig"}
    # ArrayField supplies already-computed model outputs, replacing the
    # native, lazy, OME-Zarr block cache. Type hints use postponed evaluation.
    exclude = {"NativeTraceFieldCache"}
    todo = list(keep)
    while todo:
        top = definitions[todo.pop()]
        for node in ast.walk(top):
            if isinstance(node, ast.Name) and node.id in definitions:
                if node.id not in keep | exclude:
                    todo.append(node.id)
                    keep.add(node.id)
    lines = text.splitlines()
    parts = [HEADER]
    for name, node in definitions.items():
        if name in keep:
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            parts.append("\n".join(lines[start - 1 : node.end_lineno]))
    return "\n\n".join(parts) + "\n"


def prepare(dest, download=False):
    hashes = json.loads(Path(__file__).with_name("villa_sha256.json").read_text())
    for name, digest in hashes.items():
        path = dest / name
        if not path.exists() and download:
            with urlopen(
                f"https://raw.githubusercontent.com/ScrollPrize/villa/{PIN}/{name}", timeout=60
            ) as r:
                content = r.read(1_000_000)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Download failed hash check for {name}")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
        content = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Source differs from pinned version for {name}")
    output = dest / "trace2cp_subset.py"
    subset = select_functions((dest / TRACE).read_text(encoding="utf-8"))
    if output.exists() and output.read_text(encoding="utf-8") != subset:
        raise FileExistsError(f"Refusing to replace {output}")
    if not output.exists():
        output.write_text(subset, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    prepare(args.path, args.download)
    print("Ready", args.path)
