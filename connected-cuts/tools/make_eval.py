"""Save the original standalone evaluator from a checked Windcheck archive.

Inspect the source before choosing to run it. This preparation step does
not execute the exported file.
"""

import argparse
from pathlib import Path
import hashlib
from acquire import benchmark, records
from evaluate_output import UPSTREAM_SHA


def prepare(cache, output, fetch=False):
    if output.exists():
        raise FileExistsError("Use an unused file name")
    path = benchmark(cache, fetch)
    key = "tools/topology_eval.py"
    data = records(path, [key])[key]
    if hashlib.sha256(data).hexdigest() != UPSTREAM_SHA:
        raise ValueError("Wrong evaluator digest")
    with output.open("xb") as f:
        f.write(data)
    print("Unmodified external source saved to", output)
    print("SHA-256", UPSTREAM_SHA)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="Access licensed inputs only when authorized"
    )
    prepare(**vars(p.parse_args()))
