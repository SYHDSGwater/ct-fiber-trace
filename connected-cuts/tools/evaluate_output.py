"""Compare an exported cut using the release evaluator and Villa's original indices."""

from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys
from header_reader import xyz, census

UPSTREAM_SHA = "6bf022b8a7c2a7618bcaa0b9e6e9415bfab87f3621553a0128bbff28150345fc"


def run(source, trace, candidate, evaluator, reader, dest, movement_limit=None):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    if hashlib.sha256(evaluator.read_bytes()).hexdigest() != UPSTREAM_SHA:
        raise ValueError(
            "Use the unmodified tools/topology_eval.py from the v0.3.2 release archive"
        )
    os.environ["VC_CHECKED_KERNEL"] = str(reader.resolve(strict=True))
    spec = importlib.util.spec_from_file_location("windcheck_release_evaluation", evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    adapter = Path(__file__).with_name("header_reader.py").resolve()
    runner = [sys.executable, "-B", str(adapter)]
    r = module.evaluate(source, candidate, runner, provenance=trace / "provenance.json")
    r["checker_note"] = (
        "Unmodified historical Villa census header, custom loader. No packaged Villa CLI."
    )
    if r.get("scored") and r.get("n_retained_cells_at_z_le_0"):
        second, _ = census(xyz(candidate, certificate=True))
        r["certificate_support"] = second
    if movement_limit is not None:
        if not 0 < movement_limit <= 1:
            raise ValueError("Expected a movement limit in (0,1] native voxels")
        from grid import read, retained
        import numpy as np
        from motion_guard import face_changes, penetrate

        initial, changed = read(source, trace), read(candidate)
        if initial.valid.shape != changed.valid.shape or (changed.valid & ~initial.valid).any():
            raise ValueError("Geometry support changed")
        removed = initial.valid & ~changed.valid
        if not np.array_equal(changed.ok, retained(initial, removed)):
            raise ValueError("An edge crossed the length threshold")
        keep = changed.valid
        distance = np.linalg.norm(
            changed.xyz[keep].astype(float) - initial.xyz[keep].astype(float), axis=1
        )
        distortion = face_changes(initial.xyz, changed.xyz, changed.ok)
        if distance.max() > movement_limit or distortion["affected_quads"]:
            raise ValueError("Movement or distortion outside the measured scope")
        pairs, extra = penetrate(changed.xyz, changed.ok)
        if len(pairs):
            raise ValueError("Residual positive penetration")
        r["movement_screen"] = dict(
            not_a_pure_excision=True,
            moved_exact=int((distance > 0.0).sum()),
            maximum=float(distance.max()),
            limit=movement_limit,
            distortion=distortion,
            extra=extra,
        )
    with dest.open("x", encoding="utf8") as f:
        json.dump(r, f, indent=2, allow_nan=False)
    if (
        not r.get("scored")
        or not r["input_identity"]["verified"]
        or (movement_limit is None and not r["coordinate_fidelity"])
        or not r["clean"]
        or r["added_cells"]
        or r["candidate_quads_outside_input"]
        or not r["fragmentation_comparable"]
    ):
        raise ValueError("Output did not pass all paired checks")
    if "certificate_support" in r:
        if any(t["transverse"] or not t["triangles"] for t in r["certificate_support"]["census"]):
            raise ArithmeticError("The larger support needs inspection")
    if movement_limit is not None:
        print("Movement was allowed. Keep this result separate from excision scores.")
    print("Both diagonals passed. Core gate =", r["core_gate"]["core_gate_pass"])
    print("Area fraction =", r["retained_fraction"])


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trace", "candidate", "evaluator", "reader", "dest"):
        cmd.add_argument(name, type=Path)
    cmd.add_argument(
        "--movement-limit",
        type=float,
        help="Opt in to bounded movement with extra geometric checks in native voxels",
    )
    run(**vars(cmd.parse_args()))
