"""Score nearby marked lines or protect them in a new, independently checked cut."""

from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import numpy as np

import fiber_io
from component_cut import export
from fast_census import pairs_for
from fiber_paths import links, to_high, TraceIndex, keep_steps, RADII
from fiber_score import Totals
from grid import read, retained
from late_cut import check_parent
from run_cut import check_written, dump, load_locks
from trace_locks import request, reroute, base_support, supported


def trace_data(args):
    if args.paris4 is not None:
        return fiber_io.load(args.paris4)
    return fiber_io.read_own(args.lines)


def fingerprint(x, ix, reg):
    h = hashlib.sha256()
    for t in (x.astype("<f8", copy=False), ix.astype("<i8"), reg.astype("<f8", copy=False)):
        h.update(np.ascontiguousarray(t))
    return h.hexdigest()


def offer(path, labels, step, ix, tags, key):
    choices = list(labels)
    if len(choices) < 2:
        raise ValueError("Provide at least two policies")
    comp = Totals(step, ix, tags)
    comp.add(labels)
    contrasts = [(choices[0], k) for k in choices[1:]]
    r = comp.stats(contrasts)
    report = dict(trace_sha256=key, results=r)
    with (path / "links.npz").open("xb") as f:
        body = {k + "_" + str(int(t)): v for k, row in labels.items() for t, v in zip(RADII, row)}
        np.savez_compressed(f, key=np.array(key), **body)
    dump(path / "lengths.json", report)
    for k, stats in r["radius_um"]["40"]["changes"].items():
        print(k, "change at 40 um (mm)", round(stats["net_mm"], 5))
    return report


def merge(args):
    x, ix, tags, reg = trace_data(args)
    key = fingerprint(x, ix, reg)
    step = links(x, ix)
    acc = Totals(step, ix, tags)
    first = None
    for folder in args.scores:
        with np.load(folder / "links.npz", allow_pickle=False) as inp:
            if inp["key"].item() != key:
                raise ValueError("Trace collection differs")
            policies = list(dict.fromkeys(k.rsplit("_", 1)[0] for k in inp.files if k != "key"))
            values = {k: [inp[k + "_" + str(int(t))] for t in RADII] for k in policies}
            if first is None:
                first = policies
            if first != policies:
                raise ValueError("Compared policies differ")
            for row in values.values():
                if any(ids.ndim != 1 or ids.dtype != np.dtype("int32") for ids in row):
                    raise ValueError("Invalid step vector")
            acc.add(values)
    contrast = [(first[0], k) for k in first[1:]]
    header = dict(trace_sha256=key, results=acc.stats(contrast))
    dump(args.dest, header)
    print("Aggregated", len(args.scores), "paired results")
    return header


def validate_output(dest, *inputs):
    if (
        dest.exists()
        or dest.is_symlink()
        or any(dest.resolve().is_relative_to(t.resolve()) for t in inputs if t is not None)
    ):
        raise ValueError("Use a new output path outside the inputs")


def run(args):
    if args.action == "fetch":
        if args.cache is None and not args.fetch:
            raise ValueError("Use --fetch only with permission or supply --cache")
        validate_output(args.dest, args.cache)
        x, ix, _, _ = fiber_io.prepare(args.dest, args.cache)
        print(len(ix) - 1, "traces", len(x), "positions. Keep this file local.")
        return
    if args.action == "merge":
        validate_output(args.dest, *args.scores)
        return merge(args)
    validate_output(args.dest, args.src, args.prior, getattr(args, "candidate", None))
    x, ix, tags, reg = trace_data(args)
    key = fingerprint(x, ix, reg)
    step = links(x, ix)
    if not (step > 0.0).any():
        raise ValueError("No usable steps. Check sample spacing and units.")
    g = read(args.src)
    prior = check_parent(g, read(args.prior))
    index = TraceIndex(x)
    point = index.assign(to_high(g.xyz, reg), g.ok)
    base = base_support(g)
    if args.action == "compare":
        candidate = check_parent(g, read(args.candidate))
        args.dest.mkdir(parents=True, exist_ok=False)
        before = (
            supported(g, base, prior, args.phase) if args.phase != "raw" else retained(g, prior)
        )
        after = (
            supported(g, base, candidate, args.phase)
            if args.phase != "raw"
            else retained(g, candidate)
        )
        policies = {args.phase + "_prior": before, args.phase + "_candidate": after}
        return offer(args.dest, keep_steps(point, step, policies), step, ix, tags, key)
    lock = load_locks(args.lock, g)
    use = np.repeat(np.arange(len(tags)) % 3 != 0, np.diff(ix)) if args.withhold else None
    ends, faces = request(point, step, g, base, args.radius, use)
    if not len(ends) and args.require_all:
        raise ValueError("No supportable requests")
    pairs, pre = pairs_for(g, args.workers, args.kernel)
    mask, record = reroute(g, pairs, prior, faces, step[ends], args.phase, lock, args.seconds)
    old = supported(g, base, prior, args.phase)
    new = supported(g, base, mask, args.phase)
    initial = old.ravel()[faces].all(1)
    final = new.ravel()[faces].all(1)
    if (initial & ~final).any() or int((final & ~initial).sum()) != record["restored"]:
        raise ArithmeticError("A required step was lost")
    if not final.all() and args.require_all:
        raise ValueError("Some supportable requests could not be retained. No export was written.")
    record.update(
        withheld=args.withhold,
        trace_sha256=key,
        requested_radius_um=args.radius,
        final_unmet=int((~final).sum()),
        scope="Original cleanable assigned steps only",
    )
    folder = export(
        args.src, args.dest, g, mask, dict(choice=record["final"], trace_protection=record)
    )
    check = check_written(g, folder, mask, pairs, args.kernel, args.workers)
    written = check_parent(g, read(folder))
    if not np.array_equal(supported(g, base, written, args.phase), new):
        raise ArithmeticError("Intended coverage differs after writing")
    report = dict(before=pre, verification=check, marks=record)
    print(
        "Supported prior steps", int(initial.sum()), "requested", len(ends), "now", int(final.sum())
    )
    print(record["status"], "unmet", record["final_unmet"])
    name = args.phase
    policies = {name + "_prior": old, name + "_candidate": new}
    offer(args.dest, keep_steps(point, step, policies), step, ix, tags, key)
    dump(args.dest / "verification.json", report)
    return report


def parser():
    p = ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    setup = subs.add_parser(
        "fetch", help="Prepare a local analysis bundle with no raw JSON metadata"
    )
    setup.add_argument("dest", type=Path)
    how = setup.add_mutually_exclusive_group(required=True)
    how.add_argument("--cache", type=Path, help="Folder with eval_fibers/ and transform.json")
    how.add_argument(
        "--fetch", action="store_true", help="Download the registered open objects if authorized"
    )
    tr = ArgumentParser(add_help=False)
    types = tr.add_mutually_exclusive_group(required=True)
    types.add_argument(
        "--paris4", type=Path, help="Registered bundle, for PHercParis4 20230205180739 grids only"
    )
    types.add_argument(
        "--lines",
        type=Path,
        help="Local XYZ polylines in the same stored coordinates as the source",
    )
    merge = subs.add_parser(
        "merge", parents=[tr], help="Deduplicate step coverage across paired exports"
    )
    merge.add_argument("dest", type=Path)
    merge.add_argument("scores", type=Path, nargs="+")
    pair = ArgumentParser(add_help=False, parents=[tr])
    pair.add_argument("src", type=Path, help="Uncut tifxyz directory")
    pair.add_argument("prior", type=Path, help="A mask-only derivative of this source")
    compare = subs.add_parser(
        "compare", parents=[pair], help="Fixed assignment comparison, without solving"
    )
    compare.add_argument("candidate", type=Path, help="Second mask-only derivative")
    compare.add_argument("dest", type=Path)
    compare.add_argument("--phase", choices=("early", "late", "raw"), default="early")
    edit = subs.add_parser(
        "protect", parents=[pair], help="Start from a cut and attempt a measured improvement"
    )
    edit.add_argument("dest", type=Path)
    edit.add_argument("--phase", choices=("early", "late"), required=True)
    edit.add_argument(
        "--kernel", type=Path, required=True, help="Historical executable from build_sweep.py"
    )
    edit.add_argument("--workers", type=int, default=2)
    edit.add_argument(
        "--seconds",
        type=float,
        default=4.0,
        help="Maximum seconds for the internal conflict tradeoff",
    )
    edit.add_argument(
        "--lock", type=Path, help="Hard vertex lock TIFF already respected by the prior cut"
    )
    edit.add_argument(
        "--radius", type=float, default=40.0, help="Request distance in micrometers, up to 80"
    )
    edit.add_argument(
        "--require-all", action="store_true", help="No export if any in-scope request is not met"
    )
    edit.add_argument(
        "--withhold",
        action="store_true",
        help="Provide only traces whose index is not divisible by three. Report all.",
    )
    return p


if __name__ == "__main__":
    run(parser().parse_args())
