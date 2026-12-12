"""Compare several candidate endpoints for one fixed start click."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import sys

import numpy as np

from .api import trace, trace_chain, validate
from .frames import Frame, frame_options
from .io import open_volume
from .screen import Evidence, select


@dataclass
class Option:
    index: int
    endpoints: np.ndarray
    chord: float
    score: float | None
    mode: str
    tie: bool = False
    reference: None = None
    registration: float | None = None
    model: float | None = None

    @property
    def tree(self):
        label = "unscored" if self.score is None else f"{self.score:.2f}"
        return f"End {self.index}   ·   {self.chord:.1f} vx   ·   {label}"

    def row(self):
        z, y, x = self.endpoints[-1]
        return dict(
            option=self.index,
            z=z,
            y=y,
            x=x,
            chord=self.chord,
            mode=self.mode,
            score=self.score,
            tied=int(self.tie),
        )


def rank_endpoints(volume, start, ends, *, learned=False):
    """Use one scoring method throughout. Preserve input order for equal scores."""
    pairs = [validate(volume, [start, q]) for q in ends]
    if len(pairs) < 2:
        raise ValueError("Supply at least two candidate endpoints")
    chords = [float(np.linalg.norm(q - p)) for p, q in pairs]
    use = learned and all(32 <= d <= 154 for d in chords)
    options = []
    for index, (pair, d) in enumerate(zip(pairs, chords), 1):
        fit = trace(volume, *pair, learned=use)
        mode = "combined" if use else "registration"
        score = fit.score
        if use and fit.learned_score is None:
            score = None
        options.append(
            Option(
                index, pair, d, score, mode, registration=fit.log_support, model=fit.learned_score
            )
        )
    options.sort(key=lambda x: (x.score is None, -(x.score or 0)))
    for a, b in zip(options, options[1:]):
        if a.score is not None and a.score == b.score:
            a.tie = b.tie = True
    return options


def screen_hint(options):
    """Flag ambiguous comparisons separately from the numerical ordering."""
    if len(options) != 2 or any(o.mode != "combined" for o in options):
        return ""
    result = select([Evidence(o.chord, o.registration, o.model) for o in options])
    if result.index is None:
        return f"No preferred endpoint. {result.reason}."
    n = options[result.index].index
    return f"Inspect End {n} first. {result.reason}."


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--volume", type=Path, help="Local 3D CT array")
    source.add_argument("--example", action="store_true", help="Synthetic two-way comparison")
    p.add_argument("--start", nargs=3, type=float, help="Shared Z Y X click")
    p.add_argument(
        "--end", nargs=3, action="append", type=float, help="One Z Y X option, repeat per endpoint"
    )
    p.add_argument(
        "--learned", action="store_true", help="Use combined scoring for chords in range"
    )
    p.add_argument("--csv", type=Path, help="Save results in a new CSV. Otherwise print to stdout")
    p.add_argument(
        "--view", action="store_true", help="Inspect the individual traces before export"
    )
    p.add_argument("--origin", nargs=3, type=float, default=(0, 0, 0))
    frame_options(p)
    args = p.parse_args()
    if args.example:
        if args.start or args.end or any(args.origin) or args.volume_id or args.base_step != 1:
            p.error("The example includes a synthetic volume and predefined clicks")
        from .example import phantom

        img, cases = phantom()
        start, correct = cases[0].endpoints
        ends = [cases[1].endpoints[-1], correct]
        label = "Synthetic comparison"
    else:
        if not args.start or not args.end:
            p.error("Add --start and at least two --end options")
        img = open_volume(args.volume)
        start, ends, label = args.start, args.end, args.volume.name
    try:
        frame = Frame(args.base_step, args.volume_id)
        if not np.isfinite(args.origin).all():
            raise ValueError("Expected a finite origin")
        ranked = rank_endpoints(img, start, ends, learned=args.learned)
    except (OSError, ValueError) as exc:
        p.error(str(exc))

    def write(stream):
        w = csv.DictWriter(stream, fieldnames=list(ranked[0].row()), lineterminator="\n")
        w.writeheader()
        w.writerows(x.row() for x in ranked)

    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as stream:
            write(stream)
    else:
        write(sys.stdout)
    hint = screen_hint(ranked)
    if hint:
        print(hint, file=sys.stderr)
    print("Compare links of similar length. All choices can be wrong.", file=sys.stderr)
    if args.view:
        from .viewer import Inspector, serve

        solver = partial(trace_chain, learned=ranked[0].mode == "combined")
        session = Inspector(
            img, args.origin, label, cases=ranked, solver=solver, grid=frame, choices=True
        )
        serve(session)


if __name__ == "__main__":
    main()
