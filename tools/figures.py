"""Draw a compact overview directly from case-level data. Requires matplotlib."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle

STUDY = Path(__file__).resolve().parents[1] / "study"
INK = "#122F32"
BLUE = "#426E94"
GREEN = "#006D62"
RED = "#AC4822"
FAINT = "#E4ECE9"
GRAY = "#536569"
PAPER = "#FBFCF9"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def overview(study):
    core = read(study / "skeleton" / "core.csv")
    matches = read(study / "skeleton" / "alternatives.csv")
    fig = Figure(figsize=(13, 7.15), facecolor=PAPER)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1300), ylim=(715, 0))
    ax.set_axis_off()

    def say(x, y, label, size=12, color=INK, bold=False, align="left"):
        ax.text(
            x,
            y,
            label,
            va="center",
            ha=align,
            fontsize=size,
            color=color,
            fontfamily="DejaVu Sans",
            weight="bold" if bold else "normal",
        )

    def bar(x, y, width, height=1, c=FAINT):
        ax.add_patch(Rectangle((x, y - height / 2), width, height, linewidth=0, facecolor=c))

    def rows(data, span, method):
        return [r for r in data if int(r["span"]) == span and r["method"] == method]

    say(44, 40, "CT FIBER TRACE    /    REGIONAL HOLDOUT", 11, GREEN, True)
    say(1256, 40, "SCROLLS 1 + 5     •     FIVE TEST BLOCKS", 11, GRAY, True, "right")
    say(42, 92, "Following a papyrus fiber between two clicks", 25, INK, True)
    bar(44, 134, 1212, 2)
    say(44, 178, "How far does a trace stray?", 16, INK, True)
    say(44, 210, "Mean distance to the annotated path in voxels. Lower is better.", 11, GRAY)
    bar(744, 386, 2, 450)
    say(782, 178, "Where does it need review?", 16, INK, True)
    say(782, 210, "Combined traces with errors over four voxels", 11, GRAY)
    say(782, 255, "Arc", 11, GRAY, True)
    say(1080, 255, "Path mean", 11, GRAY, True, "right")
    say(1256, 255, "Any sample", 11, GRAY, True, "right")
    bar(782, 276, 474)
    say(782, 433, "Can it rank two endpoints?", 16, INK, True)
    say(782, 465, "Original link ranked over a matched alternative", 11, GRAY)

    left = 235
    width = 405
    for tick in range(7):
        x = left + tick * width / 6
        bar(x, 439, 1, 336)
        say(x, 630, str(tick), 10, GRAY, align="center")

    for j, span in enumerate([64, 128]):
        combined = rows(core, span, "combined")
        n = len(combined)
        y = 254 + 190 * j
        bar(44, y, 661, 29, "#EEF3EF")
        say(55, y, f"{span}-voxel arc    /    {n:,} paths", 11, GREEN, True)
        for i, (k, title, c) in enumerate(
            [
                ("chord", "Straight line", GRAY),
                ("registration", "Registration", BLUE),
                ("combined", "Combined", GREEN),
            ]
        ):
            vals = rows(core, span, k)
            assert len(vals) == n
            mean = np.mean([float(r["error"]) for r in vals])
            yc = y + 45 + 44 * i
            say(44, yc, title, 12, c, k == "combined")
            bar(left, yc, width * mean / 6, 17, c)
            say(706, yc, f"{mean:.2f}", 12, c, True, "right")

        yc = 303 + j * 46
        say(782, yc, f"{span} voxels", 12)
        for x, key in [(1080, "error"), (1256, "max_error")]:
            above = sum(float(r[key]) > 4 for r in combined)
            say(x, yc, f"{above:,} / {n:,}", 12, RED if key == "max_error" else INK, True, "right")
        options = rows(matches, span, "combined")
        wins = sum(float(r["win"]) == 1 for r in options)
        assert all(float(r["win"]) in (0, 1) for r in options)
        ratio = wins / len(options)
        y = 510 + j * 73
        say(782, y, f"{span} voxels", 12)
        say(1135, y, f"{wins} / {len(options)}", 12, GRAY, align="right")
        say(1256, y, f"{ratio*100:.1f}%", 12, GREEN, True, "right")
        bar(782, y + 24, 474, 11)
        bar(782, y + 24, 474 * ratio, 11, GREEN)
        bar(782 + 474 * ratio, y + 24, 474 * (1 - ratio), 11, RED)
    bar(44, 659, 1212, 2)
    say(
        44,
        687,
        "The two arc lengths share trees. A nearby endpoint from another annotation may lie on the same physical fiber.",
        10.8,
        GRAY,
    )
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--study", type=Path, default=STUDY)
    args = p.parse_args()
    f = overview(args.study)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as stream:
        f.savefig(stream, format="png", dpi=144)
