"""Read-only checks of VC3D control-point pairs against a local CT scan."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
from string import Template

import numpy as np

from .api import trace, validate
from .geometry import distances
from .io import open_volume, write_new_json
from .frames import Frame, frame_options

SCHEMA = "ctfiber.review.v1"


def spans(volume, clicks, *, name, tags=None, learned=False):
    """Keep one entry per adjacent pair, including unavailable spans."""
    for i, (p, q) in enumerate(zip(clicks[:-1], clicks[1:])):
        labels = tags[i] if tags is not None else []
        item = dict(
            file=name,
            start=i + 1,
            end=i + 2,
            chord=float(np.linalg.norm(q - p)),
            points=np.asarray([p, q]).tolist(),
            tags=labels,
            support=None,
            priority=None,
            note="",
            spread=None,
            length=None,
            traceable=False,
            log_support=None,
            learned_score=None,
        )
        if "gap" in labels:
            item["note"] = "Tagged gap"
        else:
            try:
                result = trace(volume, p, q, learned=learned)
                item.update(
                    support=result.score,
                    priority=float(result.review.mean()) if result.score is not None else None,
                    spread=float(result.spread.max()),
                    log_support=result.log_support,
                    learned_score=result.learned_score,
                    length=float(distances(result.points)[-1]),
                    traceable=True,
                    note=result.fallback,
                )
            except (ValueError, OverflowError) as e:
                item["note"] = str(e)
                if not np.isfinite(item["chord"]):
                    item["chord"] = None
        yield item


def audit(volume, files, origin, label, *, learned=False, frame=Frame(), order="support"):
    if order not in ("support", "priority"):
        raise ValueError("Choose support or priority")
    origin = np.asarray(origin, float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite 3-D volume origin")
    records, issues = [], []
    for path in files:
        try:
            controls, tags = frame.controls(path, origin)
            if len(controls) < 2:
                raise ValueError("Fewer than two controls")
            records.extend(spans(volume, controls, name=path.name, tags=tags, learned=learned))
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            issues.append(dict(file=path.name, note=str(exc)))
    # Rank only scored spans. Flat CT, tagged gaps and invalid pairs are
    # stated separately. No code path quietly gives them a passing grade.
    direction = 1 if order == "support" else -1
    records.sort(key=lambda r: (r[order] is None, direction * (r[order] or 0.0)))
    return dict(
        schema=SCHEMA,
        volume=str(label),
        shape=list(map(int, volume.shape)),
        learned=learned,
        order=order,
        origin=origin.tolist(),
        base_step=frame.base_step,
        volume_id=frame.volume_id,
        files=len(files),
        rows=records,
        issues=issues,
    )


@dataclass
class QueueItem:
    tree: str
    endpoints: np.ndarray
    reference: None = None


def read_queue(path, image, label, *, with_frame=False):
    """Only take clicks from a queue. Never open paths named by a queue."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema") != SCHEMA
        or data.get("shape") != list(image.shape)
        or data.get("volume") != label
    ):
        raise ValueError("Queue does not match the volume name and dimensions")
    origin = np.asarray(data["origin"], float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Invalid queue origin")
    items = []
    for row in data["rows"]:
        if not row["traceable"]:
            continue
        p, q = validate(image, row["points"])
        mark = f'{row["file"]}  {row["start"]}–{row["end"]}'
        items.append(QueueItem(mark, np.asarray([p, q])))
    if not items:
        raise ValueError("There are no traceable spans in the queue")
    result = (items, origin, bool(data.get("learned", False)))
    if with_frame:
        return (*result, Frame(data.get("base_step", 1.0), data.get("volume_id")))
    return result


def report_html(data):
    """Self-contained summary. No scripts or raw CT are embedded."""
    scored = [r for r in data["rows"] if r["support"] is not None]
    excluded = [r for r in data["rows"] if r["support"] is None]

    def label(row):
        return f'{escape(row["file"])} <span>{row["start"]}–{row["end"]}</span>'

    def coords(pt):
        return " &nbsp; ".join(f"{float(x):.2f}" for x in pt)

    def row(i, r):
        a, b = r["points"]
        mode = "Combined" if r["learned_score"] is not None else "Registration"
        tags = escape(" · ".join([mode] + r["tags"]))
        priority = "—" if r.get("priority") is None else f'{r["priority"]:.2f}'
        return (
            f"<tr><td>{i}</td><td>{label(r)}<small>{tags}</small></td>"
            f'<td><strong>{r["support"]:.2f}</strong></td>'
            f"<td>{priority}</td>"
            f'<td>{r["chord"]:.1f}</td><td>{r["spread"]:.2f}</td>'
            f'<td class="xyz">{coords(a)}<br>{coords(b)}</td></tr>'
        )

    body = "\n".join(row(i, r) for i, r in enumerate(scored, 1))
    issues = [f'<li>{label(r)} · {escape(r["note"])}</li>' for r in excluded]
    issues += [f'<li>{escape(i["file"])} · {escape(i["note"])}</li>' for i in data["issues"]]
    template = Template(
        (Path(__file__).with_name("web") / "report.html").read_text(encoding="utf-8")
    )
    return template.substitute(
        volume=escape(data["volume"]),
        heading=(
            "Highest path priority first"
            if data.get("order") == "priority"
            else "Weakest links first"
        ),
        origin=coords(data["origin"]),
        files=data["files"],
        total=len(scored),
        skipped=len(excluded),
        invalid=len(data["issues"]),
        rows=body,
        notes="\n".join(issues) or "<li>None</li>",
    )


def inputs(paths):
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for p in path.glob("*.json") if p.is_file()))
        else:
            files.append(path)
    if not files:
        raise ValueError("No .json files found")
    files = list(dict.fromkeys(files))
    if len({f.name for f in files}) != len(files):
        raise ValueError("Use a separate audit for each folder with duplicate filenames")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path, help="ZYX TIFF, NPY or local 3-D Zarr array")
    parser.add_argument("output", type=Path, help="A new folder for review.json and report.html")
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="VC3D fiber files or a directory of JSON files"
    )
    parser.add_argument("--origin", type=float, nargs=3, default=(0, 0, 0), metavar=("Z", "Y", "X"))
    frame_options(parser)
    parser.add_argument(
        "--order",
        choices=("support", "priority"),
        default="support",
        help="Inspect weakest endpoint support first, or highest mean path priority first",
    )
    parser.add_argument(
        "--learned", action="store_true", help="Combine registration and the compact CT crop model"
    )
    args = parser.parse_args()
    try:
        if args.output.exists():
            parser.error("Choose a new output folder")
        files = inputs(args.inputs)
        im = open_volume(args.volume)
        result = audit(
            im,
            files,
            args.origin,
            args.volume.name,
            learned=args.learned,
            order=args.order,
            frame=Frame(args.base_step, args.volume_id),
        )
        report = report_html(result)
        args.output.mkdir(parents=True)
        write_new_json(args.output / "review.json", result)
        with (args.output / "report.html").open("x", encoding="utf-8") as f:
            f.write(report)
        scored = sum(r["support"] is not None for r in result["rows"])
        print(
            f'{scored} scored spans, {len(result["rows"])-scored} unscored, '
            f'{len(result["issues"])} unreadable files. See {args.output/"report.html"}'
        )
        if not scored:
            raise SystemExit(2)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
