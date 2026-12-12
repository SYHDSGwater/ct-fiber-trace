"""Offline two-click CT inspector. Reads one local volume. Does not write any files."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
import json
from pathlib import Path
import secrets
import threading
import time

import numpy as np

from .api import trace_chain, validate
from .geometry import axes, distances, interpolate, review_section
from .io import open_volume
from .frames import Frame, frame_options
from .export import proposal
from .registration import sample_section_stack

STATIC = Path(__file__).with_name("web")


def inspect(
    volume,
    origin,
    endpoints,
    adjustments=(),
    reference=None,
    *,
    with_scan=True,
    solver=None,
    grid=Frame(),
    omitted=None,
):
    """Return perpendicular sections, the curve, and a ready-to-use VC3D geometry."""
    p, q = validate(volume, endpoints)
    length = np.linalg.norm(q - p)
    cols = max(3, int(round(length)) + 1)
    radius = int(np.clip(np.ceil(length * 0.25), 14, 42))
    frame = axes(q - p)
    centers = np.linspace(p, q, cols)

    def project(poly):
        coords = (poly - p) @ frame.T
        xp = coords[:, 0]
        # A folded curve is ambiguous on the fixed inspection axis. Flag this
        # instead of silently representing the projection as an exact trace.
        monotone = bool(np.all(np.diff(xp) > 0.0))
        order = np.argsort(xp)
        uv = interpolate(coords[order, 1:], xp[order], np.linspace(0.0, length, cols))
        return uv, monotone

    clicks = [p]
    if len(adjustments) > 32:
        raise ValueError("Use up to 32 correction points")
    previous = 0
    for i, y, x in adjustments:
        if type(i) is not int or i <= previous or i >= cols - 1:
            raise ValueError("Check the ordering of your corrections")
        if not (-radius <= y <= radius and -radius <= x <= radius):
            raise ValueError("Click inside the displayed section")
        clicks.append(centers[i] + y * frame[1] + x * frame[2])
        previous = i
    clicks.append(q)
    t0 = time.perf_counter()
    curve, spans = (solver or trace_chain)(volume, clicks)
    ms = 1000 * (time.perf_counter() - t0)
    uv, monotone = project(curve)
    review, _ = review_section(curve, spans)
    warning = ""
    if not monotone:
        warning = "The trace doubles back. Check it in 3D before use."
    if np.abs(uv).max() > radius:
        warning = "The trace leaves the window. Choose closer endpoints."
    if any(s.fallback for s in spans):
        warning = "Insufficient CT signal. Inspect straight sections."
    strengths = [s.score for s in spans if s.score is not None]
    learned = sum(s.learned_score is not None for s in spans)
    result = dict(
        cols=cols,
        radius=radius,
        milliseconds=round(ms, 1),
        review=review,
        support=min(strengths) if len(strengths) == len(spans) else None,
        mode="Registration" if not learned else "Combined" if learned == len(spans) else "Mixed",
        spacing=float(length / (cols - 1)),
        length=round(distances(curve)[-1], 1),
        warning=warning,
        frame=frame.tolist(),
        uv=uv.tolist(),
        geometry=proposal(curve, clicks, origin, grid=grid),
        clicks=np.asarray(clicks).tolist(),
    )
    if reference is not None:
        manual, aligned = project(reference)
        result["reference"] = manual.tolist() if aligned else None
        if not aligned:
            vertices = (reference - p) @ frame.T
            vertices[:, 0] *= (cols - 1) / length
            result["fold"] = vertices.tolist()
    if omitted is not None:
        # Only available after the solver has finished. Project a single marker
        # without drawing any unobserved ground-truth interpolations.
        s, u, v = (np.asarray(omitted) - p) @ frame.T
        result["omitted"] = [float(s * (cols - 1) / length), float(u), float(v)]
        left, delta = curve[:-1], np.diff(curve, axis=0)
        t = np.sum((omitted - left) * delta, axis=1) / np.maximum(
            np.sum(delta * delta, axis=1), 1e-16
        )
        close = left + np.clip(t, 0, 1)[:, None] * delta
        result["control_error"] = float(np.min(np.linalg.norm(close - omitted, axis=1)))
    if with_scan:
        z, _, _, inside = sample_section_stack(volume, p, q, radius, pitch=1.0, pixel=1.0)
        values = np.clip((z + 0.2) * (254 / 1.4) + 1.0, 1.0, 255.0).astype(np.uint8)
        values[~inside] = 0
        result["data"] = base64.b64encode(values.tobytes()).decode("ascii")
    return result


class Inspector:
    def __init__(
        self,
        image,
        origin,
        label,
        *,
        cases=(),
        points=None,
        solver=None,
        queue=False,
        grid=Frame(),
        choices=False,
    ):
        self.image = image
        self.origin = origin
        self.cases = cases
        self.points = points
        self.label = label
        self.grid = grid
        self.solver = solver
        self.queue = queue
        self.choices = choices
        self.lock = threading.Lock()

    def info(self):
        hint = ""
        if self.choices:
            from .choose import screen_hint

            hint = screen_hint(self.cases)
        return dict(
            volume=self.label,
            shape=list(self.image.shape),
            origin=list(map(float, self.origin)),
            cases=[c.tree for c in self.cases],
            points=self.points,
            queue=self.queue,
            choices=self.choices,
            screen=hint,
            base_step=self.grid.base_step,
            volume_id=self.grid.volume_id,
        )

    def query(self, obj):
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
        ref = None
        omitted = None
        if obj.get("case") is not None:
            index = obj["case"]
            if type(index) is not int or not 0 <= index < len(self.cases):
                raise ValueError("Unknown case")
            case = self.cases[index]
            points = case.endpoints
            ref = case.reference
            omitted = getattr(case, "omitted", None)
        else:
            points = obj["points"]
        with self.lock:
            return inspect(
                self.image,
                self.origin,
                points,
                obj.get("adjustments", []),
                ref,
                with_scan=obj.get("scan", True),
                solver=self.solver,
                grid=self.grid,
                omitted=omitted,
            )


def serve(session, port=0):
    token = "/" + secrets.token_urlsafe(18) + "/"
    static = {
        "": ("index.html", "text/html; charset=utf-8"),
        "app.js": ("app.js", "text/javascript; charset=utf-8"),
        "style.css": ("style.css", "text/css; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, mime, body):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def as_json(self, data, status=200):
            self.respond(status, "application/json", json.dumps(data, allow_nan=False).encode())

        def route(self):
            ok = self.headers.get("Host") == host and self.path.startswith(token)
            return self.path[len(token) :] if ok else None

        def do_GET(self):
            name = self.route()
            if name in static:
                filename, mime = static[name]
                self.respond(200, mime, (STATIC / filename).read_bytes())
            elif name == "info":
                self.as_json(session.info())
            elif name == "favicon.ico":
                self.respond(204, "image/x-icon", b"")
            else:
                self.as_json({"error": "Unknown local request"}, 404)

        def do_POST(self):
            if (
                self.route() != "trace"
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"
            ):
                return self.as_json({"error": "Invalid local request"}, 403)
            try:
                n = int(self.headers["Content-Length"])
                if not 0 < n <= 16_384:
                    raise ValueError("Unexpected body length")
                data = json.loads(self.rfile.read(n))
                self.as_json(session.query(data))
            except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError) as exc:
                self.as_json({"error": str(exc)}, 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host = f"127.0.0.1:{server.server_port}"
    print("Open locally in your browser. Stop with Ctrl+C.", flush=True)
    print(f"http://{host}{token}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--volume", type=Path, help="Local ZYX TIFF, NPY, or 3-D Zarr array")
    src.add_argument("--demo", type=Path, help="Local fiber-skeletons.zip")
    src.add_argument("--example", action="store_true", help="Run an offline synthetic example")
    p.add_argument("--cube", help="Cube name for the demo, default first development cube")
    p.add_argument("--span", type=int, choices=[64, 128], default=128)
    p.add_argument(
        "--point", type=float, nargs=3, action="append", help="Local Z Y X, supply twice"
    )
    p.add_argument("--queue", type=Path, help="Load a local audit review.json for --volume")
    p.add_argument("--origin", type=float, nargs=3)
    frame_options(p, default=None)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--learned", action="store_true", help="Use the compact model with registration")
    args = p.parse_args()
    if (args.volume_id is not None or args.base_step is not None) and (
        not args.volume or args.queue
    ):
        p.error("Supply the scale and volume ID for a custom volume or during the audit")
    if args.queue:
        if not args.volume or args.point or args.origin or args.learned:
            p.error("Use --queue with --volume. The queue supplies clicks, origin and mode")
        from .audit import read_queue

        img = open_volume(args.volume)
        items, offset, args.learned, grid = read_queue(
            args.queue, img, args.volume.name, with_frame=True
        )
        session = Inspector(img, offset, args.volume.name, cases=items, queue=True, grid=grid)
    elif args.example:
        from .example import phantom

        img, cases = phantom()
        session = Inspector(img, [0, 0, 0], "Synthetic example", cases=cases)
    elif args.demo:
        from .dataset import DEV, raw_bytes, load_cube, make_cases, origin

        name = args.cube or DEV[0]
        img = load_cube(args.demo, name)
        cases, _ = make_cases(raw_bytes(args.demo, name, "nml"), name, args.span)
        session = Inspector(img, origin(name), name, cases=cases)
    else:
        if not args.point or len(args.point) != 2:
            p.error("Please supply --point Z Y X twice for your own volume")
        img = open_volume(args.volume)
        validate(img, args.point)
        if args.origin and not np.isfinite(args.origin).all():
            p.error("Expected a finite 3-D volume origin")
        grid = Frame(1.0 if args.base_step is None else args.base_step, args.volume_id)
        session = Inspector(
            img, args.origin or [0, 0, 0], args.volume.name, points=args.point, grid=grid
        )
    if args.learned:
        from .learned import bundled

        bundled()
        session.solver = partial(trace_chain, learned=True)
    serve(session, args.port)


if __name__ == "__main__":
    main()
