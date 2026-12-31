"""A compact quantized L-BFGS trial for repeatable local geometry.

Only used to propose a displacement. Evaluate all geometric tests again after
storage rounding. A lower objective never replaces those independent tests.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class Proposal:
    x: np.ndarray
    nit: int


def inner(x, y):
    """Accumulate in a fixed order without an external BLAS implementation."""
    return math.fsum((x * y).tolist())


def snap(x, bits=25):
    return np.ldexp(np.rint(np.ldexp(x, bits)), -bits)


def propose(objective, initial, limit=260, memory=14):
    """Limited-memory direction with Armijo backtracking and rounded evaluations."""

    def score(u):
        f, g = objective(u)
        return round(float(f), 13), snap(g, 29)

    x = snap(np.asarray(initial, float))
    f, g = score(x)
    if type(limit) != int or type(memory) != int or min(limit, memory) < 1:
        raise ValueError("Expected a positive search budget")
    history = []
    for iteration in range(limit):
        if np.max(abs(g)) < 2.0e-8:
            break
        z = g.copy()
        terms = []
        for step, diff, rho, scale in reversed(history):
            a = inner(z, step) * rho
            terms.append(a)
            z -= a * diff
        if history:
            z *= history[-1][3]
        for (step, diff, rho, scale), a in zip(history, reversed(terms)):
            z += (a - inner(z, diff) * rho) * step
        norm = float(np.max(np.abs(z)))
        if norm > 1.0:
            z /= norm
        h = inner(g, z)
        if not np.isfinite(h) or h <= 0.0:
            history.clear()
            z = g.copy()
            h = inner(g, z)
        # Fixed binary steps. Never discard a better feasible trial by replacing
        # it with a continuation based on a tolerance reported by a solver.
        chosen = None
        for _ in range(2):
            t = 1.0
            for k in range(23):
                trial = snap(x - t * z)
                if np.array_equal(x, trial):
                    break
                v, d = score(trial)
                if v < f and v <= f - 0.0001 * t * h:
                    chosen = trial, v, d
                    break
                t *= 0.5
            if chosen is not None:
                break
            if not history:
                break
            history.clear()
            z = g
            h = inner(g, z)
        if chosen is None:
            break
        trial, v, d = chosen
        step = trial - x
        diff = d - g
        change = inner(step, diff)
        if change > 1.0e-15:
            scale = change / max(inner(diff, diff), 1.0e-30)
            history.append((step, diff, 1.0 / change, min(50.0, max(1.0e-6, scale))))
            if len(history) > memory:
                history.pop(0)
        x, f, g = trial, v, d
    return Proposal(x, iteration + 1)
