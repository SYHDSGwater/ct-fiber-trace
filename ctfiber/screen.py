"""Optional review hint for two comparable endpoint choices, with abstention."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

POLICIES = ("rank", "unique", "agreement")


@dataclass(frozen=True)
class Evidence:
    chord: float
    registration: float | None
    model: float | None

    @property
    def combined(self):
        if self.registration is None or self.model is None:
            return None
        return self.registration + 1.5 * self.model


@dataclass(frozen=True)
class Selection:
    """Index 0 or 1 in the supplied sequence. None means no recommendation."""

    index: int | None
    reason: str


def select(pair, policy="agreement"):
    """Return a possible endpoint to inspect. See study/SCREEN.md."""
    if policy not in POLICIES:
        raise ValueError("Unknown screening method")
    if len(pair) != 2:
        return Selection(None, "The screen needs exactly two options")
    a, b = pair
    for link in pair:
        values = (link.chord, link.registration, link.model, link.combined)
        if any(x is None or not isfinite(x) for x in values):
            return Selection(None, "Both options need combined scores")
        if not 32 <= link.chord <= 154:
            return Selection(None, "Lengths must be 32 to 154 voxels")
    if max(a.chord, b.chord) > 1.05 * min(a.chord, b.chord):
        return Selection(None, "Lengths differ by more than 5 percent")
    if a.combined == b.combined:
        return Selection(None, "Combined scores tie")
    i = int(b.combined > a.combined)
    if policy == "rank":
        return Selection(i, "Higher combined score")
    winner, other = pair[i], pair[1 - i]
    short = (a.chord + b.chord) / 2 <= 96
    threshold = -3.5 if short else -6.0
    if winner.combined < threshold:
        return Selection(None, "Neither endpoint passes the combined cutoff")
    if other.combined >= threshold:
        return Selection(None, "Both endpoints pass the combined cutoff")
    if policy == "unique":
        return Selection(i, "Only one combined score passes")
    reg_cut = -6.0 if short else -8.0
    if not other.registration < reg_cut <= winner.registration:
        return Selection(None, "Registration does not select the same single option")
    if winner.model <= other.model:
        return Selection(None, "Model alone does not prefer this option")
    return Selection(i, "Registration and the model agree")
