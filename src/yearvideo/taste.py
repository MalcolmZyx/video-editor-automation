"""Learn from finished months which differences between pictures do not matter.

Pictures somebody put next to each other mostly belong together, and still differ: in light, angle, pose, who
is in them. How such neighbours differ is measured over all finished months, and those directions then count
for less when pictures of another month are compared (within-class covariance normalisation). It needs no
training runs, and an order that is only roughly right will do: neighbours that look nothing alike are skipped.

`learn` proves its worth before it is used: every finished month is left out once, and what the others teach
has to bring the comparison closer to the order that month really got. Everything stays on this computer.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np

from .vision import DAMAGED, Look, base_dir, unit

VERSION = "1"
PARTS = ("scene", "texture")
MIN_MONTHS = 3  # fewer cannot be checked against each other
MIN_PICTURES = 20  # a month with fewer says nothing reliable
CAUTION = 0.3  # share of "treat all differences alike" that is mixed in; anything from 0.15 to 0.5 works as well
ALIKE = (0.15, 0.98)  # neighbours less alike than this are a change of event, more alike are the same shot twice

Taste = dict[str, np.ndarray]


def _vectors(month: list[Look], part: str) -> np.ndarray:
    return np.array([getattr(k, part) for k in month], "f")


def _differences(month: list[Look], part: str) -> np.ndarray:
    x = _vectors(month, part)
    near = unit(x - x.mean(0))
    out = []
    for step in (1, 2):
        like = (near[:-step] * near[step:]).sum(1)
        keep = (like > ALIKE[0]) & (like < ALIKE[1])
        out.append((x[:-step] - x[step:])[keep])
    return np.concatenate(out)


def _spread(month: list[Look]) -> dict[str, tuple[np.ndarray, int]]:
    """Per part: the summed outer products of the differences, and how many there were."""
    out = {}
    for part in PARTS:
        d = _differences(month, part).astype("d")
        out[part] = (d.T @ d, len(d))
    return out


def _from_spreads(spreads: list[dict]) -> Taste | None:
    taste = {}
    for part in PARTS:
        count = sum(s[part][1] for s in spreads)
        if not count:
            return None
        c = sum(s[part][0] for s in spreads) / count
        size = len(c)
        c = (1 - CAUTION) * c + CAUTION * np.trace(c) / size * np.eye(size)
        values, axes = np.linalg.eigh(c)
        taste[part] = ((axes / np.sqrt(np.maximum(values, 1e-12))) @ axes.T).astype("f")
    return taste


def apply(taste: Taste | None, looks: list[Look]) -> list[Look]:
    if not taste or not looks:
        return looks
    new = {p: unit(_vectors(looks, p) @ taste[p]) for p in PARTS}
    return [replace(k, **{p: new[p][n] for p in PARTS}) for n, k in enumerate(looks)]


def agreement(month: list[Look], usual: list[Look]) -> float:
    """How well likeness predicts which pictures ended up near each other (average precision, 0..1)."""
    like = 0
    for part in PARTS:
        x = unit(_vectors(month, part) - _vectors(usual, part).mean(0))
        like = like + x @ x.T
    a, b = np.triu_indices(len(month), 1)
    apart = b - a
    sure = (apart <= 3) | (apart >= min(25, len(month) // 2))
    hit = (apart <= 3)[sure][np.argsort(-like[a, b][sure], kind="stable")]
    return float((np.cumsum(hit) / np.arange(1, len(hit) + 1))[hit].mean()) if hit.any() else 0.0


def learn(months: list[list[Look]]) -> Taste | None:
    """What the finished months (pictures in their final order) teach, or None if it would not help."""
    months = [m for m in months if len(m) >= MIN_PICTURES]
    if len(months) < MIN_MONTHS:
        return None
    key = hashlib.sha1(VERSION.encode())
    for m in months:
        for part in PARTS:
            key.update(_vectors(m, part).tobytes())
    file = base_dir() / "analysis" / f"taste_{key.hexdigest()}.npz"
    if file.exists():
        try:
            with np.load(file) as z:
                return {p: z[p] for p in PARTS} if z["helps"] else None
        except DAMAGED:
            file.unlink(missing_ok=True)
    spreads = [_spread(m) for m in months]
    gains = []
    for n, m in enumerate(months):
        rest = [k for i, o in enumerate(months) if i != n for k in o]
        without = _from_spreads(spreads[:n] + spreads[n + 1 :])
        if without is None:
            return None
        gains.append(agreement(apply(without, m), apply(without, rest)) - agreement(m, rest))
    helps = np.mean(gains) > 0 and sum(g > 0 for g in gains) > len(gains) / 2
    taste = _from_spreads(spreads)
    file.parent.mkdir(parents=True, exist_ok=True)
    for old in file.parent.glob("taste_*.npz"):
        old.unlink(missing_ok=True)
    tmp = file.with_suffix(".tmp.npz")
    np.savez(tmp, helps=helps, **taste)
    tmp.replace(file)
    return taste if helps else None
