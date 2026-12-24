"""Group photos/clips that belong to the same event, and arrange the storyboard accordingly.

Looking alike is not enough: two selfies of the same person months apart look very alike, and so do two
beaches. So the decision combines (numbers are in `Look`, see vision.py):

* the scene, compared with how much each picture resembles pictures from OTHER months. Those are certainly
  different events, so a likeness that February shares too counts for nothing;
* clothes: the same face in the same outfit speaks for the same day, in another outfit against it;
* time, where it is really known: pictures taken close together belong together sooner, and more than
  MAX_GAP hours apart never. Many files have no real date (Snapchat and messaging apps strip it, leaving only
  the day the file was copied). Those are matched on looks alone, which is how a friend's pictures that arrive
  months later still find their event.

The weights were tuned on two months with labelled events and checked against the final order of eight: see
README, "Group by event". What finished months teach on top of that is in taste.py.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import taste
from .vision import Look, unit

# how sure to be before two groups are joined (the evidence for it, as added up in `Evidence.between`)
STRICTNESS = {"very strict": 0.6, "strict": 0.45, "loose": 0.3}
DEFAULT_STRICTNESS = "strict"
RELATED = 0.05  # not sure enough to join, but alike enough to put undated pictures next to each other
NO_OTHERS = 0.75  # without other months to compare with, likeness scores come out this much higher

MAX_GAP = 14.0  # hours; one event does not span longer than a day out
NEAR_WEIGHT, NEAR_HOURS = 0.8, 1.5
SAME_FACE = 0.4  # cosine similarity from which two faces are the same person
OUTFIT_WEIGHT, OUTFIT_NEUTRAL = 0.8, 0.25  # likeness of clothes above/below neutral speaks for/against
BEST_SHARE, BEST_WEIGHT = 0.25, 0.3  # an outing has many scenes: its best matching quarter counts extra
NEVER = -9.0

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def real_time(item: dict, path: Path, folder: str = "") -> datetime | None:
    """When it was really taken (local time), or None if the file only knows when it was copied or exported."""
    name = path.name
    months = {MONTHS.index(m) + 1 for m in re.findall("|".join(MONTHS), folder.lower())}
    taken = None
    if item.get("taken") and not name.lower().startswith("snapchat"):  # Snapchat stamps the day of the export
        t = datetime.fromisoformat(item["taken"])
        if t.tzinfo:
            t = t.astimezone().replace(tzinfo=None)
        copied = path.exists() and abs(t.timestamp() - path.stat().st_mtime) < 2
        # a date in quite another month than the folder's is a copy date too (from before the file was moved)
        fits = not months or any((t + timedelta(days=d)).month in months for d in (-3, 0, 3))
        if fits and not copied:
            taken = t
    if taken is None and (m := re.search(r"(20\d{6})[_-](\d{6})", name)):
        try:
            t = datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S")
        except ValueError:
            return None
        if t.month in months:  # otherwise it is the day the picture was sent or saved
            taken = t
    return taken


def _likeness(looks: list[Look], others: list[list[Look]]) -> np.ndarray:
    """How alike the scenes are, minus how much both pictures resemble other months anyway."""
    n = len(looks)
    total = np.zeros((n, n))
    for part in ("scene", "texture"):
        mine = np.array([getattr(k, part) for k in looks])
        rest = [np.array([getattr(k, part) for k in month]) for month in others]
        mean = (np.concatenate(rest) if rest else mine).mean(0)
        mine = unit(mine - mean)
        usual = np.zeros(n)
        if rest:
            per_month = np.sort([np.sort(mine @ unit(r - mean).T, axis=1)[:, -2:].mean(1) for r in rest], axis=0)
            # leave out the closest month: a trip or party can continue across the end of a month
            usual = (per_month[:-1] if len(rest) > 1 else per_month).mean(0)
        total += mine @ mine.T - (usual[:, None] + usual[None]) / 2
    return total if others else total - NO_OTHERS


class Evidence:
    """For every pair of pictures: likeness, clothes of the people they share, and hours apart."""

    def __init__(self, looks: list[Look], times: list[datetime | None], others: list[list[Look]]):
        n = len(looks)
        self.like = _likeness(looks, others)
        self.outfit, self.shared = np.zeros((n, n)), np.zeros((n, n))
        who = np.array([i for i, k in enumerate(looks) for _ in k.faces], int)
        if len(who):
            faces = np.concatenate([k.faces for k in looks])
            worn = np.concatenate([k.outfits for k in looks])
            worn = unit(worn - worn.mean(0))
            a, b = np.nonzero((faces @ faces.T > SAME_FACE) & (who[:, None] != who[None]))
            np.add.at(self.outfit, (who[a], who[b]), (worn @ worn.T)[a, b])
            np.add.at(self.shared, (who[a], who[b]), 1)
        hours = np.array([t.timestamp() / 3600 if t else np.nan for t in times])
        self.dated = ~np.isnan(hours)
        self.hours = np.nan_to_num(np.abs(hours[:, None] - hours[None]), nan=np.inf)

    def between(self, a: list[int], b: list[int]) -> float:
        """How strongly the evidence says that these two groups are one event."""
        at = np.ix_(a, b)
        gap = self.hours[at].min()
        if np.isfinite(gap) and gap > MAX_GAP:
            return NEVER
        like = self.like[at]
        best = [np.sort(m)[-max(1, int(np.ceil(len(m) * BEST_SHARE))) :].mean() for m in (like.max(1), like.max(0))]
        score = (1 - BEST_WEIGHT) * like.mean() + BEST_WEIGHT * np.mean(best)
        if shared := self.shared[at].sum():
            clothes = self.outfit[at].sum() / shared - OUTFIT_NEUTRAL
            score += OUTFIT_WEIGHT * clothes * min(1, shared / 2)  # a single face can be a mix-up
        if np.isfinite(gap):
            score += NEAR_WEIGHT * np.exp(-gap / NEAR_HOURS)
        return float(score)


def cluster(ev: Evidence, sure: float, start: list[list[int]] | None = None, undated_only: bool = False) -> list[list[int]]:
    """Join the two groups with the strongest evidence, again and again, until none is `sure` enough.

    With `undated_only`, at least one of the two must have no known time at all.
    """
    groups = dict(enumerate(start or [[i] for i in range(len(ev.like))]))
    fixed = {k: bool(ev.dated[g].any()) for k, g in groups.items()}

    def score(a: int, b: int) -> float:
        return NEVER if undated_only and fixed[a] and fixed[b] else ev.between(groups[a], groups[b])

    table = np.full((len(groups), len(groups)), NEVER)
    for a in groups:
        for b in range(a):
            table[a, b] = table[b, a] = score(a, b)
    while len(groups) > 1:
        a, b = map(int, np.unravel_index(table.argmax(), table.shape))
        if table[a, b] < sure:
            break
        if fixed[b] and not fixed[a]:
            a, b = b, a  # what has a date leads
        groups[a] = groups[a] + groups.pop(b)
        fixed[a] |= fixed[b]
        table[b, :] = table[:, b] = NEVER
        for c in groups:
            if c != a:
                table[a, c] = table[c, a] = score(a, c)
    return list(groups.values())


def _inner_order(group: list[int], ev: Evidence, times: list[datetime | None]) -> list[int]:
    """By time; pictures without one go right after the picture they resemble most."""
    out = sorted((i for i in group if times[i]), key=lambda i: times[i])
    left = [i for i in group if not times[i]]
    if not out:
        out.append(left.pop(0))
    while left:
        table = ev.like[np.ix_(left, out)]
        i, j = np.unravel_index(table.argmax(), table.shape)
        out.insert(int(j) + 1, left.pop(int(i)))
    return out


def group_looks(
    looks: list[Look],
    times: list[datetime | None],
    others: list[list[Look]] = (),
    strictness: str = DEFAULT_STRICTNESS,
    learned: taste.Taste | None = None,
) -> list[list[list[int]]]:
    """Runs of groups: [[group, group, ...], ...], every picture in exactly one group (maybe on its own).

    A group is one event. Groups in the same run are probably related, and are only kept side by side.
    """
    ev = Evidence(taste.apply(learned, looks), times, [taste.apply(learned, m) for m in others if len(m) > 1])
    groups = cluster(ev, STRICTNESS.get(strictness, STRICTNESS[DEFAULT_STRICTNESS]))
    home = {i: n for n, g in enumerate(groups) for i in g}
    runs = cluster(ev, RELATED, groups, undated_only=True)
    ordered = [_inner_order(g, ev, times) for g in groups]
    return [[ordered[n] for n in dict.fromkeys(home[i] for i in run)] for run in runs]


def _clear(it: dict) -> None:
    it.pop("theme", None)
    it.pop("theme_n", None)


def arrange(tl: dict, runs: list[list[list[int]]], ids: list[str], times: list[datetime | None]) -> dict:
    """Pull each event together, starting from the order the storyboard has now.

    A run goes where its earliest dated picture is (or, without any date, its first picture). Everything else
    keeps its order, and colour cards and dropped items keep their places. `runs` index into `ids`.
    """
    where = {it["id"]: n for n, it in enumerate(tl["items"]) if it["keep"] and it["kind"] in ("photo", "video")}
    for it in tl["items"]:
        _clear(it)
    placed, seen, number = [], {}, 0
    for run in runs:
        run = [[i for i in g if ids[i] in where] for g in run]  # something may have been dropped meanwhile
        members = [i for g in run for i in g]
        if not members:
            continue
        dated = [i for i in members if times[i]]
        anchor = min(dated, key=lambda i: times[i]) if dated else min(members, key=lambda i: where[ids[i]])
        placed.append((where[ids[anchor]], run))
    placed.sort(key=lambda p: p[0])
    slots = sorted(where[ids[i]] for _, run in placed for g in run for i in g)
    order = []
    for _, run in placed:
        for g in run:
            items = [tl["items"][where[ids[i]]] for i in g]
            order += items
            if len(g) < 2:
                continue
            day = next((times[i] for i in g if times[i]), None)
            name = f"{day:%b} {day.day}" if day else "Event"
            seen[name] = seen.get(name, 0) + 1
            label = name if day and seen[name] == 1 else f"{name} #{seen[name]}"
            for it in items:
                it["theme"], it["theme_n"] = label, number
            number += 1
    for n, it in zip(slots, order, strict=True):
        tl["items"][n] = it
    return tl


def ungroup(tl: dict, times: dict[str, datetime | None] | None = None) -> dict:
    """Back to plain time order, forgetting the groups. Pictures without a real date go last."""
    times = times or {}

    def when(it: dict) -> tuple:
        t = times.get(it["id"])
        return (t is None, t or datetime.min, str(it.get("taken") or "~"), it["id"])

    slots = [n for n, it in enumerate(tl["items"]) if it["keep"] and it["kind"] in ("photo", "video")]
    for n, it in zip(slots, sorted((tl["items"][n] for n in slots), key=when)):
        tl["items"][n] = it
    for it in tl["items"]:
        _clear(it)
    return tl
