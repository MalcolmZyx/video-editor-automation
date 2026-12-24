import os
from datetime import datetime, timedelta

import numpy as np
import pytest

from test_server_extras import served  # noqa: F401 - fixture
from yearvideo import taste, themes, vision
from yearvideo.vision import Look, unit

MODELS = vision.model_dir()  # the real one: tests get an empty cache folder of their own
NOON = datetime(2026, 5, 19, 12)
RNG = np.random.default_rng(3)
PLACES, PEOPLE, CLOTHES = (unit(RNG.normal(size=(6, d))) for d in (768, 128, 768))


def look(place, person=None, outfit=None, noise=0.4):
    """A made-up picture: somewhere, perhaps with somebody wearing something."""

    def near(v):
        return unit(v + noise * unit(RNG.normal(size=v.shape))).astype("f")

    some = person is not None
    return Look(
        near(PLACES[place]), near(PLACES[place]),
        near(PEOPLE[person])[None] if some else np.zeros((0, 128), "f"),
        near(CLOTHES[outfit])[None] if some else np.zeros((0, 768), "f"),
    )  # fmt: skip


def other_months(places=()):
    return [[Look(*(unit(RNG.normal(size=768)).astype("f") for _ in "ab"), np.zeros((0, 128)), np.zeros((0, 768)))
             for _ in range(20)] + [look(p) for p in places for _ in range(3)] for _ in range(3)]  # fmt: skip


def events(looks, times=None, others=None, strictness="strict"):
    runs = themes.group_looks(looks, times or [None] * len(looks), other_months() if others is None else others, strictness)
    assert sorted(i for r in runs for g in r for i in g) == list(range(len(looks)))  # nothing lost or doubled
    return sorted(sorted(g) for r in runs for g in r)


def test_same_place_is_one_event_and_a_loner_stays_alone():
    assert events([look(0), look(1), look(0), look(1), look(2)]) == [[0, 2], [1, 3], [4]]
    assert events([look(0), look(1), look(0), look(1), look(2)], others=[]) == [[0, 2], [1, 3], [4]]  # a single month


def test_a_place_on_different_days_is_two_events_but_an_undated_picture_still_joins():
    day2 = NOON + timedelta(days=1)
    looks = [look(0) for _ in range(4)]
    assert events(looks, [NOON, NOON + timedelta(hours=1), day2, day2 + timedelta(hours=1)]) == [[0, 1], [2, 3]]
    assert events(looks[:3], [NOON, NOON + timedelta(hours=1), None]) == [[0, 1, 2]]  # sent by a friend later


def test_clothes_decide_when_the_same_person_is_in_both():
    a, b = PLACES[0].copy(), PLACES[1].copy()
    try:
        PLACES[1] = unit(a + 1.6 * unit(b))  # a place that is only somewhat like the first
        same = [look(0, 0, 0, 0.1), look(0, 0, 0, 0.1), look(1, 0, 0, 0.1), look(1, 0, 0, 0.1)]
        changed = same[:2] + [look(1, 0, 1, 0.1), look(1, 0, 1, 0.1)]
        between = [themes.Evidence(x, [None] * 4, other_months()).between([0, 1], [2, 3]) for x in (same, changed)]
        assert between[0] > between[1] + 0.3
    finally:
        PLACES[1] = b


def test_likeness_that_other_months_share_does_not_count():
    looks = [look(0), look(0), look(1), look(1)]
    usual = other_months(places=[0])  # place 0 turns up every month (the sofa at home), place 1 only now
    ev = themes.Evidence(looks, [None] * 4, usual)
    assert ev.between([2], [3]) > ev.between([0], [1]) + 0.3


def test_real_time_only_believes_dates_that_mean_something(tmp_path):
    def f(name, taken=None):
        p = tmp_path / name
        p.write_bytes(b"x")
        os.utime(p, (1_790_000_000, 1_790_000_000))
        return themes.real_time({"taken": taken or datetime.fromtimestamp(1_790_000_000).isoformat()}, p, "08-May")

    assert f("a.jpg", "2026-05-19T12:00:00") == NOON  # from the camera
    assert f("b.jpg") is None  # only the day the file was copied
    assert f("b.jpg", "2026-10-23T08:30:03") is None  # copied in October, then moved again
    assert f("a.jpg", "2026-06-01T01:00:00")  # a night out that ended in the next month
    assert f("20260519_120000.jpg") == NOON  # the name knows better
    assert f("IMG_20261220_115203.heic") is None  # named after the day a friend sent it, not a May picture
    assert f("Snapchat-1.mp4", "2026-05-28T19:34:00Z") is None  # the day it was exported
    utc = f("c.mp4", "2026-05-19T12:00:00Z")
    assert utc.tzinfo is None and utc.timestamp() == datetime.fromisoformat("2026-05-19T12:00:00+00:00").timestamp()


def make_tl():
    def it(i, kind="photo", keep=True, taken=None):
        return {"id": i, "kind": kind, "keep": keep, "taken": taken}

    return {"items": [it("a"), it("b"), it("card", "card"), it("c"), it("gone", keep=False), it("d")]}


def test_arrange_keeps_the_present_order_cards_and_dropped_items():
    tl, ids = make_tl(), ["a", "b", "c", "d"]
    day = [None, None, NOON, NOON + timedelta(hours=1)]
    themes.arrange(tl, [[[0]], [[1, 3]], [[2]]], ids, [None] * 4)
    assert [i["id"] for i in tl["items"]] == ["a", "b", "card", "d", "gone", "c"]
    assert {i["id"] for i in tl["items"] if i.get("theme")} == {"b", "d"}
    themes.arrange(tl, [[[2, 0]], [[1]], [[3]]], ids, day)  # c has the date, so a comes to c
    assert [i["id"] for i in tl["items"]] == ["b", "d", "card", "c", "gone", "a"]
    assert {i["id"]: i.get("theme") for i in tl["items"] if i.get("theme")} == {"a": "May 19", "c": "May 19"}
    themes.ungroup(tl, dict(zip(ids, day)))
    assert [i["id"] for i in tl["items"]] == ["c", "d", "card", "a", "gone", "b"]  # undated ones last
    assert not any("theme" in i for i in tl["items"])


def test_arrange_survives_an_item_dropped_while_grouping_ran():
    tl = make_tl()
    tl["items"][1]["keep"] = False
    themes.arrange(tl, [[[1, 3]], [[0, 2]]], ["a", "b", "c", "d"], [None] * 4)
    assert sorted(i["id"] for i in tl["items"]) == ["a", "b", "c", "card", "d", "gone"]
    assert [i["id"] for i in tl["items"] if i.get("theme")] == ["a", "c"]


def test_endpoint_only_groups_kept_items_and_ungroups(served, monkeypatch):  # noqa: F811
    c, _month = served
    tl = c.json("/api/timeline")
    drop = next(i for i in tl["items"] if i["kind"] == "photo")
    drop["keep"] = False
    c.post("/api/timeline", tl)
    seen = []

    def fake(paths, people=True, progress=None):
        seen.extend(paths)
        progress(len(paths))
        return [look(n % 2) for n in range(len(paths))]

    monkeypatch.setattr(vision, "looks", fake)
    monkeypatch.setattr(vision, "available", lambda: True)
    monkeypatch.setattr(vision, "ensure_models", lambda: None)
    out = c.post("/api/themes", {"action": "group"})
    kept = [i for i in out["items"] if i["keep"] and i["kind"] != "card"]
    assert len(seen) == len(kept) and all(p.exists() for p in seen)  # a picture of each, clips included
    assert any("theme" in i for i in kept)
    assert "theme" not in next(i for i in out["items"] if i["id"] == drop["id"])
    assert c.json("/api/themes_status") == {"phase": "", "done": 0, "total": 0, "learned": 0}
    back = c.post("/api/themes", {"action": "ungroup"})
    assert not any("theme" in i for i in back["items"])


def month_of(events, nuisance, size=5, wobble=2.0):
    """Pictures in final order: events one after another, each picture off along the same few directions."""

    def one(place):
        v = unit(place + wobble * RNG.normal(size=len(nuisance)) @ nuisance / len(nuisance) ** 0.5).astype("f")
        return Look(v, v, np.zeros((0, 128), "f"), np.zeros((0, 768), "f"))

    return [one(p) for p in unit(RNG.normal(size=(events, 768))) for _ in range(size)]


def test_finished_months_teach_which_differences_do_not_matter():
    light = unit(RNG.normal(size=(6, 768)))  # e.g. brightness: the same picture-to-picture change everywhere
    months, new = [month_of(8, light) for _ in range(4)], month_of(8, light)
    learned = taste.learn(months)
    usual = [k for m in months for k in m]
    assert taste.agreement(taste.apply(learned, new), taste.apply(learned, usual)) > taste.agreement(new, usual) + 0.05
    again = taste.learn(months)  # remembered on disk
    assert all(np.array_equal(again[p], learned[p]) for p in taste.PARTS)
    assert len(themes.group_looks(new, [None] * len(new), months, learned=learned)) > 0


def test_nothing_is_learned_from_too_little_or_from_a_random_order():
    light = unit(RNG.normal(size=(6, 768)))
    months = [month_of(8, light) for _ in range(4)]
    assert taste.learn(months[:2]) is None  # cannot be checked
    assert taste.learn([m[:5] for m in months]) is None
    noise = [month_of(40, light, size=1, wobble=0.0) for _ in range(4)]  # neighbours have nothing in common
    assert taste.learn(noise) is None
    assert taste.apply(None, months[0]) is months[0]


def test_only_months_with_a_final_video_are_examples_and_never_the_month_itself(tmp_path, monkeypatch):
    from yearvideo.fakedata import generate_month
    from yearvideo.server import App

    names = ["01-January", "02-February", "03-March", "04-April", "05-May"]
    for n in names:
        generate_month(tmp_path / n, n_photos=4, n_dupes=0, n_videos=0)
    app = App(tmp_path)
    for n in names:
        app.months[n].timeline()
    for n in names[:3] + names[4:]:
        (tmp_path / n / "month.mp4").write_bytes(b"x")
    seen = {}

    def learn(months):
        seen["sizes"] = [len(m) for m in months]

    asked = []
    monkeypatch.setattr(taste, "learn", learn)
    monkeypatch.setattr(vision, "available", lambda: True)
    monkeypatch.setattr(vision, "ensure_models", lambda: None)
    monkeypatch.setattr(vision, "looks", lambda p, people=True, progress=None: asked.append((p, people)) or [look(0) for _ in p])
    may = app.months["05-May"]
    may.group_themes(True, others=app.other_months(may))
    kept = [len([i for i in app.months[n].timeline()["items"] if i["keep"]]) for n in names[:3]]
    assert seen["sizes"] == kept  # January to March; not April (unfinished), not May (the one being grouped)
    assert asked[0][1] and all("05-May" in str(p) for p in asked[0][0])
    assert not any("05-May" in str(p) for paths, _ in asked[1:] for p in paths)


@pytest.mark.skipif(not (vision.available() and vision.installed()), reason="models not installed")
def test_real_models_tell_pictures_apart_and_remember(tmp_path, monkeypatch):
    from PIL import Image

    paths = []
    for n, colour in enumerate([(250, 250, 250), (245, 245, 250), (5, 5, 10)]):
        paths.append(tmp_path / f"{n}.jpg")
        Image.new("RGB", (300, 200), colour).save(paths[-1])
    monkeypatch.setattr(vision, "model_dir", lambda: MODELS)
    monkeypatch.setenv("YEARVIDEO_CACHE", str(tmp_path / "cache"))
    a, b, c = vision.looks(paths)
    assert a.scene @ b.scene > a.scene @ c.scene and a.faces.shape == (0, 128)
    monkeypatch.setattr(vision, "Vision", None)  # a second look must come from disk
    assert np.allclose(vision.looks(paths)[0].scene, a.scene, atol=1e-2)
