"""Clip speed, duplicate, and the year build noticing changed source files."""

import os
import subprocess

import pytest

from test_combine import duration
from test_server_year import Client, start
from yearvideo.combine import combine
from yearvideo.fakedata import generate_month
from yearvideo.ingest import find_tool
from yearvideo.pipeline import (
    build_timeline,
    duplicate_items,
    item_speed,
    load_config,
    load_timeline,
    replan,
    save_timeline,
    split_item,
)
from yearvideo.render import render_month, tempo_filters
from yearvideo.year import build_year, needs_render


@pytest.fixture
def cfg():
    c = load_config()
    c["output"] = {"resolution": [320, 180], "fps": 10}
    c["title"] = {"enabled": False, "seconds": 2}
    return c


def video_month(tmp_path, cfg):
    generate_month(tmp_path, n_photos=2, n_dupes=0, n_videos=1)
    tl = build_timeline(tmp_path, cfg)
    return tl, next(i for i in tl["items"] if i["kind"] == "video")


def test_speed_shortens_a_clip_and_only_videos_can_change_speed(tmp_path, cfg):
    tl, v = video_month(tmp_path, cfg)
    v["duration_override"] = None
    v["speed"] = 1.0
    normal = replan(tl)
    d1 = next(i for i in normal["items"] if i["id"] == v["id"])["duration"]
    v["speed"] = 2.0
    d2 = next(i for i in replan(tl)["items"] if i["id"] == v["id"])["duration"]
    assert d2 <= d1 + 1e-6
    photo = next(i for i in tl["items"] if i["kind"] == "photo")
    photo["speed"] = 3
    replan(tl)
    assert item_speed(photo) == 1.0 and photo["speed"] == 1.0
    v["speed"] = 99
    replan(tl)
    assert v["speed"] == 4.0
    v["speed"] = "abc"
    replan(tl)
    assert v["speed"] == 1.0


def test_tempo_filter_chains_stay_inside_what_ffmpeg_accepts():
    assert tempo_filters(1.5) == "atempo=1.5000"
    assert tempo_filters(4).count("atempo") == 2
    assert tempo_filters(0.25).count("atempo") == 2
    assert all(0.5 <= float(p.split("=")[1]) <= 2.0 for p in tempo_filters(0.3).split(","))


def test_a_sped_up_clip_renders_to_the_planned_length_with_sound(tmp_path, cfg):
    tl, v = video_month(tmp_path, cfg)
    v["speed"] = 2.0
    v["duration_override"] = 1.5  # plays 3 s of the source in 1.5 s
    v["keep_audio"] = True
    tl = replan(tl)
    out = render_month(tl, tmp_path, tmp_path / "m.mp4")
    assert duration(out) == pytest.approx(tl["total"], abs=0.8)
    streams = subprocess.run([find_tool("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out)],
                             capture_output=True, text=True, check=True).stdout
    assert "audio" in streams and "video" in streams


def test_slow_motion_also_renders(tmp_path, cfg):
    tl, v = video_month(tmp_path, cfg)
    v["speed"] = 0.25
    v["duration_override"] = 2.0
    out = render_month(replan(tl), tmp_path, tmp_path / "m.mp4")
    assert out.exists() and duration(out) > 1


def test_splitting_a_sped_up_clip_continues_where_the_first_half_stops(tmp_path, cfg):
    tl, v = video_month(tmp_path, cfg)
    v["speed"] = 2.0
    v["duration_override"] = 2.0
    v["src_in"], v["src_in_auto"] = 1.0, False
    tl = replan(tl)
    v = next(i for i in tl["items"] if i["id"] == v["id"])
    tl = split_item(tl, v["start"] + 1.0)  # 1 s into the clip = 2 s into the source
    a = next(i for i in tl["items"] if i["id"] == v["id"])
    b = tl["items"][tl["items"].index(a) + 1]
    assert b["src_in"] == pytest.approx(a["src_in"] + 2.0, abs=0.01) and b["speed"] == 2.0


def test_duplicate_makes_copies_after_the_last_one_that_play_the_same_file(tmp_path, cfg):
    generate_month(tmp_path, n_photos=4, n_dupes=0, n_videos=0, with_video=False)
    tl = build_timeline(tmp_path, cfg)
    ids = [i["id"] for i in tl["items"]][:2]
    new = duplicate_items(tl, ids)
    tl = replan(tl)
    order = [i["id"] for i in tl["items"]]
    assert len(new) == 2 and order[2:4] == new
    for old, n in zip(ids, new, strict=True):
        c = next(i for i in tl["items"] if i["id"] == n)
        assert c["src"] == old and c["keep"] and "#" in n
    out = render_month(tl, tmp_path, tmp_path / "m.mp4")
    assert out.exists()
    # a copy of a copy still points at the real file
    again = duplicate_items(tl, [new[0]])
    assert next(i for i in tl["items"] if i["id"] == again[0])["src"] == ids[0]
    with pytest.raises(ValueError):
        duplicate_items(tl, ["nope"])


def test_duplicate_survives_a_rescan(tmp_path, cfg):
    from yearvideo.pipeline import refresh_timeline

    generate_month(tmp_path, n_photos=3, n_dupes=0, n_videos=0, with_video=False)
    tl = build_timeline(tmp_path, cfg)
    new = duplicate_items(tl, [tl["items"][0]["id"]])
    tl = refresh_timeline(replan(tl), tmp_path)
    assert new[0] in [i["id"] for i in tl["items"]]
    assert len([i for i in tl["items"] if i["id"] == tl["items"][0]["id"]]) == 1


def test_duplicate_endpoint_returns_new_ids_but_never_stores_them(tmp_path, cfg):
    generate_month(tmp_path, n_photos=3, n_dupes=0, n_videos=0, with_video=False)
    save_timeline(build_timeline(tmp_path, cfg), tmp_path / "timeline.json")
    server = start(tmp_path)
    try:
        c = Client(server)
        first = load_timeline(tmp_path / "timeline.json")["items"][0]["id"]
        body = c.post("/api/duplicate", {"ids": [first]})
        assert len(body["_new_ids"]) == 1
        assert "_new_ids" not in load_timeline(tmp_path / "timeline.json")
    finally:
        server.shutdown()


def test_year_build_rerenders_a_combined_month_when_a_source_photo_changes(tmp_path, cfg):
    for name, seed in (("01-Jan", 1), ("02-Feb", 2)):
        generate_month(tmp_path / name, n_photos=3, n_dupes=0, n_videos=0, with_video=False, seed=seed)
        save_timeline(build_timeline(tmp_path / name, cfg), tmp_path / name / "timeline.json")
    dest = combine(tmp_path, ["01-Jan", "02-Feb"])
    build_year(tmp_path)
    mp4 = dest / "month.mp4"
    tl = load_timeline(dest / "timeline.json")
    assert not needs_render(dest, tl, mp4)
    before = mp4.stat().st_mtime_ns
    photo = next(tmp_path.glob("02-Feb/photos/*.jpg"))
    later = mp4.stat().st_mtime + 30
    os.utime(photo, (later, later))
    assert needs_render(dest, tl, mp4)
    build_year(tmp_path)
    assert mp4.stat().st_mtime_ns > before
    os.utime(photo, (before / 1e9 - 60, before / 1e9 - 60))  # the file is no newer than the video now
    assert not needs_render(dest, load_timeline(dest / "timeline.json"), mp4)


def test_a_missing_source_file_is_reported_instead_of_using_a_stale_video(tmp_path, cfg):
    generate_month(tmp_path, n_photos=3, n_dupes=0, n_videos=0, with_video=False)
    tl = build_timeline(tmp_path, cfg)
    save_timeline(tl, tmp_path / "timeline.json")
    mp4 = tmp_path / "month.mp4"
    render_month(tl, tmp_path, mp4)
    assert not needs_render(tmp_path, tl, mp4)
    (tmp_path / tl["items"][0]["id"]).unlink()
    assert needs_render(tmp_path, tl, mp4)


def test_files_sorted_into_subfolders_after_planning_keep_every_edit(tmp_path, cfg):
    """Planned with the files loose in the month folder, then sorted into photos/ and videos/."""
    import shutil

    generate_month(tmp_path, n_photos=5, n_dupes=0, n_videos=1)
    for f in [*tmp_path.glob("photos/*"), *tmp_path.glob("videos/*")]:
        shutil.move(str(f), str(tmp_path / f.name))
    tl = build_timeline(tmp_path, cfg)
    photos = [i for i in tl["items"] if i["kind"] == "photo"]
    assert all("/" not in i["id"] for i in photos)
    photos[0]["keep"] = False
    photos[1]["duration_override"] = 4.0
    order = [i["id"] for i in tl["items"]][::-1]
    tl["items"] = sorted(tl["items"], key=lambda i: order.index(i["id"]))  # a hand-made order
    tl = replan(tl)
    tl = split_item(tl, next(i for i in tl["items"] if i["keep"])["start"] + 1.0)
    save_timeline(tl, tmp_path / "timeline.json")
    before = [(i["id"].split("#")[0], i["keep"], i["duration_override"]) for i in tl["items"]]
    for f in tmp_path.glob("*.*"):  # now sort them, like the user did
        if f.suffix.lower() in (".jpg", ".mp4"):
            sub = "videos" if f.suffix.lower() == ".mp4" else "photos"
            shutil.move(str(f), str(tmp_path / sub / f.name))
    server = start(tmp_path)  # just opening the month in the editor repairs it
    try:
        healed = Client(server).json("/api/timeline")
    finally:
        server.shutdown()
    after = [(i["id"].split("#")[0].split("/")[-1], i["keep"], i["duration_override"]) for i in healed["items"]]
    assert after == before
    assert all((tmp_path / (i.get("src") or i["id"])).exists() for i in healed["items"] if i["kind"] != "card")
    assert any("#" in i["id"] and i["id"].startswith(("photos/", "videos/")) for i in healed["items"])


def test_a_really_deleted_file_is_not_matched_to_a_different_file(tmp_path, cfg):
    from yearvideo.pipeline import relink_moved

    tl = {"items": [{"id": "a.jpg", "kind": "photo"}, {"id": "b.jpg", "kind": "photo"}]}
    remap = relink_moved(tl, {"photos/a.jpg", "x/b.jpg", "y/b.jpg", "photos/c.jpg"})
    assert remap == {"a.jpg": "photos/a.jpg"}  # b.jpg is ambiguous: left alone, never guessed
