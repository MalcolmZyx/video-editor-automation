import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from yearvideo.fakedata import make_song
from yearvideo.ingest import find_tool
from yearvideo.monthtitle import LEAD, title_for, video_facts
from yearvideo.pipeline import build_timeline, load_config, replan, save_timeline
from yearvideo.render import render_month
from yearvideo.tribute import CLOSING, LINES, OPENING, SECONDS
from yearvideo.year import build_year


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["output"] = {"resolution": [320, 180], "fps": 10}
    return c


def photos(folder, names, color):
    (folder / "photos").mkdir(parents=True)
    (folder / "music").mkdir()
    for k, n in enumerate(names):
        Image.new("RGB", (320, 180), color[k % len(color)]).save(folder / "photos" / n, quality=95)
    make_song(folder / "music" / "s.wav", intro=0.5, music=30, outro=0.5, chorus=(5, 15))


def pixel(video, t):
    """Average colour of the frame at t."""
    r = subprocess.run([find_tool("ffmpeg"), "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1", "-f",
                        "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)  # fmt: skip
    return tuple(np.frombuffer(r.stdout, np.uint8).reshape(-1, 3).mean(axis=0))


def test_only_calendar_months_get_a_title():
    tl = {"items": [{"keep": True, "taken": "2025-10-03T10:00:00"}, {"keep": True, "taken": "2025-10-04T10:00:00"},
                    {"keep": True, "taken": "2026-12-01T10:00:00"}, {"keep": False, "taken": "2024-10-01T10:00:00"}]}  # fmt: skip
    assert title_for("01-October", tl) == ("October", "2025")
    assert title_for("05-May+June", {"items": []}) == ("May+June", "")
    assert title_for("00-Tribute", tl) is None
    assert title_for("Marching band", tl) is None


def test_tribute_plan_follows_the_file_names(tmp_path, cfg):
    d = tmp_path / "00-Tribute"
    photos(d, ["2 Vivi.jpg", "1 Nana.jpg", "4-Cersei.jpg", "3_Bubba.jpg"], ["red", "red", "red", "red"])  # look-alikes are kept
    tl = build_timeline(d, cfg)
    assert [c["text"] for c in tl["captions"]] == [*LINES, "Nana", "Vivi", "Bubba", "Cersei"]
    kept = [i for i in tl["items"] if i["keep"]]
    assert [i["kind"] for i in kept] == ["card", *["photo"] * 4, "card"]  # black, the photos, black
    assert [i["duration"] for i in kept[1:-1]] == [SECONDS] * 4
    assert tl["total"] == pytest.approx(OPENING + 4 * SECONDS + CLOSING)
    for c, i in zip(tl["captions"][2:], kept[1:-1], strict=True):
        assert i["start"] <= c["start"] < c["end"] <= i["start"] + SECONDS
    assert tl["audio_clips"][0]["fade_out"] == 6


def test_slow_zoom_moves_towards_the_picture(tmp_path, cfg):
    d = tmp_path / "01-October"
    photos(d, ["a.jpg"], ["black"])
    im = Image.new("RGB", (320, 180), "black")
    im.paste("white", (80, 45, 240, 135))  # a centred white box, a quarter of the frame
    im.save(d / "photos" / "a.jpg", quality=95)
    tl = build_timeline(d, cfg)
    tl["fade"].update(video_in=0, video_out=0)
    tl["items"][0].update(push=20, duration_override=3.0)
    out = render_month(replan(tl), d, d / "month.mp4")
    first, last = pixel(out, 0)[0], pixel(out, 2.8)[0]
    assert first == pytest.approx(255 / 4, abs=6)
    assert last == pytest.approx(255 / 4 * 1.187**2, abs=7)


def test_photos_fade_to_true_black(tmp_path, cfg):
    d = tmp_path / "01-October"
    photos(d, ["a.jpg"], [(200, 60, 60)])
    tl = build_timeline(d, cfg)
    tl["items"][0].update(fade_in=2.0, duration_override=4.0)
    out = render_month(replan(tl), d, d / "month.mp4")
    assert max(pixel(out, 0)) < 3  # not dark grey
    assert pixel(out, 3) == pytest.approx((200, 60, 60), abs=6)


def test_year_has_titles_and_keeps_months_untouched(tmp_path, cfg):
    photos(tmp_path / "00-Tribute", ["1 Nana.jpg"], ["blue"])
    photos(tmp_path / "01-October", ["a.jpg", "b.jpg", "c.jpg"], [(200, 30, 30), (30, 200, 30), (30, 30, 200)])
    total = 0
    for name in ("00-Tribute", "01-October"):
        d = tmp_path / name
        tl = build_timeline(d, cfg)
        save_timeline(tl, d / "timeline.json")
    out = build_year(tmp_path)
    months = [tmp_path / n / "month.mp4" for n in ("00-Tribute", "01-October")]
    total = sum(video_facts(m)[3] for m in months)
    assert video_facts(out)[3] == total + round(LEAD * 10)  # one lead-in, for October only
    r = subprocess.run([find_tool("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json",
                        str(out)], capture_output=True, text=True, check=True)  # fmt: skip
    length = {s["codec_type"]: float(s["duration"]) for s in json.loads(r.stdout)["streams"]}
    assert length["audio"] == pytest.approx(length["video"], abs=0.1)
    # after the title, a frame of the year is the same picture as in the month itself
    t0, late = video_facts(months[0])[3] / 10 + LEAD, video_facts(months[1])[3] / 10 - 1.5
    assert pixel(out, t0 + late) == pytest.approx(pixel(months[1], late), abs=12)

    stamps = {p: p.stat().st_mtime_ns for p in [*months, *(tmp_path / ".year_parts").glob("*.mp4")]}
    build_year(tmp_path)
    assert stamps == {p: p.stat().st_mtime_ns for p in stamps}  # nothing changed, so nothing is made again
