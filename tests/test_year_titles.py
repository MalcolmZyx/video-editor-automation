import json
import subprocess

import pytest
from PIL import Image

from yearvideo.fakedata import make_song
from yearvideo.ingest import find_tool
from yearvideo.monthtitle import LEAD, title_for, video_facts
from yearvideo.pipeline import build_timeline, load_config, save_timeline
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
    r = subprocess.run([find_tool("ffmpeg"), "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1", "-vf",
                        "scale=1:1:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)  # fmt: skip
    return tuple(r.stdout[:3])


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
    assert [c["text"] for c in tl["captions"]] == ["Nana", "Vivi", "Bubba", "Cersei"]
    assert [i["duration"] for i in tl["items"] if i["keep"]] == [5.0] * 4
    assert tl["total"] == pytest.approx(20)
    for c, i in zip(tl["captions"], tl["items"], strict=True):
        assert i["start"] <= c["start"] < c["end"] <= i["start"] + 5
    clip = tl["audio_clips"][0]
    assert clip["src_out"] - clip["src_in"] == pytest.approx(20) and clip["fade_out"] == 4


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
