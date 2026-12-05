"""The rendered video lasts exactly as long as its pictures: nothing at the end is ever cut off."""

import subprocess

import numpy as np

from yearvideo.fakedata import generate_month
from yearvideo.ingest import find_tool
from yearvideo.pipeline import build_timeline, load_config, make_card, replan
from yearvideo.render import render_month

FPS = 10
COLOURS = ["#ff0000", "#00ff00"]


def pixels(mp4):
    """The centre pixel of every frame."""
    raw = subprocess.run([find_tool("ffmpeg"), "-v", "error", "-i", str(mp4), "-vf", "crop=2:2,scale=1:1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(int)


def stream_seconds(mp4, kind):
    out = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", kind, "-show_entries", "stream=duration",
                          "-of", "csv=p=0", str(mp4)], check=True, capture_output=True, text=True).stdout  # fmt: skip
    return float(out.strip())


def test_many_uneven_lengths_do_not_push_the_end_off(tmp_path):
    cfg = load_config()
    cfg["output"] = {"resolution": [160, 90], "fps": FPS}
    cfg["title"] = {"enabled": False, "seconds": 2}
    generate_month(tmp_path, n_photos=1, n_dupes=0, n_videos=0)
    tl = build_timeline(tmp_path, cfg)
    # 40 items of 1.52 s with 0.57 s blends: none is a whole number of frames
    tl["items"] = [make_card(tl, color=COLOURS[n % 2], seconds=1.52) for n in range(39)]
    tl["items"].append(make_card(tl, color="#0000ff", seconds=1.52))
    tl["manual_timing"] = True
    tl["transition"] = {"type": "fade", "seconds": 0.57, "align": "center"}
    tl["fade"].update(video_in=0.0, video_out=0.0)
    tl = replan(tl)
    out = render_month(tl, tmp_path, tmp_path / "out" / "month.mp4", encoder="libx264")
    px = pixels(out)
    assert abs(len(px) - tl["total"] * FPS) <= 1
    for it in tl["items"]:  # every item is on screen at the time the editor says it is
        r, g, b = px[min(len(px) - 1, int((it["start"] + it["duration"] / 2) * FPS))]
        want = it["color"]
        assert (r > 150, g > 150, b > 150) == (want == "#ff0000", want == "#00ff00", want == "#0000ff"), it["start"]
    last_blue = sum(1 for p in px if p[2] > 200)
    assert last_blue >= 8  # the final item keeps its clear screen time
    # the sound covers the whole picture even though the song is a different length
    assert abs(stream_seconds(out, "a:0") - stream_seconds(out, "v:0")) < 0.15
