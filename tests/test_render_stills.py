"""Pictures saved with stray bytes after the image (some phone apps do this) must still render."""

import pytest
from PIL import Image

from test_combine import duration
from yearvideo import render
from yearvideo.pipeline import build_timeline, load_config, replan
from yearvideo.render import render_month


@pytest.mark.parametrize("name", ["snap.png", "snap.jpg"])  # the .jpg is really a PNG, as Snapchat saves them
def test_picture_with_trailing_bytes_renders(tmp_path, monkeypatch, name):
    monkeypatch.setattr(render, "PIECE_LIMIT", 60)  # fail rather than hang if this ever comes back
    cfg = load_config()
    cfg["output"] = {"resolution": [320, 180], "fps": 10}
    cfg["title"] = {"enabled": False, "seconds": 2}
    p = tmp_path / name
    Image.effect_noise((600, 1300), 80).convert("RGBA").save(p, format="PNG")
    p.write_bytes(p.read_bytes() + b"\x06" * 6)
    Image.new("RGB", (400, 300), (200, 40, 40)).save(tmp_path / "other.jpg")
    tl = build_timeline(tmp_path, cfg)
    tl["transition"] = {"type": "fade", "seconds": 0.5, "align": "center"}
    tl = replan(tl)
    out = render_month(tl, tmp_path, tmp_path / "out" / "month.mp4", encoder="libx264")
    assert abs(duration(out) - tl["total"]) < 0.3


def test_stuck_ffmpeg_is_stopped_and_names_the_file():
    ff = render.find_tool("ffmpeg")
    with pytest.raises(RuntimeError, match="stuck.*testsrc"):
        render._run([ff, "-v", "error", "-re", "-f", "lavfi", "-i", "testsrc", "-f", "null", "-"], limit=1)


def test_render_reports_progress_and_ends_with_the_picture(tmp_path):
    """No captions means the picture is copied, not re-encoded: the padded sound must not run on forever."""
    cfg = load_config()
    cfg["output"] = {"resolution": [320, 180], "fps": 10}
    cfg["title"] = {"enabled": False, "seconds": 2}
    for i in range(3):
        Image.new("RGB", (400, 300), (40 * i, 90, 200)).save(tmp_path / f"p{i}.jpg")
    tl = replan(build_timeline(tmp_path, cfg))
    tl["captions"] = []
    seen: list[float] = []
    out = render_month(tl, tmp_path, tmp_path / "out" / "month.mp4", encoder="libx264", progress=seen.append)
    assert abs(duration(out) - tl["total"]) < 0.3
    assert seen[0] == 0 and seen == sorted(seen) and 0.5 < seen[-1] <= 1
