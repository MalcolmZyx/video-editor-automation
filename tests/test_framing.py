"""Rotate, mirror, zoom, move and the blurred backdrop: checked on the pixels ffmpeg actually produces."""

import subprocess

import pytest
from PIL import Image, ImageDraw

from test_combine import duration
from yearvideo.fakedata import generate_month
from yearvideo.framing import ITEM_DEFAULTS, framing, framing_filter, normal_angle, place
from yearvideo.ingest import find_tool
from yearvideo.pipeline import build_timeline, duplicate_items, load_config, replan
from yearvideo.render import render_month

W, H = 320, 180
RED, GREEN, BLUE, WHITE, BLACK = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)


@pytest.fixture
def quads(tmp_path):
    """A tall 100x200 picture: red top-left, green top-right, blue bottom-left, white bottom-right."""
    im = Image.new("RGB", (100, 200))
    d = ImageDraw.Draw(im)
    for box, c in (((0, 0, 49, 99), RED), ((50, 0, 99, 99), GREEN), ((0, 100, 49, 199), BLUE), ((50, 100, 99, 199), WHITE)):
        d.rectangle(box, fill=c)
    p = tmp_path / "quads.png"
    im.save(p)
    return p


def shot(src, tmp_path, **over):
    f = {**ITEM_DEFAULTS, "background": "black", "blur": 1.0, **over}
    out = tmp_path / "out.png"
    subprocess.run([find_tool("ffmpeg"), "-y", "-v", "error", "-loop", "1", "-framerate", "10", "-t", "0.5", "-i", str(src),
                    "-vf", framing_filter(f, (100, 200), W, H, 10), "-frames:v", "1", str(out)], check=True)  # fmt: skip
    with Image.open(out) as im:
        assert im.size == (W, H)
        return im.convert("RGB")


def near(px, want, tol=40):
    assert all(abs(a - b) <= tol for a, b in zip(px, want, strict=True)), f"{px} is not {want}"


def test_fit_keeps_black_sides(quads, tmp_path):
    im = shot(quads, tmp_path)  # 90 px wide in the middle: x 115..205
    near(im.getpixel((20, 90)), BLACK)
    near(im.getpixel((135, 40)), RED)
    near(im.getpixel((185, 40)), GREEN)
    near(im.getpixel((135, 140)), BLUE)


def test_quarter_turns_refit_the_frame(quads, tmp_path):
    im = shot(quads, tmp_path, rotate=90)  # now 2:1, so 320x160
    near(im.getpixel((80, 50)), BLUE)
    near(im.getpixel((240, 50)), RED)
    near(im.getpixel((160, 3)), BLACK)
    im = shot(quads, tmp_path, rotate=-90)
    near(im.getpixel((80, 50)), GREEN)
    near(im.getpixel((240, 130)), BLUE)
    im = shot(quads, tmp_path, rotate=180)
    near(im.getpixel((135, 40)), WHITE)
    near(im.getpixel((185, 140)), RED)


def test_mirror(quads, tmp_path):
    im = shot(quads, tmp_path, flip=True)
    near(im.getpixel((135, 40)), GREEN)
    near(im.getpixel((185, 40)), RED)


def test_zoom_and_move(quads, tmp_path):
    im = shot(quads, tmp_path, zoom=4.0)  # wider than the frame
    near(im.getpixel((10, 40)), RED)
    near(im.getpixel((310, 140)), WHITE)
    im = shot(quads, tmp_path, pos_x=0.25)  # moved right by a quarter of the frame
    near(im.getpixel((135, 40)), BLACK)
    near(im.getpixel((215, 40)), RED)
    im = shot(quads, tmp_path, zoom=4.0, pos_y=1.0)  # pushed down, so the top of the picture is in view
    near(im.getpixel((10, 90)), RED)
    near(im.getpixel((310, 90)), GREEN)


def test_straighten_turns_clockwise_without_resizing(quads, tmp_path):
    im = shot(quads, tmp_path, rotate=30)
    near(im.getpixel((10, 10)), BLACK)
    # a point straight above the centre, turned 30 degrees clockwise, lands up and to the right
    near(im.getpixel((160 + 22 + 5, 90 - 39 + 5)), GREEN)
    near(im.getpixel((118, 5)), BLACK)  # a corner the straight picture covered


def test_blur_fills_the_sides(quads, tmp_path):
    im = shot(quads, tmp_path, background="blur")
    side = im.getpixel((20, 40))
    assert max(side) > 60 and max(side) < 200  # the picture's colours, darkened
    near(im.getpixel((135, 40)), RED)  # the picture itself stays sharp and bright


@pytest.mark.parametrize("over", [{"pos_x": 3.0}, {"zoom": 0.25}, {"zoom": 8.0, "rotate": 47.5, "flip": True, "background": "blur"},
                                  {"rotate": -135.0, "pos_x": -0.4, "pos_y": 0.3}])  # fmt: skip
def test_extreme_settings_still_render(quads, tmp_path, over):
    shot(quads, tmp_path, **over)


def test_only_the_visible_part_is_scaled():
    p = place(4000, 3000, 1920, 1080, {**ITEM_DEFAULTS, "zoom": 8.0})
    assert p["size"][0] <= 1920 + 20 and p["size"][1] <= 1080 + 20
    assert place(4000, 3000, 1920, 1080, {**ITEM_DEFAULTS, "pos_x": 3.0})["crop"] is None


def test_plain_items_are_left_alone_and_the_month_background_applies():
    it = {"kind": "photo", **ITEM_DEFAULTS}
    assert framing({}, it) is None
    assert framing({"frame": {"background": "blur", "blur": 2}}, it)["background"] == "blur"
    assert framing({"frame": {"background": "blur"}}, {**it, "background": "black"}) is None
    assert framing({"frame": {"background": "blur"}}, {"kind": "card"}) is None
    assert normal_angle(270) == -90 and normal_angle(-180) == 180 and normal_angle(720) == 0


def test_render_month_with_framed_items(tmp_path):
    cfg = load_config()
    cfg["output"] = {"resolution": [W, H], "fps": 10}
    cfg["title"] = {"enabled": False, "seconds": 2}
    generate_month(tmp_path, n_photos=2, n_dupes=0, n_videos=1)
    tl = build_timeline(tmp_path, cfg)
    assert tl["frame"] == {"background": "black", "blur": 1.0}
    tl["frame"]["background"] = "blur"
    a, b, c = tl["items"]
    a.update(rotate=90, zoom="junk", flip="yes")
    b.update(rotate=7.5, zoom=1.8, pos_x=0.2, background="black")
    c.update(rotate=450, zoom=99, speed=2.0 if c["kind"] == "video" else 1.0)
    tl["transition"] = {"type": "fade", "seconds": 0.5, "align": "center"}
    tl = replan(tl)
    a, b, c = tl["items"]
    assert (a["zoom"], a["flip"], c["rotate"], c["zoom"]) == (1.0, False, 90, 8.0)
    copy = duplicate_items(tl, [b["id"]])[0]
    tl = replan(tl)
    assert next(i for i in tl["items"] if i["id"] == copy)["pos_x"] == 0.2  # copies keep the framing
    out = render_month(tl, tmp_path, tmp_path / "out" / "month.mp4", encoder="libx264")
    assert abs(duration(out) - tl["total"]) < 0.3


def test_older_timelines_gain_the_settings_without_changing_the_picture(tmp_path):
    cfg = load_config()
    generate_month(tmp_path, n_photos=2, n_dupes=0, n_videos=0)
    tl = build_timeline(tmp_path, cfg)
    del tl["frame"]
    for i in tl["items"]:
        for k in ITEM_DEFAULTS:
            del i[k]
    tl = replan(tl)
    assert tl["frame"]["background"] == "black"
    assert all(framing(tl, i) is None for i in tl["items"])


def test_size_of_a_clip_whose_edges_are_cut_when_played(monkeypatch):
    """iPhone Live Photo clips carry a crop; planning for the uncut size made ffmpeg refuse the clip."""
    import json
    from types import SimpleNamespace

    from yearvideo import ingest

    stream = {"width": 1920, "height": 1440, "side_data_list": [
        {"crop_top": 66, "crop_bottom": 66, "crop_left": 88, "crop_right": 88}, {"rotation": -90}]}  # fmt: skip
    out = json.dumps({"streams": [stream], "format": {"duration": "1.6"}})
    monkeypatch.setattr(ingest.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert ingest._video_info(ingest.Path("clip.mp4"))[:2] == (1308, 1744)
