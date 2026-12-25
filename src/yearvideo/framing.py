"""How a photo or clip sits in the frame: rotation, mirroring, zoom, position and what fills the rest.

The editor's live preview (ui.html, drawFraming) follows the same rules:

0. keep only the `crop` part of the picture, if one is set: from here on that part is the picture;
1. mirror the picture, then rotate it by the nearest quarter turn;
2. scale that to fit inside the frame, times `zoom`;
3. rotate by whatever angle is left over (straightening), without changing the size;
4. put its centre at the middle of the frame moved by (`pos_x`, `pos_y`) frame widths / heights.

Whatever the picture does not cover is black, or a blurred and dimmed copy of the picture itself.
"""

from __future__ import annotations

import math

BACKGROUNDS = ("black", "blur")
ITEM_DEFAULTS = {"rotate": 0.0, "zoom": 1.0, "pos_x": 0.0, "pos_y": 0.0, "flip": False, "background": None, "push": 0.0,
                 "crop": None}  # fmt: skip
ZOOM_RANGE = (0.25, 8.0)
POS_RANGE = (-3.0, 3.0)
BLUR_RANGE = (0.25, 3.0)
PUSH_RANGE = (0.0, 30.0)  # a slow zoom while the item is on screen, in % by its end
BLUR_SIGMA = 0.03  # blur radius at strength 1, as a fraction of the frame height
BLUR_DIM = 0.7  # the blurred backdrop is darkened so the picture stands out
# Photos arrive full-range and most videos limited-range. One range and colour matrix for everything keeps
# brightness steady in every player, and makes fades end in true black. `scale` holds no history, so a change of
# format in the middle of a file can't upset it.
EVEN = (
    "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p,"
    "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"
)
CROP_MIN = 0.03  # the smallest part of the picture, per side, that a crop may keep
_SHRINK = 4  # the backdrop is blurred at a quarter of the size: same look, far less work


def normal_angle(deg: float) -> float:
    """Any angle as -180 < a <= 180."""
    a = math.fmod(deg, 360.0)
    if a <= -180:
        a += 360
    elif a > 180:
        a -= 360
    return round(a, 2) + 0.0


def normal_crop(c) -> list[float] | None:
    """A crop as [left, top, right, bottom], each 0..1 of the upright picture; None when it keeps everything."""
    if not isinstance(c, (list, tuple)) or len(c) != 4:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in c):
        return None
    x0, y0, x1, y1 = (round(min(1.0, max(0.0, float(v))), 4) for v in c)
    if x1 - x0 < CROP_MIN or y1 - y0 < CROP_MIN or [x0, y0, x1, y1] == [0, 0, 1, 1]:
        return None
    return [x0, y0, x1, y1]


def crop_box(c: list[float], sw: int, sh: int) -> tuple[int, int, int, int]:
    """The crop in whole pixels of a sw x sh picture: width, height, x, y."""
    x, y = min(sw - 1, round(c[0] * sw)), min(sh - 1, round(c[1] * sh))
    return max(1, round(c[2] * sw) - x), max(1, round(c[3] * sh) - y), x, y


def framing(tl: dict, it: dict) -> dict | None:
    """The item's framing with the month's background filled in; None when it is just "fit on black"."""
    if it.get("kind") not in ("photo", "video"):
        return None
    month = tl.get("frame") or {}
    f = {k: it.get(k, v) for k, v in ITEM_DEFAULTS.items()}
    f["background"] = f["background"] or month.get("background") or "black"
    f["blur"] = month.get("blur", 1.0)
    plain = (not f["rotate"] and f["zoom"] == 1 and not f["pos_x"] and not f["pos_y"]
             and not f["flip"] and f["background"] == "black" and not f["crop"])  # fmt: skip
    return None if plain else f


def push_filter(it: dict, offset: float, fps: int) -> str:
    """The slow zoom towards the picture's centre, for a piece starting `offset` seconds into the item ('' = none).

    `perspective` samples between pixels, so a movement this slow stays smooth instead of ticking pixel by pixel.
    """
    push = it.get("push") or 0.0
    if not push or it.get("kind") not in ("photo", "video"):
        return ""
    z = f"(1+{push / 100:.4f}*min(max((on+{offset * fps:.2f})/{max(1.0, it['duration'] * fps):.2f},0),1))"
    cx, cy = 0.5 + it.get("pos_x", 0.0), 0.5 + it.get("pos_y", 0.0)
    x0, x1 = f"W*{cx:.4f}*(1-1/{z})", f"W*({cx:.4f}+{1 - cx:.4f}/{z})"
    y0, y1 = f"H*{cy:.4f}*(1-1/{z})", f"H*({cy:.4f}+{1 - cy:.4f}/{z})"
    corners = ":".join(f"{k}='{v}'" for k, v in zip(("x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"),
                                                     (x0, y0, x1, y0, x0, y1, x1, y1), strict=True))  # fmt: skip
    return f",perspective={corners}:interpolation=cubic:sense=source:eval=frame"


def place(sw: int, sh: int, w: int, h: int, f: dict) -> dict:
    """Where a sw x sh picture goes in a w x h frame.

    Returns the quarter turns, the left-over angle, and (unless the picture is entirely outside the
    frame) the `crop` of the turned picture that can be seen, the `size` it is scaled to and the
    frame position `at` of the top-left corner of the result after the left-over rotation.
    Only the visible part is scaled, so a deep zoom costs no more than no zoom.
    """
    angle = normal_angle(f["rotate"])
    nearest = round(angle / 90)
    quarter, fine = nearest % 4, round(angle - 90 * nearest, 2)
    qw, qh = (sh, sw) if quarter % 2 else (sw, sh)
    s = min(w / qw, h / qh) * f["zoom"]
    cx, cy = w * (0.5 + f["pos_x"]), h * (0.5 + f["pos_y"])
    cos, sin = math.cos(math.radians(fine)), math.sin(math.radians(fine))
    # the middle of the frame, seen from the middle of the picture, in picture pixels
    dx, dy = w / 2 - cx, h / 2 - cy
    ux, uy = (dx * cos + dy * sin) / s, (-dx * sin + dy * cos) / s
    hx, hy = (w / 2 / s, h / 2 / s) if not fine else (math.hypot(w, h) / 2 / s,) * 2
    x0, x1 = max(0, math.floor(qw / 2 + ux - hx)), min(qw, math.ceil(qw / 2 + ux + hx))
    y0, y1 = max(0, math.floor(qh / 2 + uy - hy)), min(qh, math.ceil(qh / 2 + uy + hy))
    out = {"quarter": quarter, "fine": fine, "crop": None}
    if x1 - x0 < 1 or y1 - y0 < 1:
        return out
    ox, oy = ((x0 + x1) / 2 - qw / 2) * s, ((y0 + y1) / 2 - qh / 2) * s  # centre of the crop, scaled
    px, py = cx + ox * cos - oy * sin, cy + ox * sin + oy * cos
    nw, nh = max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s))
    bw, bh = nw, nh
    if fine:
        bw, bh = math.ceil(nw * cos + nh * abs(sin)), math.ceil(nw * abs(sin) + nh * cos)
    out.update(crop=(x1 - x0, y1 - y0, x0, y0), size=(nw, nh), box=(bw, bh), at=(round(px - bw / 2), round(py - bh / 2)))
    return out


def framing_filter(f: dict, source: tuple[int, int], w: int, h: int, fps: int, tag: str = "") -> str:
    """ffmpeg filters (one video in, one w x h video out) that draw the picture as framed.

    `tag` keeps the internal link names unique when two of these share one filter graph.
    """
    cut = []
    if f.get("crop"):
        cw, ch, x, y = crop_box(f["crop"], *source)
        cut, source = [f"format=rgba,crop={cw}:{ch}:{x}:{y}:exact=1"], (cw, ch)  # rgba: odd positions stay exact
    p = place(*source, w, h, f)
    turn = cut + (["hflip"] if f["flip"] else []) + {0: [], 1: ["transpose=clock"], 2: ["hflip", "vflip"], 3: ["transpose=cclock"]}[p["quarter"]]
    head = "".join(f"{x}," for x in turn)
    if f["background"] == "blur":
        bw, bh = max(2, w // _SHRINK), max(2, h // _SHRINK)
        sigma = BLUR_SIGMA * h * f.get("blur", 1.0) / _SHRINK
        back = (f"scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},gblur=sigma={sigma:.2f}:steps=2,"
                f"scale={w}:{h},format=rgb24,colorchannelmixer=rr={BLUR_DIM}:gg={BLUR_DIM}:bb={BLUR_DIM}")  # fmt: skip
    else:
        back = f"scale={w}:{h}:flags=neighbor,format=rgb24,drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill"
    tail = f"setsar=1,fps={fps},format=yuv420p"
    if p["crop"] is None:  # moved completely out of sight: only the backdrop is left
        return f"{head}{back},{tail}"
    cw, ch, x, y = p["crop"]
    nw, nh = p["size"]
    front = f"format=rgba,crop={cw}:{ch}:{x}:{y}:exact=1,scale={nw}:{nh}"
    if p["fine"]:
        bw, bh = p["box"]
        front += f",rotate={math.radians(p['fine']):.6f}:ow={bw}:oh={bh}:c=black@0"
    ax, ay = p["at"]
    return (
        f"{head}split[bg{tag}][fg{tag}];[bg{tag}]{back}[back{tag}];[fg{tag}]{front}[front{tag}];"
        f"[back{tag}][front{tag}]overlay={ax}:{ay}:format=rgb,{tail}"
    )
