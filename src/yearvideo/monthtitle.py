"""Animated month names for the year video.

Each month becomes one uniform piece: a short lead-in (its opening picture, blurred and dimmed) on which the
month's name animates in, then the month itself, with the name still on screen for its first moments.
month.mp4 files are only read, never changed.
"""

from __future__ import annotations

import calendar
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from .fonts import load_font, resolve_font
from .ingest import find_tool
from .titlecard import month_title

LEAD = 1.6  # seconds of title before the month's own first frame
HOLD = 1.7  # the title stays this long into the month ...
LEAVE = 0.6  # ... and then takes this long to go
STILL_AT = 0.6  # the backdrop is the month's picture at this time (after its fade from black)
STYLE = 1  # raise when the look changes, so finished pieces are made again
NAME_FONTS = ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
SUB_FONTS = ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")

# Months mix full-range photos with limited-range video. One range and colour matrix for the whole file keeps
# brightness steady in every player. `scale` holds no history, so a mid-file change of format can't upset it.
EVEN = "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"
COLOR_TAGS = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


def title_for(folder: str, tl: dict) -> tuple[str, str] | None:
    """('October', '2025') for a calendar month's folder; None for any other section (a tribute, an intro ...)."""
    name = month_title(folder)
    names = [calendar.month_name[i].lower() for i in range(1, 13)]
    first = re.split(r"[^A-Za-z]+", name)[0].lower()
    if first not in names:
        return None
    month = f"-{names.index(first) + 1:02d}"
    years = Counter(t[:4] for i in tl.get("items", []) if i.get("keep") and (t := i.get("taken") or "")[4:7] == month)
    return name, years.most_common(1)[0][0] if years else ""


def _pick(names: tuple[str, ...]) -> str | None:
    return next((n for n in names if resolve_font(n)), None)


def _ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def _letters(text: str, font, gap: float) -> tuple[list[tuple[str, float]], float]:
    out, x = [], 0.0
    for ch in text:
        out.append((ch, x))
        x += font.getlength(ch) + gap
    return out, x - gap


def title_frames(name: str, sub: str, size: tuple[int, int], fps: int, folder: Path) -> int:
    """Write the title as transparent PNGs t_0000.png ...; returns how many."""
    w, h = size
    name = name.upper()
    px = round(h * 0.15)
    while True:  # long names (combined months) shrink to fit
        font = load_font(_pick(NAME_FONTS), px)
        big, big_w = _letters(name, font, px * 0.14)
        if big_w <= w * 0.86 or px < 12:
            break
        px = round(px * 0.9)
    spx = max(9, round(px * 0.27))
    sfont = load_font(_pick(SUB_FONTS), spx)
    small, small_w = _letters(sub, sfont, spx * 0.55)
    base, rule_y = h * 0.53, h * 0.53 + px * 0.24
    dark = Image.new("L", (w // 8, h // 8), 0)  # a soft shade behind the words keeps them readable on bright pictures
    ImageDraw.Draw(dark).ellipse((w * 0.012, h * 0.03, w * 0.113, h * 0.095), fill=105)
    dark = dark.filter(ImageFilter.GaussianBlur(h / 8 * 0.11)).resize(size, Image.Resampling.BICUBIC)

    def words(t: float) -> Image.Image:
        """White-on-clear mask of the words, t seconds into the animation."""
        m = Image.new("L", size, 0)
        d = ImageDraw.Draw(m)
        for k, (ch, x) in enumerate(big):  # letters rise into place one after another
            p = _ease((t - 0.25 - 0.045 * k) / 0.55)
            if p > 0:
                d.text(((w - big_w) / 2 + x, base + (1 - p) * px * 0.35), ch, font=font, fill=round(255 * p), anchor="ls")
        p = _ease((t - 0.55) / 0.7)
        if p > 0 and sub:  # a thin line opens from the middle, then the year appears under it
            half = big_w * 0.5 * p
            d.rectangle((w / 2 - half, rule_y, w / 2 + half, rule_y + max(1, h // 400)), fill=220)
            p = _ease((t - 0.85) / 0.6)
            for ch, x in small:
                d.text(((w - small_w) / 2 + x, rule_y + spx * 1.75), ch, font=sfont, fill=round(235 * p), anchor="ls")
        return m

    count = round((LEAD + HOLD + LEAVE) * fps)
    settled = None
    for n in range(count):
        t = n / fps
        done = t > 0.25 + 0.045 * len(big) + 0.6 and t > 1.5
        if settled is None or not done:
            settled = words(t)
        z = 1 + 0.035 * t / (LEAD + HOLD + LEAVE)  # a slow push-in
        m = settled.transform(size, Image.Transform.AFFINE,
                              (1 / z, 0, w / 2 * (1 - 1 / z), 0, 1 / z, h / 2 * (1 - 1 / z)), Image.Resampling.BICUBIC)  # fmt: skip
        half = m.resize((w // 4, h // 4)).filter(ImageFilter.GaussianBlur(h / 4 * 0.008)).resize(size, Image.Resampling.BILINEAR)
        img = Image.new("RGBA", size, (0, 0, 0, 0))
        shade = _ease((t - 0.1) / 0.8)
        black = Image.new("RGBA", size, (0, 0, 0, 255))
        black.putalpha(dark.point(lambda v, s=shade: round(v * s)))
        img.alpha_composite(black)
        black.putalpha(half.point(lambda v: min(255, round(v * 0.75))))
        img.alpha_composite(black)
        white = Image.new("RGBA", size, (255, 255, 255, 255))
        white.putalpha(m)
        img.alpha_composite(white)
        gone = _ease((t - LEAD - HOLD) / LEAVE)
        if gone:
            img.putalpha(img.getchannel("A").point(lambda v, g=gone: round(v * (1 - g))))
        img.save(folder / f"t_{n:04d}.png", compress_level=1)
    return count


def video_facts(p: Path) -> tuple[int, int, int, int]:
    """(width, height, fps, number of frames) of a rendered month."""
    r = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames", "-of", "json", str(p)],
                       check=True, capture_output=True, text=True)  # fmt: skip
    s = json.loads(r.stdout)["streams"][0]
    a, b = s["r_frame_rate"].split("/")
    return s["width"], s["height"], round(int(a) / int(b)), int(s["nb_frames"])


def titled_pieces(mp4: Path, title: tuple[str, str] | None, enc: list[str], work: Path, run) -> tuple[list[Path], float]:
    """Video-only pieces that play the month (after its title, if it has one), and the lead-in's length."""
    ff = [find_tool("ffmpeg"), "-y", "-v", "error"]
    w, h, fps, total = video_facts(mp4)
    out = [*enc, *COLOR_TAGS, "-an"]
    if not title:
        body = work / "body.mp4"
        run([*ff, "-i", str(mp4), "-vf", EVEN, "-frames:v", str(total), *out, str(body)])
        return [body], 0.0
    lead_n = round(LEAD * fps)
    head_n = min(total, round((HOLD + LEAVE) * fps))
    head, still, back, intro = work / "head.mp4", work / "still.png", work / "back.png", work / "intro.mp4"
    # Even out the opening first: the overlay below needs frames that all share one format.
    run([*ff, "-i", str(mp4), "-vf", EVEN, "-frames:v", str(head_n), "-c:v", "libx264", "-preset", "ultrafast",
         "-crf", "8", *COLOR_TAGS, "-an", str(head)])  # fmt: skip
    at = min(STILL_AT, max(0, head_n - 2) / fps)
    run([*ff, "-ss", f"{at:.3f}", "-i", str(head), "-frames:v", "1", str(still)])
    with Image.open(still) as im:
        rgb = im.convert("RGB")
        lit = rgb.convert("L").point(lambda v: 255 if v > 24 else 0).getbbox() or (0, 0, w, h)
        if (lit[2] - lit[0]) * (lit[3] - lit[1]) > w * h * 0.05:  # leave out black bars, so the backdrop fills the frame
            rgb = rgb.crop(lit)
        soft = ImageOps.fit(rgb, (w // 4, h // 4)).filter(ImageFilter.GaussianBlur(h / 4 * 0.035))
        ImageEnhance.Brightness(soft).enhance(0.45).resize((w, h), Image.Resampling.BICUBIC).save(back)
    title_frames(*title, (w, h), fps, work)
    full = (lead_n + head_n) / fps
    to_yuva = "scale=out_range=tv:out_color_matrix=bt709,format=yuva420p"
    graph = (
        f"[0:v]tpad=start={lead_n}:color=black[m];"
        f"[1:v]format=rgba,fade=t=in:st=0:d=0.45:alpha=1,fade=t=out:st={LEAD + 0.1:.3f}:d=0.5:alpha=1,{to_yuva}[b];"
        f"[2:v]format=rgba,{to_yuva}[t];"
        f"[m][b]overlay=eof_action=pass[mb];[mb][t]overlay=eof_action=pass,{EVEN}[v]"
    )
    run([*ff, "-i", str(head), "-loop", "1", "-framerate", str(fps), "-t", f"{full:.3f}", "-i", str(back),
         "-framerate", str(fps), "-i", str(work / "t_%04d.png"), "-filter_complex", graph, "-map", "[v]",
         "-frames:v", str(lead_n + head_n), *out, str(intro)])  # fmt: skip
    pieces = [intro]
    if total > head_n:
        body = work / "body.mp4"
        run([*ff, "-ss", f"{head_n / fps:.4f}", "-i", str(mp4), "-vf", EVEN, "-frames:v", str(total - head_n), *out, str(body)])
        pieces.append(body)
    return pieces, lead_n / fps
