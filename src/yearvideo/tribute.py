"""A tribute section: an opening line on black, then one photo per name, each fading in from and out to black.

Any folder with "tribute" in its name gets this plan the first time it is opened (e.g. `00-Tribute`, which plays
before the first month). Names come from the photo file names: "1 Nana.jpg", "2 Vivi.jpg" ... It is an ordinary
timeline afterwards, so everything can be changed in the editor.
"""

from __future__ import annotations

import re
from pathlib import Path

from .fonts import resolve_font

OPENING, SECONDS, CLOSING = 7.8, 10.0, 3.0
FADE = 1.6  # each photo comes out of, and goes back into, black
LINES = ("In Loving Memory", "of the loved ones we lost this year")
FONTS = ("GARA.TTF", "georgia.ttf")


def is_tribute(folder: str) -> bool:
    return "tribute" in folder.lower()


def _order_and_name(file: str) -> tuple[int, str]:
    m = re.match(r"^\s*(\d{1,2})(?!\d)[\s_.)-]*(.*)$", Path(file).stem)
    number, rest = (int(m.group(1)), m.group(2)) if m and m.group(2) else (99, Path(file).stem)
    return number, rest.replace("_", " ").strip()


def arrange(tl: dict, make_caption, make_card) -> None:
    """Turn a freshly planned timeline into a tribute (call before its last replan)."""
    people = sorted((i for i in tl["items"] if i["kind"] != "card"), key=lambda i: _order_and_name(i["id"]))
    tl["transition"]["type"] = "cut"  # the fades below do the joining
    tl["fade"].update(video_in=0.0, video_out=0.0, color="black")
    tl["frame"]["background"] = "black"
    tl["beat_sync"] = "off"
    font = next((f for f in FONTS if resolve_font(f)), "")

    def words(text: str, start: float, end: float, size: float, y: float, fade: float) -> None:
        tl["captions"].append(make_caption(tl, text, start, end, font=font, size=size, y=y, fade=fade, color="#f2efe9"))

    words(LINES[0], 0.8, OPENING - 0.3, 11.0, 0.46, 1.5)
    words(LINES[1], 2.0, OPENING - 0.3, 5.0, 0.57, 1.5)
    for n, it in enumerate(people):
        it.update(keep=True, drop_reason=None, duration_override=SECONDS, fade_in=FADE, fade_out=FADE,
                  zoom=0.78, pos_y=-0.06, push=5.0)  # fmt: skip
        s = OPENING + n * SECONDS
        words(_order_and_name(it["id"])[1], s + 1.0, s + SECONDS - 0.2, 7.5, 0.915, 1.4)
    tl["items"] = [make_card(tl, color="#000000", seconds=OPENING), *people, make_card(tl, color="#000000", seconds=CLOSING)]
    if tl["tracks"] and people:
        t, total = tl["tracks"][0], OPENING + len(people) * SECONDS + CLOSING
        a = max(0.0, t["music_start"] - 0.1)
        tl["music"].update(mode="manual", clips=[{
            "id": "tribute", "file": t["file"], "lane": 0, "start": 0, "src_in": a, "src_out": min(a + total, t["music_end"]),
            "volume": 1.0, "fade_in": 0.0, "fade_out": 6.0}])  # fmt: skip
