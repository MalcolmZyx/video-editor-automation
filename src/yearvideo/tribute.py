"""A tribute section: one photo per name, the name under it, soft blends and one quiet song.

Any folder with "tribute" in its name gets this plan the first time it is opened (e.g. `00-Tribute`, which plays
before the first month). Names come from the photo file names: "1 Nana.jpg", "2 Vivi.jpg" ... It is an ordinary
timeline afterwards, so everything can be changed in the editor.
"""

from __future__ import annotations

import re
from pathlib import Path

SECONDS = 5.0
BLEND = 1.0
FONT = "georgia.ttf"


def is_tribute(folder: str) -> bool:
    return "tribute" in folder.lower()


def _order_and_name(file: str) -> tuple[int, str]:
    m = re.match(r"^\s*(\d{1,2})(?!\d)[\s_.)-]*(.*)$", Path(file).stem)
    number, rest = (int(m.group(1)), m.group(2)) if m and m.group(2) else (99, Path(file).stem)
    return number, rest.replace("_", " ").strip()


def arrange(tl: dict, make_caption) -> None:
    """Turn a freshly planned timeline into a tribute (call before its last replan)."""
    tl["items"].sort(key=lambda i: _order_and_name(i["id"]))
    tl["transition"].update(type="dissolve", seconds=BLEND, align="center")
    tl["fade"].update(video_in=1.0, video_out=1.5)
    tl["frame"]["background"] = "blur"
    tl["beat_sync"] = "off"
    for n, it in enumerate(tl["items"]):
        it["keep"], it["drop_reason"], it["duration_override"] = True, None, SECONDS
        s = n * SECONDS
        tl["captions"].append(make_caption(
            tl, _order_and_name(it["id"])[1], s + (0.8 if n == 0 else BLEND / 2), s + SECONDS - (1.0 if it is tl["items"][-1] else BLEND / 2),
            font=FONT, size=9.0, y=0.84, shadow=True, fade=0.6))  # fmt: skip
    if tl["tracks"] and tl["items"]:
        t, total = tl["tracks"][0], len(tl["items"]) * SECONDS
        a = max(0.0, t["music_start"] - 0.1)
        tl["music"].update(mode="manual", clips=[{
            "id": "tribute", "file": t["file"], "lane": 0, "start": 0, "src_in": a, "src_out": min(a + total, t["music_end"]),
            "volume": 1.0, "fade_in": 0.5, "fade_out": 4.0}])  # fmt: skip
