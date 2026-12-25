"""A message to camera, recorded in the editor's Record tab, that plays at the very end of the year video.

Takes and the scripts for the teleprompter live in `<year>/.takes` (hidden, so no month ever picks them up).
Choosing a take copies it into its own section, `13-Message`, which is then edited like any month.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from .framing import EVEN
from .ingest import _has_audio, _video_info, find_tool

STORE = ".takes"
TAKE = re.compile(r"take-\d{8}-\d{6}(-\d+)?")
FADE_IN, FADE_OUT = 1.0, 1.5
MUSIC = 0.15  # a song added to the section stays well under the voice
# an even, clear voice level that holds its own next to the music of the months, whatever the microphone
VOICE = "highpass=f=70,loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000"


def is_message(folder: str) -> bool:
    return re.fullmatch(r"(\d+[-_ ])?message", folder.lower()) is not None


def section_dir(year: Path) -> Path:
    """The message's folder: the existing one, or a new name that sorts after every numbered section."""
    dirs = [d.name for d in year.iterdir() if d.is_dir()]
    if found := next((n for n in sorted(dirs) if is_message(n)), None):
        return year / found
    last = max((int(m.group(1)) for n in dirs if (m := re.match(r"(\d{1,2})[-_ ]", n))), default=12)
    return year / f"{last + 1:02d}-Message"


def whole(it: dict) -> None:
    """Play all of a recorded clip, with its own sound."""
    it.update(keep=True, drop_reason=None, duration_override=it["source_duration"], src_in=0.0, src_in_auto=False,
              keep_audio=True, fade_in=FADE_IN, fade_out=FADE_OUT)  # fmt: skip


def arrange(tl: dict) -> None:
    """Turn a freshly planned timeline into the message section (call before its last replan)."""
    tl["sound"].update(video_volume=1.0, music_volume=MUSIC)
    for it in tl["items"]:
        if it["kind"] == "video":
            whole(it)


def take_path(year: Path, name: str) -> Path | None:
    p = year / STORE / f"{name}.mp4"
    return p if TAKE.fullmatch(name or "") and p.is_file() else None


def new_take(year: Path) -> Path:
    """Where the browser's recording is written first."""
    store = year / STORE
    store.mkdir(exist_ok=True)
    base = name = f"take-{datetime.now():%Y%m%d-%H%M%S}"
    n = 1
    while any(store.glob(f"{name}.*")):
        n += 1
        name = f"{base}-{n}"
    raw = store / f"{name}.raw"
    raw.touch()
    return raw


def finish_take(raw: Path) -> dict:
    """Make a steady, seekable mp4 of a browser recording (which has no length and an uneven frame rate)."""
    out, part = raw.with_suffix(".mp4"), raw.with_suffix(".part.mp4")
    try:
        sound = ["-af", f"aresample=async=1:first_pts=0,{VOICE}", "-c:a", "aac", "-b:a", "192k"] if _has_audio(raw) else ["-an"]
        subprocess.run(
            [find_tool("ffmpeg"), "-y", "-v", "error", "-i", str(raw), "-vf", f"fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,{EVEN}",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", "30", *sound, "-movflags", "+faststart", str(part)],
            check=True, capture_output=True,
        )  # fmt: skip
        info = {"duration": round(_video_info(part)[2], 2), "sound": _has_audio(part)}
    except (subprocess.CalledProcessError, KeyError, IndexError, ValueError) as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"the recording could not be converted; the original is kept as {raw}") from e
    raw.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
    part.replace(out)
    raw.unlink()
    return {"name": out.stem, **info}


def takes(year: Path) -> list[dict]:
    """Finished takes, newest first."""
    used = set()
    section = section_dir(year)
    if section.is_dir():
        used = {p.stem for p in (section / "videos").glob("take-*.mp4")}
    out = []
    for p in sorted((year / STORE).glob("take-*.mp4"), reverse=True):
        if not TAKE.fullmatch(p.stem):
            continue
        try:
            info = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {"duration": None, "sound": True}
        out.append({"name": p.stem, "used": p.stem in used, **info})
    return out


def delete_take(year: Path, name: str) -> None:
    p = take_path(year, name)
    if p is None:
        raise ValueError("that take does not exist any more")
    p.unlink()
    p.with_suffix(".json").unlink(missing_ok=True)


def place_file(year: Path, name: str) -> tuple[Path, list[str]]:
    """Copy a take into the section; returns the section and the earlier takes it replaces (as item paths)."""
    src = take_path(year, name)
    if src is None:
        raise ValueError("that take does not exist any more")
    videos = section_dir(year) / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    old = [p for p in sorted(videos.glob("take-*.mp4")) if TAKE.fullmatch(p.stem) and p.stem != name]
    part = videos / f".{name}.part"
    shutil.copyfile(src, part)
    part.replace(videos / src.name)
    for p in old:
        if take_path(year, p.stem):
            p.unlink()
        else:  # its take was deleted from the list: this is the only copy left, so keep it there
            shutil.move(str(p), str(year / STORE / p.name))
    return videos.parent, [f"videos/{p.name}" for p in old]


def scripts(year: Path) -> dict:
    try:
        d = json.loads((year / STORE / "scripts.json").read_text(encoding="utf-8"))
        texts = {str(k): str(v) for k, v in d["texts"].items()}
        return {"texts": texts, "current": d["current"] if d.get("current") in texts else next(iter(texts), "")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"texts": {}, "current": ""}


def save_scripts(year: Path, texts: dict, current: str) -> None:
    store = year / STORE
    store.mkdir(exist_ok=True)
    tmp = store / "scripts.tmp"
    data = {"current": str(current), "texts": {str(k)[:80]: str(v)[:20000] for k, v in texts.items()}}
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(store / "scripts.json")
