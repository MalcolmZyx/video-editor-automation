"""Whole-year build: plan + render every month folder, then join the months into one video."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from .combine import combined_sources, has_media_or_combined, resolve_src
from .ingest import find_tool
from .pipeline import build_timeline, item_src, load_config, load_timeline, save_timeline, song_path
from .render import render_month


def month_folders(year_dir: Path) -> list[Path]:
    """Subfolders containing media, in name order (01-January, 02-February, ...)."""
    out = []
    for d in sorted(p for p in year_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if has_media_or_combined(d):
            out.append(d)
    return out


def join_months(parts: list[Path], out: Path) -> Path:
    """Concatenate month renders without re-encoding (they share codec, size and fps)."""
    part = out.with_name(out.stem + ".part" + out.suffix)
    with tempfile.TemporaryDirectory() as td:
        listing = Path(td) / "list.txt"
        listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
        subprocess.run(
            [find_tool("ffmpeg"), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-c", "copy", str(part)],
            check=True, capture_output=True,
        )  # fmt: skip
        part.replace(out)
    return out


def needs_render(d: Path, tl: dict, mp4: Path) -> bool:
    """True when month.mp4 is missing or older than anything it was made from: the plan, a photo/clip, or a song.

    Checking the files matters for combined months, whose pictures live in other month folders.
    """
    if not mp4.exists():
        return True
    built = mp4.stat().st_mtime
    mine = [d / "timeline.json"]
    for it in tl.get("items", []):
        if it.get("keep") and it.get("kind") != "card":
            mine.append(resolve_src(d, item_src(it)))
    for c in tl.get("audio_clips", []):  # only songs that actually play (an unused song may come and go)
        mine.append(song_path(d, c["file"]))
    for f in mine:
        try:
            if f.stat().st_mtime > built:
                return True
        except OSError:
            return True  # a file went missing: render again so the problem shows up as an error, not a stale video
    return False


def build_year(year_dir: Path, out: Path | None = None, config: Path | None = None, progress=None) -> Path:
    """Reviewed months (timeline.json present) are never re-planned, so your edits are safe.

    A month is re-rendered only when its plan, one of its files or one of its songs is newer than its month.mp4.
    """
    cfg = load_config(config)
    parts = []
    replaced = combined_sources(year_dir)  # months that were combined play inside their combined month
    todo = [d for d in month_folders(year_dir) if d.name not in replaced]
    for i, d in enumerate(todo):
        if progress:
            progress(i, len(todo), d.name, "working")
        tl_path, mp4 = d / "timeline.json", d / "month.mp4"
        if not tl_path.exists():
            save_timeline(build_timeline(d, cfg), tl_path)
        tl = load_timeline(tl_path)
        if needs_render(d, tl, mp4):
            try:
                render_month(tl, d, mp4)
            except Exception as e:  # name the month that failed; the other months' videos are kept for next time
                raise RuntimeError(f"{d.name}: {e}") from e
        parts.append(mp4)
    if progress:
        progress(len(todo), len(todo), "", "joining")
    if not parts:
        raise ValueError(f"no month folders with media in {year_dir}")
    return join_months(parts, out or year_dir / "year.mp4")
