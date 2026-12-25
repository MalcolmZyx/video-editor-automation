"""Whole-year build: plan + render every month folder, then join the months into one video."""

from __future__ import annotations

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .combine import combined_sources, has_media_or_combined, resolve_src
from .ingest import find_tool
from .monthtitle import STYLE, title_for, titled_pieces, video_facts
from .pipeline import build_timeline, item_src, load_config, load_timeline, save_timeline, song_path
from .render import ENCODERS, _run, pick_encoder, render_month


def month_folders(year_dir: Path) -> list[Path]:
    """Subfolders containing media, in name order (01-January, 02-February, ...)."""
    out = []
    for d in sorted(p for p in year_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if has_media_or_combined(d):
            out.append(d)
    return out


PARTS = ".year_parts"  # finished pieces of the year video, kept so only changed months are made again


def year_part(mp4: Path, title: tuple[str, str] | None, store: Path) -> tuple[Path, float]:
    """The month as a piece of the year video (its title added, one uniform format, no sound) and its lead-in length."""
    st = mp4.stat()
    name = pick_encoder()
    key = [STYLE, name, title, st.st_mtime_ns, st.st_size]
    piece, note = store / f"{mp4.parent.name}.mp4", store / f"{mp4.parent.name}.json"
    try:
        saved = json.loads(note.read_text(encoding="utf-8"))
        if piece.exists() and saved["key"] == json.loads(json.dumps(key)):
            return piece, saved["lead"]
    except (OSError, ValueError, KeyError):
        pass
    fps = video_facts(mp4)[2]
    enc = [*ENCODERS[name], "-pix_fmt", "yuv420p", "-r", str(fps), "-g", str(fps * 2)]
    with tempfile.TemporaryDirectory() as td:
        pieces, lead = titled_pieces(mp4, title, enc, Path(td), _run)
        _concat(pieces, piece, Path(td))
    note.write_text(json.dumps({"key": key, "lead": lead}), encoding="utf-8")
    return piece, lead


def _concat(parts: list[Path], out: Path, work: Path) -> None:
    listing = work / "list.txt"
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    _run([find_tool("ffmpeg"), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out)])


def join_months(months: list[tuple[Path, tuple[str, str] | None]], out: Path, store: Path) -> Path:
    """Join month renders, each with its animated title, into one video.

    Every piece is made with the same settings, so the pictures join without another re-encode. The sound is put
    together in one go against the exact length of each piece, so it can't drift over a long year.
    """
    if len({video_facts(m)[:3] for m, _ in months}) > 1:
        raise ValueError("the months have different sizes or frame rates; give them the same output settings first")
    store.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pieces = list(pool.map(lambda m: year_part(*m, store), months))
    part = out.with_name(out.stem + ".part" + out.suffix)
    with tempfile.TemporaryDirectory() as td:
        video = Path(td) / "video.mp4"
        _concat([p for p, _ in pieces], video, Path(td))
        inputs, chains = ["-i", str(video)], []
        for k, ((mp4, _), (piece, lead)) in enumerate(zip(months, pieces, strict=True)):
            _, _, fps, n = video_facts(piece)
            inputs += ["-i", str(mp4)]
            chains.append(
                f"[{k + 1}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"adelay={round(lead * 1000)}:all=1,apad=whole_dur={n / fps:.6f},atrim=end={n / fps:.6f}[a{k}]"
            )
        labels = "".join(f"[a{k}]" for k in range(len(months)))
        graph = ";".join([*chains, f"{labels}concat=n={len(months)}:v=0:a=1[a]"])
        _run([find_tool("ffmpeg"), "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
              "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(part)])  # fmt: skip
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
        parts.append((mp4, title_for(d.name, tl) if cfg.get("year", {}).get("month_titles", True) else None))
    if progress:
        progress(len(todo), len(todo), "", "joining")
    if not parts:
        raise ValueError(f"no month folders with media in {year_dir}")
    return join_months(parts, out or year_dir / "year.mp4", year_dir / PARTS)
