"""Extract one subtitle stream with ffmpeg."""

from __future__ import annotations

from pathlib import Path

from subtrans.core.cancel import CancelToken
from subtrans.core.models import SubtitleTrack
from subtrans.core.paths import input_arg
from subtrans.core.tools import ToolError, Tools, run_process


def target_format(codec: str) -> tuple[str, str]:
    """Return (ffmpeg codec name, file extension) for a source codec."""
    if codec in ("ass", "ssa"):
        return "ass", ".ass"
    if codec == "webvtt":
        return "webvtt", ".vtt"
    return "srt", ".srt"


def extract_timeout(mkv: Path) -> float:
    try:
        size_gb = mkv.stat().st_size / 1e9
    except OSError:
        size_gb = 0.0
    return 120 + 60 * size_gb


def extract_track(
    tools: Tools, mkv: Path, track: SubtitleTrack, out_dir: Path, cancel: CancelToken | None = None
) -> Path:
    codec, ext = target_format(track.codec)
    out = out_dir / f"track{track.stream_index}{ext}"
    args = [
        tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-i", input_arg(mkv), "-map", f"0:{track.stream_index}", "-c:s", codec, str(out),
    ]  # fmt: skip
    rc, _, err = run_process(args, timeout=extract_timeout(mkv), cancel=cancel)
    if rc != 0 or not out.is_file():
        raise ToolError(f"ffmpeg extraction failed: {err.strip() or rc}")
    return out
