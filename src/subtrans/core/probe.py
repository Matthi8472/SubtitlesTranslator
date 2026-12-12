"""ffprobe wrapper: list subtitle streams."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from subtrans.core.cancel import CancelToken
from subtrans.core.models import SubtitleTrack
from subtrans.core.paths import input_arg
from subtrans.core.tools import ToolError, Tools, run_process

TEXT_CODECS = frozenset({"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"})
_HI_RE = re.compile(r"(?<![a-z])(cc|sdh|hoh|hearing[ ._-]?impaired)(?![a-z])", re.IGNORECASE)
_FORCED_RE = re.compile(r"(?<![a-z])forced(?![a-z])", re.IGNORECASE)


def _frame_count(tags: dict[str, Any]) -> int | None:
    for key, value in tags.items():
        if key == "number_of_frames" or key.startswith("number_of_frames-"):
            try:
                return int(str(value).strip())
            except ValueError:
                continue
    return None


def parse_probe_json(data: dict[str, Any]) -> list[SubtitleTrack]:
    tracks: list[SubtitleTrack] = []
    streams = [s for s in data.get("streams", []) if s.get("codec_type", "subtitle") == "subtitle"]
    for sub_index, s in enumerate(streams):
        tags = {str(k).lower(): v for k, v in (s.get("tags") or {}).items()}
        disp = s.get("disposition") or {}
        codec = str(s.get("codec_name") or "").lower()
        title = tags.get("title") or None
        language = (tags.get("language") or "").strip() or None
        hi = bool(disp.get("hearing_impaired")) or bool(title and _HI_RE.search(title))
        forced = bool(disp.get("forced")) or bool(title and _FORCED_RE.search(title))
        tracks.append(
            SubtitleTrack(
                stream_index=int(s["index"]),
                sub_index=sub_index,
                codec=codec,
                language=language,
                title=title,
                forced=forced,
                default=bool(disp.get("default")),
                hearing_impaired=hi,
                is_text=codec in TEXT_CODECS,
                frame_count=_frame_count(tags),
            )
        )
    return tracks


def probe_tracks(tools: Tools, mkv: Path, cancel: CancelToken | None = None) -> list[SubtitleTrack]:
    args = [
        tools.ffprobe, "-v", "error", "-select_streams", "s",
        "-show_streams", "-of", "json", input_arg(mkv),
    ]  # fmt: skip
    rc, out, err = run_process(args, timeout=60, cancel=cancel)
    if rc != 0:
        raise ToolError(f"ffprobe failed: {err.strip() or rc}")
    try:
        data = json.loads(out or "{}")
    except json.JSONDecodeError as exc:
        raise ToolError(f"ffprobe returned invalid JSON: {exc}") from exc
    return parse_probe_json(data)
