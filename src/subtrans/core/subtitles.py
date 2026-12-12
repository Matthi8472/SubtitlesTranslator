"""Load/clean subtitles, wrap lines, serialize and write SRT."""

from __future__ import annotations

import html
import math
import os
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pysubs2

from subtrans.core.models import Cue

_DRAWING_RE = re.compile(r"\\p[1-9]")
_POS_RE = re.compile(r"\\(pos|move)\s*\(")
_SIGN_STYLE_RE = re.compile(r"sign|song|kara|title|(?<![a-z])(op|ed)(?![a-z])", re.IGNORECASE)
_DASH_RE = re.compile(r"^\s*[-\u2013]")
MAX_SUBTITLE_BYTES = 50 * 1024 * 1024
MAX_BALANCED_WORDS = 150
_FORMATS = {".srt": "srt", ".ass": "ass", ".ssa": "ssa", ".vtt": "vtt"}


def decode_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _clean_text(plain: str) -> str:
    text = html.unescape(plain).replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in text.replace("\r", "").split("\n")]
    return "\n".join(line for line in lines if line)


def parse_subtitles(text: str, fmt: str, skip_ass_signs: bool = True) -> list[Cue]:
    """Parse subtitle text (fmt: srt/ass/ssa/vtt) into cleaned, sorted, deduplicated cues."""
    subs = pysubs2.SSAFile.from_string(text, format_=fmt)
    raw: list[tuple[int, int, str]] = []
    for ev in subs:
        if ev.is_comment:
            continue
        if _DRAWING_RE.search(ev.text):
            continue
        if skip_ass_signs and fmt in ("ass", "ssa"):
            if _SIGN_STYLE_RE.search(ev.style or "") and _POS_RE.search(ev.text):
                continue
        start, end = max(0, int(ev.start)), int(ev.end)
        if end <= start:
            continue
        cleaned = _clean_text(ev.plaintext)
        if cleaned:
            raw.append((start, end, cleaned))
    raw.sort(key=lambda r: (r[0], r[1]))

    out: list[tuple[int, int, str]] = []
    last_end_for_text: dict[str, int] = {}
    seen: set[tuple[int, int, str]] = set()
    for start, end, txt in raw:
        if (start, end, txt) in seen:
            continue
        if txt in last_end_for_text and start < last_end_for_text[txt]:
            continue
        seen.add((start, end, txt))
        last_end_for_text[txt] = max(end, last_end_for_text.get(txt, 0))
        out.append((start, end, txt))
    return [Cue(i, s, e, t) for i, (s, e, t) in enumerate(out)]


def load_cues(path: Path, skip_ass_signs: bool = True) -> list[Cue]:
    size = path.stat().st_size
    if size > MAX_SUBTITLE_BYTES:
        raise ValueError(
            f"subtitle file too large ({size / 1e6:.0f} MB; limit {MAX_SUBTITLE_BYTES // 10**6} MB)"
        )
    fmt = _FORMATS.get(path.suffix.lower(), "srt")
    return parse_subtitles(decode_bytes(path.read_bytes()), fmt, skip_ass_signs)


def is_dash_dialogue(text: str) -> bool:
    """True if any line starts with a dialogue dash (A7)."""
    return any(_DASH_RE.match(line) for line in text.split("\n"))


def wrap_lines(text: str, width: int = 42, max_lines: int = 2) -> str:
    """Re-wrap text into balanced lines. Never drops words; may exceed max_lines if needed."""
    words = text.split()
    if not words:
        return ""
    joined = " ".join(words)
    if len(joined) <= width:
        return joined
    n = len(words)
    if n > MAX_BALANCED_WORDS:
        return "\n".join(_greedy(words, width))
    for k in range(2, max_lines + 1):
        if k > n:
            break
        split = _balanced_split(words, k)
        if max(len(line) for line in split) <= width:
            return "\n".join(split)
    return "\n".join(_greedy(words, width))


def _balanced_split(words: list[str], k: int) -> list[str]:
    """Partition words into k lines minimising (max length, sum of squares)."""
    n = len(words)
    prefix = [0]
    for w in words:
        prefix.append(prefix[-1] + len(w) + 1)

    def length(i: int, j: int) -> int:
        return prefix[j] - prefix[i] - 1

    inf = (math.inf, math.inf)
    best: list[list[tuple[float, float]]] = [[inf] * (n + 1) for _ in range(k + 1)]
    back = [[0] * (n + 1) for _ in range(k + 1)]
    best[0][0] = (0, 0)
    for r in range(1, k + 1):
        for j in range(r, n + 1):
            for i in range(r - 1, j):
                prev = best[r - 1][i]
                if prev == inf:
                    continue
                ln = length(i, j)
                cand = (max(prev[0], ln), prev[1] + ln * ln)
                if cand < best[r][j]:
                    best[r][j] = cand
                    back[r][j] = i
    lines: list[str] = []
    j = n
    for r in range(k, 0, -1):
        i = back[r][j]
        lines.append(" ".join(words[i:j]))
        j = i
    return lines[::-1]


def _greedy(words: list[str], width: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return lines


def _ts(ms: int) -> str:
    ms = max(0, ms)
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def serialize_srt(cues: Sequence[Cue]) -> bytes:
    """SRT as UTF-8 bytes (no BOM), CRLF line endings, numbered from 1."""
    blocks: list[str] = []
    for n, cue in enumerate(cues, start=1):
        lines = [ln.strip() for ln in cue.text.replace("\r", "").split("\n")]
        body = "\r\n".join(ln for ln in lines if ln)
        blocks.append(f"{n}\r\n{_ts(cue.start_ms)} --> {_ts(cue.end_ms)}\r\n{body}\r\n\r\n")
    return "".join(blocks).encode("utf-8")


def with_texts(cues: Sequence[Cue], texts: Sequence[str]) -> list[Cue]:
    return [replace(c, text=t) for c, t in zip(cues, texts, strict=True)]


def write_srt(path: Path, cues: Sequence[Cue], overwrite: bool) -> None:
    """Atomically write `cues` to `path`. Raises FileExistsError if exists and not overwrite."""
    data = serialize_srt(cues)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        if overwrite:
            os.replace(tmp, path)
        else:
            # os.rename refuses to replace an existing target on Windows (FileExistsError)
            # and is atomic. On POSIX it would silently replace, so guard explicitly.
            if os.name != "nt" and path.exists():
                raise FileExistsError(str(path))
            os.rename(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
