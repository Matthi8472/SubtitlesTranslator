"""Input discovery and output naming."""

from __future__ import annotations

import re
from pathlib import Path


def _natural_key(p: Path) -> list[object]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def is_mkv(path: Path) -> bool:
    return path.suffix.lower() == ".mkv"


def discover_mkv(path: Path, recursive: bool = False) -> list[Path]:
    path = Path(path).resolve()
    if path.is_file():
        return [path] if is_mkv(path) else []
    if not path.is_dir():
        return []
    it = path.rglob("*") if recursive else path.iterdir()
    return sorted((p for p in it if p.is_file() and is_mkv(p)), key=_natural_key)


def input_arg(path: Path) -> str:
    """Absolute path string safe to pass to ffmpeg/ffprobe (never parsed as an option)."""
    resolved = Path(path).resolve()
    s = str(resolved)
    if not resolved.is_absolute() or s.startswith("-"):
        raise ValueError(f"unsafe input path: {path}")
    return s


def output_path_for(mkv: Path) -> Path:
    return mkv.with_suffix(".srt")


def debug_output_path_for(mkv: Path) -> Path:
    return mkv.with_suffix(".debug.srt")
