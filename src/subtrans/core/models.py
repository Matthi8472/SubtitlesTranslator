"""Shared data contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


@dataclass(frozen=True)
class Cue:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class SubtitleTrack:
    stream_index: int
    sub_index: int
    codec: str
    language: str | None
    title: str | None
    forced: bool
    default: bool
    hearing_impaired: bool
    is_text: bool
    frame_count: int | None = None


class FileStatus(str, Enum):
    DONE = "done"
    SKIPPED_EXISTS = "skipped_exists"
    SKIPPED_NO_SUBS = "skipped_no_subs"
    SKIPPED_IMAGE_ONLY = "skipped_image_only"
    SKIPPED_ENGLISH_ONLY = "skipped_english_only"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class FileResult:
    path: Path
    status: FileStatus
    output: Path | None = None
    track: SubtitleTrack | None = None
    cue_count: int = 0
    message: str = ""
    elapsed_s: float = 0.0
