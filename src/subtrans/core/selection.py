"""Subtitle track selection rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from subtrans.core.languages import is_english, is_unknown, nllb_code, normalize
from subtrans.core.models import FileStatus, SubtitleTrack


@dataclass(frozen=True)
class SkipReason:
    status: FileStatus
    message: str


def _skip(status: FileStatus, message: str) -> tuple[SkipReason, None]:
    return SkipReason(status, message), None


def _label(t: SubtitleTrack) -> str:
    return f"#{t.sub_index} ({t.codec}, {t.language or 'und'})"


def _same_language(track_lang: str | None, wanted: str) -> bool:
    if is_unknown(track_lang) or normalize(track_lang) == normalize(wanted):
        return True
    code = nllb_code(track_lang)
    return code is not None and code == nllb_code(wanted)


PARTIAL_RATIO = 0.3
PARTIAL_MIN_MAX = 40


def _partial_ids(cands: Sequence[SubtitleTrack]) -> set[int]:
    known = [t.frame_count for t in cands if t.frame_count is not None]
    if not known or max(known) < PARTIAL_MIN_MAX:
        return set()
    limit = PARTIAL_RATIO * max(known)
    return {t.sub_index for t in cands if t.frame_count is not None and t.frame_count < limit}


def choose_track(
    tracks: Sequence[SubtitleTrack],
    track_override: int | None = None,
    source_lang_override: str | None = None,
) -> SubtitleTrack | SkipReason:
    return choose_track_explained(tracks, track_override, source_lang_override)[0]


def choose_track_explained(
    tracks: Sequence[SubtitleTrack],
    track_override: int | None = None,
    source_lang_override: str | None = None,
) -> tuple[SubtitleTrack | SkipReason, str | None]:
    """Like choose_track, plus an optional note explaining a non-obvious pick."""
    if not tracks:
        return _skip(FileStatus.SKIPPED_NO_SUBS, "no subtitle streams")

    if track_override is not None:
        match = next((t for t in tracks if t.sub_index == track_override), None)
        if match is None:
            return _skip(
                FileStatus.FAILED,
                f"subtitle track #{track_override} does not exist (file has {len(tracks)})",
            )
        if not match.is_text:
            return _skip(
                FileStatus.FAILED,
                f"subtitle track #{track_override} is an image format ({match.codec})",
            )
        return match, None

    text = [t for t in tracks if t.is_text]
    if not text:
        codecs = ", ".join(sorted({t.codec for t in tracks}))
        return _skip(FileStatus.SKIPPED_IMAGE_ONLY, f"only image subtitles ({codecs})")

    cands = [t for t in text if not t.forced]
    if not cands:
        return _skip(FileStatus.SKIPPED_NO_SUBS, "only forced subtitle tracks")

    if source_lang_override:
        cands = [t for t in cands if _same_language(t.language, source_lang_override)]
        if not cands:
            have = ", ".join(_label(t) for t in text)
            return _skip(
                FileStatus.SKIPPED_NO_SUBS,
                f"no text track matches source language '{source_lang_override}' (have {have})",
            )

    foreign = [t for t in cands if not is_english(t.language)]
    if not foreign:
        return _skip(FileStatus.SKIPPED_ENGLISH_ONLY, "only English subtitle tracks")

    partial = _partial_ids(foreign)
    best = min(
        foreign,
        key=lambda t: (t.sub_index in partial, t.hearing_impaired, not t.default, t.sub_index),
    )
    note = None
    if best.hearing_impaired and partial:
        plain = min(
            (t for t in foreign if not t.hearing_impaired and t.sub_index in partial),
            key=lambda t: t.sub_index,
            default=None,
        )
        if plain is not None:
            note = (
                f"track #{best.sub_index} (SDH) preferred over #{plain.sub_index}: "
                f"#{plain.sub_index} looks partial ({plain.frame_count} cues vs {best.frame_count})"
            )
    return best, note
