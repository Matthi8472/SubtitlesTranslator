"""Per-file processing and batch orchestration."""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from subtrans.core.cancel import CancelledError, CancelToken
from subtrans.core.extract import extract_track
from subtrans.core.languages import is_unknown
from subtrans.core.models import FileResult, FileStatus
from subtrans.core.paths import debug_output_path_for, output_path_for
from subtrans.core.probe import probe_tracks
from subtrans.core.selection import SkipReason, choose_track_explained
from subtrans.core.settings import AppSettings
from subtrans.core.subtitles import (
    is_dash_dialogue,
    load_cues,
    with_texts,
    wrap_lines,
    write_srt,
)
from subtrans.core.tools import Tools, locate_tools
from subtrans.translate.base import TranslationError, TranslationProvider

ProgressCb = Callable[[str, float], None]
LogFn = Callable[[str], None]
ProviderGetter = Callable[[], TranslationProvider]


def _noop(*_a: object) -> None:
    return None


def process_file(
    mkv: Path,
    settings: AppSettings,
    get_provider: ProviderGetter,
    cancel: CancelToken,
    on_progress: ProgressCb = _noop,
    log: LogFn = _noop,
    *,
    tools: Tools | None = None,
    limit_cues: int | None = None,
) -> FileResult:
    """Process one MKV. Never raises; CancelledError becomes CANCELLED."""
    t0 = time.monotonic()
    result = FileResult(path=mkv, status=FileStatus.FAILED)
    try:
        result = _process(mkv, settings, get_provider, cancel, on_progress, log, tools, limit_cues)
    except CancelledError:
        result = FileResult(path=mkv, status=FileStatus.CANCELLED, message="cancelled")
    except TranslationError as exc:
        result = FileResult(path=mkv, status=FileStatus.FAILED, message=str(exc))
    except Exception as exc:  # per-file isolation
        log(f"{mkv.name}: unexpected {type(exc).__name__}: {exc}")
        result = FileResult(
            path=mkv, status=FileStatus.FAILED, message=f"{type(exc).__name__}: {exc}"
        )
    result.elapsed_s = time.monotonic() - t0
    return result


def _finalize_texts(cues: Sequence, translated: Sequence[str]) -> list[str]:
    out: list[str] = []
    for cue, text in zip(cues, translated, strict=True):
        text = text.strip() or cue.text
        out.append(text if is_dash_dialogue(cue.text) else wrap_lines(text))
    return out


def _process(
    mkv: Path,
    settings: AppSettings,
    get_provider: ProviderGetter,
    cancel: CancelToken,
    on_progress: ProgressCb,
    log: LogFn,
    tools: Tools | None,
    limit_cues: int | None,
) -> FileResult:
    out_path = debug_output_path_for(mkv) if limit_cues else output_path_for(mkv)
    overwrite = settings.overwrite or bool(limit_cues)

    cancel.raise_if_cancelled()
    on_progress("probe", 0.0)
    if out_path.exists() and not overwrite:
        return FileResult(mkv, FileStatus.SKIPPED_EXISTS, output=out_path, message="output exists")
    tools = tools or locate_tools(settings.ffmpeg_dir or None)
    tracks = probe_tracks(tools, mkv, cancel)
    on_progress("probe", 0.05)

    choice, note = choose_track_explained(
        tracks, settings.track_override, settings.source_lang_override
    )
    if isinstance(choice, SkipReason):
        return FileResult(mkv, choice.status, message=choice.message)
    track = choice
    if note:
        log(f"{mkv.name}: {note}")
    log(f"{mkv.name}: using track #{track.sub_index} ({track.codec}, {track.language or 'und'})")

    on_progress("extract", 0.05)
    tmpdir = tempfile.mkdtemp(prefix="subtrans_")
    try:
        sub_file = extract_track(tools, mkv, track, Path(tmpdir), cancel)
        cues = load_cues(sub_file, settings.skip_ass_signs)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    on_progress("extract", 0.15)
    if not cues:
        return FileResult(mkv, FileStatus.FAILED, track=track, message="no cues after cleaning")
    if limit_cues:
        cues = cues[:limit_cues]

    source = settings.source_lang_override or (
        None if is_unknown(track.language) else track.language
    )
    provider = get_provider()
    cancel.raise_if_cancelled()

    def progress(done: int, total: int) -> None:
        on_progress("translate", min(0.95, 0.15 + 0.8 * (done / total if total else 1.0)))

    on_progress("translate", 0.15)
    translated = provider.translate(cues, source, progress, cancel)
    cancel.raise_if_cancelled()
    if len(translated) != len(cues):
        return FileResult(
            mkv,
            FileStatus.FAILED,
            track=track,
            message=f"provider returned {len(translated)} translations for {len(cues)} cues",
        )

    on_progress("write", 0.95)
    final = with_texts(cues, _finalize_texts(cues, translated))
    try:
        write_srt(out_path, final, overwrite)
    except FileExistsError:
        return FileResult(mkv, FileStatus.SKIPPED_EXISTS, output=out_path, message="output exists")
    on_progress("write", 1.0)
    return FileResult(mkv, FileStatus.DONE, output=out_path, track=track, cue_count=len(final))


@dataclass
class BatchCallbacks:
    on_file_start: Callable[[int, int, Path], None] = _noop
    on_file_progress: Callable[[float, str], None] = _noop
    on_file_done: Callable[[int, int, FileResult], None] = _noop
    on_log: LogFn = _noop


class _LazyProvider:
    """Creates + prepares the provider once; caches a prepare failure (batch-level)."""

    def __init__(self, factory: Callable[[AppSettings], TranslationProvider],
                 settings: AppSettings, log: LogFn) -> None:  # fmt: skip
        self._factory = factory
        self._settings = settings
        self._log = log
        self.provider: TranslationProvider | None = None
        self._error: TranslationError | None = None

    def __call__(self) -> TranslationProvider:
        if self._error is not None:
            raise self._error
        if self.provider is None:
            provider: TranslationProvider | None = None
            try:
                provider = self._factory(self._settings)
                provider.prepare(self._log)
            except CancelledError:
                self._close_quietly(provider)
                raise
            except TranslationError as exc:
                self._close_quietly(provider)
                self._error = exc
                raise
            except Exception as exc:
                self._close_quietly(provider)
                msg = f"provider setup failed: {type(exc).__name__}: {exc}"
                self._error = TranslationError(msg)
                raise self._error from exc
            self.provider = provider
        return self.provider

    def _close_quietly(self, provider: TranslationProvider | None) -> None:
        if provider is None:
            return
        try:
            provider.close()
        except Exception as exc:
            self._log(f"provider close failed: {exc}")

    def close(self) -> None:
        self._close_quietly(self.provider)


class BatchRunner:
    def __init__(
        self,
        settings: AppSettings,
        provider_factory: Callable[[AppSettings], TranslationProvider] | None,
        cancel: CancelToken,
        callbacks: BatchCallbacks | None = None,
        *,
        limit_cues: int | None = None,
    ) -> None:
        if provider_factory is None:
            from subtrans.translate.registry import create_provider

            provider_factory = create_provider
        self.settings = settings
        self.cancel = cancel
        self.cb = callbacks or BatchCallbacks()
        self.limit_cues = limit_cues
        self._lazy = _LazyProvider(provider_factory, settings, self._safe_log)

    def _safe_log(self, msg: str) -> None:
        try:
            self.cb.on_log(msg)
        except Exception:  # noqa: S110 - a faulty log callback must not abort the batch
            pass

    def _emit(self, fn: Callable[..., None], *args: object) -> None:
        try:
            fn(*args)
        except Exception as exc:  # a faulty UI/CLI callback must not abort the batch
            self._safe_log(f"callback error: {type(exc).__name__}: {exc}")

    def run(self, files: Sequence[Path]) -> list[FileResult]:
        results: list[FileResult] = []
        total = len(files)
        tools: Tools | None = None
        try:
            for i, mkv in enumerate(files):
                if self.cancel.cancelled:
                    res = FileResult(mkv, FileStatus.CANCELLED, message="cancelled")
                    results.append(res)
                    self._emit(self.cb.on_file_done, i, total, res)
                    continue
                self._emit(self.cb.on_file_start, i, total, mkv)
                if tools is None:
                    try:
                        tools = locate_tools(self.settings.ffmpeg_dir or None)
                    except Exception as exc:
                        res = FileResult(mkv, FileStatus.FAILED, message=str(exc))
                        results.append(res)
                        self._emit(self.cb.on_file_done, i, total, res)
                        continue
                res = process_file(
                    mkv,
                    self.settings,
                    self._lazy,
                    self.cancel,
                    lambda stage, frac: self._emit(self.cb.on_file_progress, frac, stage),
                    self._safe_log,
                    tools=tools,
                    limit_cues=self.limit_cues,
                )
                results.append(res)
                self._emit(self.cb.on_file_done, i, total, res)
        finally:
            self._lazy.close()
        return results
