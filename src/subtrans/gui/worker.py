"""Background workers: batch translation and LLM model listing (signals only, PLAN A10)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from subtrans.core.cancel import CancelToken
from subtrans.core.models import FileResult, FileStatus
from subtrans.core.paths import discover_mkv
from subtrans.core.pipeline import BatchCallbacks, BatchRunner
from subtrans.core.settings import AppSettings
from subtrans.translate.base import TranslationProvider

PROGRESS_INTERVAL_S = 0.1

ProviderFactory = Callable[[AppSettings], TranslationProvider]


class BatchWorker(QObject):
    """Runs a BatchRunner; move to a QThread and call `run` (e.g. via thread.started)."""

    file_started = Signal(int, int, str)  # index, total, path
    file_progress = Signal(float, str)  # fraction 0..1, stage
    file_done = Signal(int, int, object)  # index, total, FileResult
    log = Signal(str)
    finished = Signal(object)  # list[FileResult]

    def __init__(
        self,
        files: Sequence[Path],
        settings: AppSettings,
        provider_factory: ProviderFactory | None = None,
        limit_cues: int | None = None,
    ) -> None:
        super().__init__()
        self._files = list(files)
        self._settings = settings
        self._factory = provider_factory
        self._limit = limit_cues
        self.cancel_token = CancelToken()
        self._last_emit = 0.0

    def cancel(self) -> None:
        """Thread-safe; callable from the GUI thread."""
        self.cancel_token.cancel()

    def _progress(self, fraction: float, stage: str) -> None:
        now = time.monotonic()
        if fraction < 1.0 and now - self._last_emit < PROGRESS_INTERVAL_S:
            return
        self._last_emit = now
        self.file_progress.emit(float(fraction), stage)

    @Slot()
    def run(self) -> None:
        results: list[FileResult] = []
        try:
            runner = BatchRunner(
                self._settings,
                self._factory,
                self.cancel_token,
                BatchCallbacks(
                    on_file_start=lambda i, n, p: self.file_started.emit(i, n, str(p)),
                    on_file_progress=self._progress,
                    on_file_done=lambda i, n, r: self.file_done.emit(i, n, r),
                    on_log=self.log.emit,
                ),
                limit_cues=self._limit,
            )
            results = runner.run(self._files)
        except Exception as exc:  # BatchRunner isolates per file; this is a last resort
            self.log.emit(f"Batch aborted: {exc}")
            results = [FileResult(p, FileStatus.FAILED, message=str(exc)) for p in self._files]
        finally:
            self.finished.emit(results)


class ModelListWorker(QObject):
    """Fetches LLM model ids on a plain thread; result delivered by signal."""

    models = Signal(list)

    def __init__(self, fetch: Callable[[str, str, float], list[str]]) -> None:
        super().__init__()
        self._fetch = fetch

    def start(self, base_url: str, api_key: str, timeout: float = 5.0) -> None:
        def job() -> None:
            try:
                result = list(self._fetch(base_url, api_key, timeout))
            except Exception:
                result = []
            self.models.emit(result)

        threading.Thread(target=job, daemon=True, name="llm-model-list").start()


class DiscoverWorker(QObject):
    """Scans paths for MKV files on a plain thread (huge folders must not freeze the UI)."""

    found = Signal(list)  # list[Path]

    def start(self, paths: Sequence[Path], recursive: bool) -> None:
        targets = [Path(p) for p in paths]

        def job() -> None:
            files: list[Path] = []
            for p in targets:
                try:
                    files.extend(discover_mkv(p, recursive))
                except OSError:
                    continue
            self.found.emit(files)

        threading.Thread(target=job, daemon=True, name="mkv-discover").start()
