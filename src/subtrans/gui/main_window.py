"""Main window: queue, settings, progress, log."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from subtrans import __version__
from subtrans.core.models import FileResult, FileStatus
from subtrans.core.paths import discover_mkv
from subtrans.core.settings import (
    DEFAULT_NLLB_MODEL,
    AppSettings,
    LlmSettings,
    NllbSettings,
    load_settings,
    save_settings,
)
from subtrans.core.tools import ToolsMissingError, locate_tools
from subtrans.gui.worker import BatchWorker, DiscoverWorker, ModelListWorker, ProviderFactory
from subtrans.translate.registry import ENGINES, list_llm_models

NLLB_MODELS = [DEFAULT_NLLB_MODEL, "JustFrederik/nllb-200-distilled-1.3B-ct2-int8"]
COMPUTE_TYPES = ["auto", "int8", "int8_float16", "float16", "float32"]
DEVICES = ["auto", "cuda", "cpu"]
COL_FILE, COL_STATUS, COL_TRACK, COL_CUES, COL_MSG = range(5)
STATUS_LABELS = {
    None: "Queued",
    FileStatus.DONE: "Done",
    FileStatus.SKIPPED_EXISTS: "Skipped (exists)",
    FileStatus.SKIPPED_NO_SUBS: "Skipped (no subtitles)",
    FileStatus.SKIPPED_IMAGE_ONLY: "Skipped (image only)",
    FileStatus.SKIPPED_ENGLISH_ONLY: "Skipped (English only)",
    FileStatus.FAILED: "Failed",
    FileStatus.CANCELLED: "Cancelled",
}
SCALE = 1000


def _describe_track(result: FileResult) -> str:
    t = result.track
    if t is None:
        return ""
    parts = [f"#{t.sub_index}", t.language or "und", t.codec]
    if t.title:
        parts.append(f'"{t.title}"')
    return " ".join(parts)


class MainWindow(QMainWindow):
    def __init__(
        self,
        settings: AppSettings | None = None,
        provider_factory: ProviderFactory | None = None,
        persist: bool = True,
    ) -> None:
        super().__init__()
        self._provider_factory = provider_factory
        self._persist = persist
        self._settings = settings if settings is not None else load_settings()
        self._rows: dict[str, int] = {}
        self._thread: QThread | None = None
        self._worker: BatchWorker | None = None
        self._close_pending = False
        self._models_worker = ModelListWorker(list_llm_models)
        self._models_worker.models.connect(self._on_models)
        self._discover = DiscoverWorker()
        self._discover.found.connect(self._on_discovered)
        self._total_files = 0

        self.setWindowTitle(f"Subtitles Translator {__version__}")
        self.setAcceptDrops(True)
        self.setMinimumSize(760, 560)
        self.resize(980, 760)
        self._build_ui()
        self._load_into_widgets(self._settings)
        self._update_engine_groups()
        self._set_running(False)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)

        # queue buttons
        bar = QHBoxLayout()
        self.add_file_btn = QPushButton("Add file…")
        self.add_folder_btn = QPushButton("Add folder…")
        self.recursive_cb = QCheckBox("Include subfolders")
        self.remove_btn = QPushButton("Remove selected")
        self.clear_btn = QPushButton("Clear")
        for w in (self.add_file_btn, self.add_folder_btn, self.recursive_cb):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.remove_btn)
        bar.addWidget(self.clear_btn)
        outer.addLayout(bar)
        self.add_file_btn.clicked.connect(self._add_files_dialog)
        self.add_folder_btn.clicked.connect(self._add_folder_dialog)
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn.clicked.connect(self._clear)
        self.recursive_cb.setToolTip("When adding a folder, also scan all of its subfolders.")

        # queue table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["File", "Status", "Track", "Cues", "Message"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(120)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(COL_FILE, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(COL_STATUS, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(COL_TRACK, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(COL_CUES, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(COL_MSG, QHeaderView.ResizeMode.Stretch)

        # settings
        self.settings_box = QGroupBox("Settings")
        sv = QVBoxLayout(self.settings_box)
        common = QFormLayout()
        self.engine_combo = QComboBox()
        for key, label in ENGINES.items():
            self.engine_combo.addItem(label, key)
        self.engine_combo.currentIndexChanged.connect(self._update_engine_groups)
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("blank = from track (e.g. dan, Danish, da)")
        self.source_edit.setToolTip("Override the source language instead of using the track tag.")
        self.track_spin = QSpinBox()
        self.track_spin.setRange(-1, 99)
        self.track_spin.setSpecialValueText("Auto")
        self.track_spin.setToolTip("Force a subtitle track number (shown as #N); Auto picks one.")
        self.overwrite_cb = QCheckBox("Overwrite existing .srt files")
        self.ffmpeg_edit = QLineEdit()
        self.ffmpeg_edit.setPlaceholderText("blank = PATH / next to the application")
        self.ffmpeg_edit.setToolTip("Folder containing ffmpeg and ffprobe.")
        ff_browse = QPushButton("Browse…")
        ff_browse.clicked.connect(self._browse_ffmpeg)
        ff_row = QHBoxLayout()
        ff_row.addWidget(self.ffmpeg_edit, 1)
        ff_row.addWidget(ff_browse)
        common.addRow("Engine:", self.engine_combo)
        common.addRow("Source language:", self.source_edit)
        common.addRow("Track override:", self.track_spin)
        common.addRow("FFmpeg folder:", ff_row)
        common.addRow("", self.overwrite_cb)
        sv.addLayout(common)

        self.nllb_group = QGroupBox("NLLB-200 (offline)")
        nf = QFormLayout(self.nllb_group)
        self.nllb_model = QComboBox()
        self.nllb_model.setEditable(True)
        self.nllb_model.addItems(NLLB_MODELS)
        self.nllb_model.setToolTip(
            "Hugging Face id of a CTranslate2 NLLB model. Downloaded once on first use.\n"
            "600M is fast; 1.3B is more accurate but slower and larger."
        )
        self.nllb_device = QComboBox()
        self.nllb_device.addItems(DEVICES)
        self.nllb_device.setToolTip("auto uses an NVIDIA GPU when available, else the CPU.")
        self.nllb_compute = QComboBox()
        self.nllb_compute.addItems(COMPUTE_TYPES)
        self.nllb_compute.setToolTip("auto: int8_float16 on GPU, int8 on CPU.")
        self.nllb_beam = QSpinBox()
        self.nllb_beam.setRange(1, 16)
        self.nllb_beam.setToolTip("Beam search width: higher is slower, slightly better.")
        nf.addRow("Model:", self.nllb_model)
        nf.addRow("Device:", self.nllb_device)
        nf.addRow("Compute type:", self.nllb_compute)
        nf.addRow("Beam size:", self.nllb_beam)
        sv.addWidget(self.nllb_group)

        self.llm_group = QGroupBox("Local LLM (OpenAI-compatible)")
        lf = QFormLayout(self.llm_group)
        self.llm_url = QLineEdit()
        self.llm_url.setToolTip("Ollama: http://127.0.0.1:11434/v1")
        self.llm_model = QComboBox()
        self.llm_model.setEditable(True)
        self.llm_model.setToolTip("Model name served by the endpoint (Refresh lists them).")
        self.llm_refresh = QPushButton("Refresh")
        self.llm_refresh.clicked.connect(self._refresh_models)
        mrow = QHBoxLayout()
        mrow.addWidget(self.llm_model, 1)
        mrow.addWidget(self.llm_refresh)
        self.llm_batch = QSpinBox()
        self.llm_batch.setRange(1, 200)
        self.llm_batch.setToolTip("Cues translated per request.")
        self.llm_context = QSpinBox()
        self.llm_context.setRange(0, 20)
        self.llm_context.setToolTip("Neighbouring cues sent on each side as read-only context.")
        lf.addRow("Base URL:", self.llm_url)
        lf.addRow("Model:", mrow)
        lf.addRow("Batch size:", self.llm_batch)
        lf.addRow("Context cues:", self.llm_context)
        sv.addWidget(self.llm_group)

        # run controls
        run_row = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setDefault(True)
        self.cancel_btn = QPushButton("Cancel")
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn.clicked.connect(self.cancel)
        run_row.addWidget(self.start_btn)
        run_row.addWidget(self.cancel_btn)
        run_row.addStretch(1)

        self.overall_bar = QProgressBar()
        self.overall_bar.setRange(0, SCALE)
        self.overall_bar.setFormat("Files: %p%")
        self.file_bar = QProgressBar()
        self.file_bar.setRange(0, SCALE)
        self.file_bar.setFormat("Current file: %p%")
        self.status_label = QLabel("Ready")
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setMinimumHeight(90)

        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(self.table, 1)
        tv.addWidget(self.settings_box)
        tv.addLayout(run_row)
        tv.addWidget(self.overall_bar)
        tv.addWidget(self.file_bar)
        tv.addWidget(self.status_label)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top)
        splitter.addWidget(self.log_view)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        QWidget.setTabOrder(self.add_file_btn, self.add_folder_btn)

    # ------------------------------------------------------------ settings
    def _load_into_widgets(self, s: AppSettings) -> None:
        self.engine_combo.setCurrentIndex(max(0, self.engine_combo.findData(s.engine)))
        self.recursive_cb.setChecked(s.recursive)
        self.overwrite_cb.setChecked(s.overwrite)
        self.source_edit.setText(s.source_lang_override or "")
        self.track_spin.setValue(-1 if s.track_override is None else s.track_override)
        self.ffmpeg_edit.setText(s.ffmpeg_dir)
        self.nllb_model.setCurrentText(s.nllb.model_id)
        self.nllb_device.setCurrentText(s.nllb.device)
        self.nllb_compute.setCurrentText(s.nllb.compute_type)
        self.nllb_beam.setValue(s.nllb.beam_size)
        self.llm_url.setText(s.llm.base_url)
        self.llm_model.setCurrentText(s.llm.model)
        self.llm_batch.setValue(s.llm.batch_size)
        self.llm_context.setValue(s.llm.context)

    def collect_settings(self) -> AppSettings:
        s = self._settings
        track = self.track_spin.value()
        nllb: NllbSettings = replace(
            s.nllb,
            model_id=self.nllb_model.currentText().strip() or DEFAULT_NLLB_MODEL,
            device=self.nllb_device.currentText(),
            compute_type=self.nllb_compute.currentText(),
            beam_size=self.nllb_beam.value(),
        )
        llm: LlmSettings = replace(
            s.llm,
            base_url=self.llm_url.text().strip() or LlmSettings().base_url,
            model=self.llm_model.currentText().strip(),
            batch_size=self.llm_batch.value(),
            context=self.llm_context.value(),
        )
        self._settings = replace(
            s,
            engine=str(self.engine_combo.currentData()),
            nllb=nllb,
            llm=llm,
            source_lang_override=self.source_edit.text().strip() or None,
            track_override=None if track < 0 else track,
            recursive=self.recursive_cb.isChecked(),
            overwrite=self.overwrite_cb.isChecked(),
            ffmpeg_dir=self.ffmpeg_edit.text().strip(),
        )
        return self._settings

    def _save(self) -> None:
        if not self._persist:
            return
        try:
            save_settings(self.collect_settings())
        except OSError as exc:
            self.append_log(f"Could not save settings: {exc}")

    def _update_engine_groups(self) -> None:
        engine = self.engine_combo.currentData()
        self.nllb_group.setVisible(engine == "nllb")
        self.llm_group.setVisible(engine == "llm")

    def _browse_ffmpeg(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Folder containing ffmpeg and ffprobe")
        if d:
            self.ffmpeg_edit.setText(d)

    def _refresh_models(self) -> None:
        self.llm_refresh.setEnabled(False)
        self.append_log("Listing models…")
        self._models_worker.start(self.llm_url.text().strip(), self._settings.llm.api_key, 5.0)

    def _on_models(self, names: list) -> None:
        self.llm_refresh.setEnabled(not self.is_running())
        current = self.llm_model.currentText()
        self.llm_model.clear()
        names = [n for n in names if "embed" not in n.lower()]
        self.llm_model.addItems(names)
        self.llm_model.setCurrentText(current or (names[0] if names else ""))
        self.append_log(
            f"Found {len(names)} model(s)." if names
            else "No models found - is the server running (e.g. `ollama serve`)?"
        )  # fmt: skip

    # --------------------------------------------------------------- tools
    def check_tools(self) -> bool:
        try:
            locate_tools(self.ffmpeg_edit.text().strip() or None)
        except ToolsMissingError as exc:
            QMessageBox.warning(
                self,
                "ffmpeg not found",
                f"{exc}\n\nYou can still configure settings; set the FFmpeg folder above "
                "or install ffmpeg before pressing Start.",
            )
            return False
        return True

    # --------------------------------------------------------------- queue
    def add_paths(self, paths: Iterable[Path]) -> int:
        """Synchronous add (single files / small inputs)."""
        recursive = self.recursive_cb.isChecked()
        found: list[Path] = []
        for p in paths:
            found.extend(discover_mkv(Path(p), recursive))
        return self._add_found(found)

    def add_paths_async(self, paths: Iterable[Path]) -> None:
        """Discover MKVs off the GUI thread; rows are added via signal."""
        self.append_log("Scanning…")
        self._discover.start(list(paths), self.recursive_cb.isChecked())

    def _on_discovered(self, files: list) -> None:
        if not self._add_found(files):
            self.append_log("No new .mkv files found.")

    def _add_found(self, files: Iterable[Path]) -> int:
        added = 0
        for f in files:
            key = str(f)
            if key in self._rows:
                continue
            self._rows[key] = self.table.rowCount()
            self.table.insertRow(self.table.rowCount())
            self._set_row(key, "Queued")
            added += 1
        if added:
            self.append_log(f"Added {added} file(s).")
        self._update_buttons()
        return added

    def _set_row(self, key: str, status: str, track: str = "", cues: str = "", msg: str = ""):
        row = self._rows[key]
        name = QTableWidgetItem(Path(key).name)
        name.setToolTip(key)
        name.setData(Qt.ItemDataRole.UserRole, key)
        self.table.setItem(row, COL_FILE, name)
        for col, text in ((COL_STATUS, status), (COL_TRACK, track), (COL_CUES, cues),
                          (COL_MSG, msg)):  # fmt: skip
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            self.table.setItem(row, col, item)

    def _add_files_dialog(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, "Add MKV files", "", "Matroska (*.mkv)")
        self.add_paths(Path(n) for n in names)

    def _add_folder_dialog(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Add folder")
        if d:
            self.add_paths_async([Path(d)])

    def _remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
        self._reindex()
        self._update_buttons()

    def _clear(self) -> None:
        self.table.setRowCount(0)
        self._rows.clear()
        self._update_buttons()

    def _reindex(self) -> None:
        self._rows = {}
        for r in range(self.table.rowCount()):
            self._rows[self.table.item(r, COL_FILE).data(Qt.ItemDataRole.UserRole)] = r

    def queued_files(self) -> list[Path]:
        return [Path(k) for k, _ in sorted(self._rows.items(), key=lambda kv: kv[1])]

    # ----------------------------------------------------------- drag/drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and not self.is_running():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        self.add_paths_async(paths)
        event.acceptProposedAction()

    # ----------------------------------------------------------------- run
    def is_running(self) -> bool:
        return self._thread is not None

    def _set_running(self, running: bool) -> None:
        for w in (self.add_file_btn, self.add_folder_btn, self.recursive_cb, self.remove_btn,
                  self.clear_btn, self.settings_box):  # fmt: skip
            w.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self._update_buttons()

    def _update_buttons(self) -> None:
        self.start_btn.setEnabled(not self.is_running() and self.table.rowCount() > 0)

    def start(self) -> None:
        if self.is_running():
            return
        files = self.queued_files()
        if not files:
            return
        settings = self.collect_settings()
        self._save()
        for key in self._rows:
            self._set_row(key, "Queued")
        self._total_files = len(files)
        self.overall_bar.setValue(0)
        self.file_bar.setValue(0)
        self.status_label.setText("Starting…")

        thread = QThread(self)
        worker = BatchWorker(files, settings, self._provider_factory)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.file_started.connect(self._on_file_started)
        worker.file_progress.connect(self._on_file_progress)
        worker.file_done.connect(self._on_file_done)
        worker.log.connect(self.append_log)
        worker.finished.connect(self._on_batch_finished)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._on_thread_finished)
        self._thread, self._worker = thread, worker
        self._set_running(True)
        self.append_log(f"Starting batch of {len(files)} file(s), engine: {settings.engine}.")
        thread.start()

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("Cancelling…")
            self.append_log("Cancel requested.")

    def _on_file_started(self, i: int, total: int, path: str) -> None:
        if path in self._rows:
            row = self._rows[path]
            self.table.item(row, COL_STATUS).setText("Running")
            self.table.scrollToItem(self.table.item(row, COL_FILE))
        self.file_bar.setValue(0)
        self.overall_bar.setValue(int(SCALE * i / max(total, 1)))
        self.status_label.setText(f"File {i + 1}/{total}: {Path(path).name}")

    def _on_file_progress(self, fraction: float, stage: str) -> None:
        self.file_bar.setValue(int(SCALE * max(0.0, min(1.0, fraction))))
        self.file_bar.setFormat(f"{stage}: %p%")

    def _on_file_done(self, i: int, total: int, result: FileResult) -> None:
        key = str(result.path)
        if key in self._rows:
            self._set_row(
                key,
                STATUS_LABELS.get(result.status, result.status.value),
                _describe_track(result),
                str(result.cue_count) if result.cue_count else "",
                result.message,
            )
        self.overall_bar.setValue(int(SCALE * (i + 1) / max(total, 1)))
        self.append_log(
            f"[{i + 1}/{total}] {result.path.name}: "
            f"{STATUS_LABELS.get(result.status, result.status.value)} {result.message}".rstrip()
        )

    def _on_batch_finished(self, results: list) -> None:
        counts: dict[FileStatus, int] = {}
        for r in results:
            counts[r.status] = counts.get(r.status, 0) + 1
        summary = ", ".join(f"{n} {s.value}" for s, n in counts.items()) or "nothing to do"
        self.status_label.setText(f"Finished: {summary}")
        self.file_bar.setFormat("Current file: %p%")
        self.append_log(f"Batch finished: {summary}.")

    def _on_thread_finished(self) -> None:
        thread, worker = self._thread, self._worker
        self._thread = self._worker = None
        if worker is not None:
            worker.deleteLater()
        if thread is not None:
            thread.deleteLater()
        self._set_running(False)
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    # ---------------------------------------------------------------- misc
    def append_log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        for line in str(message).splitlines() or [""]:
            self.log_view.appendPlainText(f"[{stamp}] {line}")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.is_running():
            if self._close_pending:
                answer = QMessageBox.question(
                    self,
                    "Force quit?",
                    "Force quit? The current operation will be abandoned.",
                )
                if answer == QMessageBox.StandardButton.Yes:
                    self._save()
                    os._exit(0)
                event.ignore()
                return
            self._close_pending = True
            self.cancel()
            self.status_label.setText("Cancelling, window will close when finished…")
            event.ignore()
            return
        self._save()
        event.accept()

