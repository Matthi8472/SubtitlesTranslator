from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QThread  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from conftest import SAMPLE_SRT  # noqa: E402
from subtrans.core.models import FileStatus  # noqa: E402
from subtrans.core.settings import AppSettings  # noqa: E402
from subtrans.gui.main_window import MainWindow  # noqa: E402
from subtrans.gui.worker import BatchWorker  # noqa: E402
from subtrans.translate.base import TranslationProvider  # noqa: E402


class Fake(TranslationProvider):
    name = "fake"

    def prepare(self, log):
        pass

    def translate(self, cues, source_lang, progress, cancel):
        cancel.raise_if_cancelled()
        progress(len(cues), len(cues))
        return [f"EN {c.text}" for c in cues]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    assert cond()


def make_files(tmp_path, n=3):
    out = []
    for i in range(n):
        p = tmp_path / f"ep{i}.mkv"
        p.touch()
        out.append(p)
    return out


def run_worker(files, on_done=None):
    w = BatchWorker(files, AppSettings(), lambda s: Fake())
    t = QThread()
    w.moveToThread(t)
    events = {"started": [], "done": [], "finished": None}
    w.file_started.connect(lambda i, n, p: events["started"].append(i))

    def done(i, n, r):
        events["done"].append(r)
        if on_done:
            on_done(w, i)

    w.file_done.connect(done)
    w.finished.connect(lambda r: events.__setitem__("finished", r))
    w.finished.connect(t.quit)
    t.started.connect(w.run)
    t.start()
    pump(lambda: events["finished"] is not None)
    pump(t.isFinished)
    return events


def test_worker_emits_per_file_signals(app, fake_media, tmp_path):
    ev = run_worker(make_files(tmp_path))
    assert ev["started"] == [0, 1, 2]
    assert [r.status for r in ev["done"]] == [FileStatus.DONE] * 3
    assert len(ev["finished"]) == 3
    assert (tmp_path / "ep0.srt").exists()
    assert fake_media["srt"] == SAMPLE_SRT


def test_worker_cancel_stops_batch(app, fake_media, tmp_path):
    ev = run_worker(make_files(tmp_path, 4), lambda w, i: w.cancel() if i == 0 else None)
    statuses = [r.status for r in ev["done"]]
    assert statuses[0] is FileStatus.DONE
    assert statuses[1:] == [FileStatus.CANCELLED] * 3


def test_main_window_engine_switch_and_run(app, fake_media, tmp_path):
    win = MainWindow(AppSettings(), lambda s: Fake(), persist=False)
    win.show()
    assert win.nllb_group.isVisible() and not win.llm_group.isVisible()
    win.engine_combo.setCurrentIndex(win.engine_combo.findData("llm"))
    assert win.llm_group.isVisible() and not win.nllb_group.isVisible()
    assert win.collect_settings().engine == "llm"
    win.engine_combo.setCurrentIndex(win.engine_combo.findData("nllb"))

    files = make_files(tmp_path, 2)
    assert win.add_paths([tmp_path]) == 2
    assert win.add_paths(files) == 0
    win.start()
    assert win.is_running()
    pump(lambda: not win.is_running())
    assert win.table.item(0, 1).text() == "Done"
    assert win.table.item(1, 3).text() == "3"
    assert win.log_view.toPlainText().count("[") > 0
    win.close()
