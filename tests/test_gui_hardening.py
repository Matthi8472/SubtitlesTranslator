from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtGui import QCloseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from subtrans.core.settings import AppSettings  # noqa: E402
from subtrans.gui import main_window as mw  # noqa: E402
from test_gui_worker import make_files, pump  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_async_discovery(app, tmp_path):
    make_files(tmp_path, 3)
    win = mw.MainWindow(AppSettings(), persist=False)
    win.add_paths_async([tmp_path])
    pump(lambda: win.table.rowCount() == 3)


def test_second_close_offers_force_quit(app, monkeypatch):
    win = mw.MainWindow(AppSettings(), persist=False)
    win._thread = object()  # simulate a running batch
    win.cancel = lambda: None
    exits = []
    monkeypatch.setattr(mw.os, "_exit", lambda code: exits.append(code))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    ev = QCloseEvent()
    win.closeEvent(ev)
    assert win._close_pending and not ev.isAccepted() and not exits
    ev2 = QCloseEvent()
    win.closeEvent(ev2)
    assert not ev2.isAccepted() and not exits
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    win.closeEvent(QCloseEvent())
    assert exits == [0]
    win._thread = None
