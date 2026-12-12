"""QApplication bootstrap."""

from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

from subtrans import __version__


def run() -> int:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("SubtitlesTranslator")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")

    from subtrans.gui.main_window import MainWindow

    window = MainWindow()
    window.show()
    window.check_tools()
    return app.exec()
