"""Entry point: GUI by default, `--cli` for the headless batch mode."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence


def _fix_std_streams() -> None:
    """Windowed (frozen) apps have None stdout/stderr; redirect to devnull."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115


USAGE = """\
usage: subtrans                 start the GUI (no arguments)
       subtrans --cli ...       headless batch mode (see: subtrans --cli --help)
"""

# Single-dash options consumed by Qt itself; they keep the GUI mode.
_QT_FLAGS = {"-platform", "-style", "-stylesheet", "-widgetcount", "-reverse", "-qmljsdebugger"}


def _is_gui_args(args: list[str]) -> bool:
    return all(a in _QT_FLAGS or not a.startswith("-") for a in args) and (
        not args or args[0] in _QT_FLAGS
    )


def main(argv: Sequence[str] | None = None) -> int:
    _fix_std_streams()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        sys.stdout.write(USAGE)
        return 0
    if not _is_gui_args(args):
        args = [a for a in args if a != "--cli"]
        from subtrans.cli import main as cli_main

        return cli_main(args)
    from subtrans.gui import app

    return int(app.run() or 0)


if __name__ == "__main__":
    sys.exit(main())
