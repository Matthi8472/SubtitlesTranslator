from __future__ import annotations

import sys
import types

import pytest

from subtrans import __main__ as entry


@pytest.fixture
def routes(monkeypatch):
    calls: dict[str, list] = {"cli": [], "gui": []}
    cli_mod = types.ModuleType("subtrans.cli")
    cli_mod.main = lambda a: calls["cli"].append(list(a)) or 0
    gui_app = types.ModuleType("subtrans.gui.app")
    gui_app.run = lambda: calls["gui"].append(True) or 0
    monkeypatch.setitem(sys.modules, "subtrans.cli", cli_mod)
    monkeypatch.setitem(sys.modules, "subtrans.gui.app", gui_app)
    monkeypatch.setattr("subtrans.gui.app", gui_app, raising=False)
    return calls


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_prints_usage_and_never_starts_gui(routes, capsys, flag):
    assert entry.main([flag]) == 0
    out = capsys.readouterr().out
    assert "--cli" in out and "GUI" in out
    assert routes == {"cli": [], "gui": []}


@pytest.mark.parametrize("args", [["movie.mkv"], ["--engine", "nllb"], ["--overwrite"]])
def test_other_args_go_to_cli(routes, args):
    assert entry.main(args) == 0
    assert routes["cli"] == [args] and not routes["gui"]


def test_explicit_cli_flag_is_stripped(routes):
    entry.main(["--cli", "--help"])
    assert routes["cli"] == [["--help"]]


@pytest.mark.parametrize("args", [[], ["-platform", "offscreen"]])
def test_no_args_or_qt_args_start_gui(routes, args):
    entry.main(args)
    assert routes["gui"] == [True] and not routes["cli"]
