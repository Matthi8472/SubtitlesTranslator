from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from conftest import make_track
from subtrans.core import tools as tools_mod
from subtrans.core.cancel import CancelToken
from subtrans.core.models import Cue, FileStatus
from subtrans.core.paths import discover_mkv, input_arg
from subtrans.core.pipeline import BatchCallbacks, BatchRunner
from subtrans.core.settings import AppSettings, settings_from_dict
from subtrans.core.subtitles import load_cues, wrap_lines, write_srt
from subtrans.translate.base import TranslationError, TranslationProvider


class Boom(TranslationProvider):
    name = "boom"

    def prepare(self, log):
        raise RuntimeError("kaboom")

    def translate(self, cues, source_lang, progress, cancel):
        return []


def test_lazy_provider_non_translation_error_is_batch_level(fake_media, tmp_path):
    fake_media["tracks"] = [make_track()] if "tracks" in fake_media else None
    files = []
    for i in range(2):
        p = tmp_path / f"e{i}.mkv"
        p.write_bytes(b"x")
        files.append(p)
    calls = []

    def factory(s):
        calls.append(1)
        return Boom()

    runner = BatchRunner(AppSettings(), factory, CancelToken())
    res = runner.run(files)
    assert [r.status for r in res] == [FileStatus.FAILED] * 2
    assert len(calls) == 1
    assert "kaboom" in res[0].message
    assert runner._lazy.provider is None
    with pytest.raises(TranslationError):
        runner._lazy()


def test_callback_errors_do_not_abort_batch(fake_media, tmp_path):
    files = []
    for i in range(2):
        p = tmp_path / f"e{i}.mkv"
        p.write_bytes(b"x")
        files.append(p)
    logs = []

    def bad(*a):
        raise ValueError("ui broke")

    cb = BatchCallbacks(on_file_start=bad, on_file_progress=bad, on_file_done=bad, on_log=logs.append)
    res = BatchRunner(AppSettings(), lambda s: Boom(), CancelToken(), cb).run(files)
    assert len(res) == 2
    assert any("callback error" in m for m in logs)


def test_write_srt_no_overwrite_existing_and_no_tmp(tmp_path):
    out = tmp_path / "a.srt"
    out.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        write_srt(out, [Cue(0, 0, 1000, "hi")], overwrite=False)
    assert out.read_bytes() == b"keep"
    assert [p.name for p in tmp_path.iterdir()] == ["a.srt"]
    new = tmp_path / "b.srt"
    write_srt(new, [Cue(0, 0, 1000, "hi")], overwrite=False)
    assert new.exists() and sorted(p.name for p in tmp_path.iterdir()) == ["a.srt", "b.srt"]


def test_wrap_many_words_uses_greedy_and_keeps_words():
    text = " ".join(f"w{i}" for i in range(400))
    out = wrap_lines(text)
    assert out.split() == text.split()
    assert all(len(line) <= 42 for line in out.split("\n"))


def test_load_cues_rejects_huge_file(tmp_path, monkeypatch):
    p = tmp_path / "big.srt"
    p.write_bytes(b"1\n")
    monkeypatch.setattr("subtrans.core.subtitles.MAX_SUBTITLE_BYTES", 0)
    with pytest.raises(ValueError, match="too large"):
        load_cues(p)


def test_discover_returns_absolute_and_input_arg_safe(tmp_path, monkeypatch):
    (tmp_path / "-weird.mkv").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    found = discover_mkv(Path("."))
    assert found and all(p.is_absolute() for p in found)
    assert not input_arg(Path("-weird.mkv")).startswith("-")


@pytest.mark.skipif(sys.platform != "win32", reason="exe-only lookup")
def test_find_tool_ignores_cwd_relative_and_non_exe(tmp_path, monkeypatch):
    good = tmp_path / "good"
    cwd = tmp_path / "cwd"
    good.mkdir()
    cwd.mkdir()
    (cwd / "ffmpeg.exe").write_bytes(b"x")
    (good / "ffmpeg.bat").write_bytes(b"x")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(cwd), str(good)]))
    assert tools_mod.find_tool("ffmpeg") is None
    (good / "ffmpeg.exe").write_bytes(b"x")
    assert tools_mod.find_tool("ffmpeg") == str(good / "ffmpeg.exe")


def test_settings_clamped_and_nonfinite_rejected():
    s = settings_from_dict(
        {
            "nllb": {"beam_size": 99, "batch_size": 0},
            "llm": {
                "batch_size": 9999,
                "context": 500,
                "temperature": float("nan"),
                "timeout": 1,
                "max_tokens": 10**9,
            },
        }
    )
    assert s.nllb.beam_size == 10 and s.nllb.batch_size == 1
    assert s.llm.batch_size == 256 and s.llm.context == 20
    assert s.llm.temperature == 0.2
    assert s.llm.timeout == 5.0 and isinstance(s.llm.timeout, float)
    assert s.llm.max_tokens == 32768
    assert settings_from_dict({"llm": {"timeout": float("inf")}}).llm.timeout == 120.0
    assert settings_from_dict({"llm": {"temperature": 7}}).llm.temperature == 2.0
