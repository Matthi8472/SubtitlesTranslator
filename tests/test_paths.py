from __future__ import annotations

from pathlib import Path

from subtrans.core.paths import debug_output_path_for, discover_mkv, output_path_for


def test_output_path_dots_and_uppercase():
    p = Path("D:/x/Show.S01E01.DANiSH.1080p.MKV")
    assert output_path_for(p) == Path("D:/x/Show.S01E01.DANiSH.1080p.srt")
    assert debug_output_path_for(Path("D:/x/a.b.mkv")) == Path("D:/x/a.b.debug.srt")


def test_discover(tmp_path: Path):
    (tmp_path / "E10.mkv").touch()
    (tmp_path / "E2.MKV").touch()
    (tmp_path / "x.mp4").touch()
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "E1.mkv").touch()
    flat = discover_mkv(tmp_path)
    assert [p.name for p in flat] == ["E2.MKV", "E10.mkv"]
    rec = discover_mkv(tmp_path, recursive=True)
    assert len(rec) == 3 and sub / "E1.mkv" in rec
    assert discover_mkv(tmp_path / "E10.mkv") == [tmp_path / "E10.mkv"]
    assert discover_mkv(tmp_path / "x.mp4") == []
    assert discover_mkv(tmp_path / "missing") == []
