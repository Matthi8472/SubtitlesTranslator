from __future__ import annotations

import subprocess

import pytest

from subtrans.core.extract import extract_track
from subtrans.core.probe import probe_tracks
from subtrans.core.subtitles import load_cues
from subtrans.core.tools import ToolsMissingError, locate_tools

try:
    TOOLS = locate_tools()
except ToolsMissingError:
    TOOLS = None

pytestmark = pytest.mark.skipif(TOOLS is None, reason="ffmpeg/ffprobe not available")


def test_probe_and_extract_tiny_mkv(tmp_path):
    srt = tmp_path / "s.srt"
    srt.write_bytes(
        b"1\n00:00:00,500 --> 00:00:01,500\nHej\n\n2\n00:00:02,000 --> 00:00:03,000\nVerden\n"
    )
    mkv = tmp_path / "t.mkv"
    subprocess.run(
        [TOOLS.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=black:s=64x64:d=4:r=5", "-i", str(srt), "-map", "0", "-map", "1",
         "-c:v", "mpeg4", "-c:s", "srt", "-metadata:s:s:0", "language=dan", str(mkv)],
        check=True, stdin=subprocess.DEVNULL, capture_output=True,
    )  # fmt: skip
    tracks = probe_tracks(TOOLS, mkv)
    assert len(tracks) == 1 and tracks[0].language == "dan" and tracks[0].is_text
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cues = load_cues(extract_track(TOOLS, mkv, tracks[0], out_dir))
    assert [(c.start_ms, c.end_ms, c.text) for c in cues] == [
        (500, 1500, "Hej"),
        (2000, 3000, "Verden"),
    ]
