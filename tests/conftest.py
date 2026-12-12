from __future__ import annotations

import pytest

from subtrans.core.models import SubtitleTrack
from subtrans.core.tools import Tools


def make_track(sub_index: int = 0, **kw) -> SubtitleTrack:
    base = dict(
        stream_index=sub_index + 2, sub_index=sub_index, codec="subrip", language="dan",
        title=None, forced=False, default=False, hearing_impaired=False, is_text=True,
    )  # fmt: skip
    base.update(kw)
    return SubtitleTrack(**base)


SAMPLE_SRT = (
    "1\n00:00:01,000 --> 00:00:02,500\nHej verden\n\n"
    "2\n00:00:03,000 --> 00:00:04,000\n- Hvad?\n- Ingenting.\n\n"
    "3\n00:00:05,000 --> 00:00:06,000\nGod morgen\n"
)


@pytest.fixture
def fake_media(monkeypatch, tmp_path):
    """Patch ffmpeg-facing functions in the pipeline so no external tools are needed."""
    from subtrans.core import pipeline

    state = {"tracks": [make_track(0)], "srt": SAMPLE_SRT}
    monkeypatch.setattr(pipeline, "locate_tools", lambda _d=None: Tools("ffmpeg", "ffprobe"))
    monkeypatch.setattr(pipeline, "probe_tracks", lambda tools, mkv, cancel=None: state["tracks"])

    def fake_extract(tools, mkv, track, out_dir, cancel=None):
        p = out_dir / "t.srt"
        p.write_text(state["srt"], encoding="utf-8")
        return p

    monkeypatch.setattr(pipeline, "extract_track", fake_extract)
    return state
