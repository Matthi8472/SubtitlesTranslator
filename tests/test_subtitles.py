from __future__ import annotations

import os
from pathlib import Path

import pytest

from subtrans.core.models import Cue
from subtrans.core.subtitles import (
    is_dash_dialogue,
    load_cues,
    parse_subtitles,
    serialize_srt,
    wrap_lines,
    write_srt,
)

ASS_HEAD = (
    "[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\n"
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
    "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
    "Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1\n"
    "Style: Sign,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1\n"
    "\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
)  # fmt: skip


def ass(*events: str) -> str:
    return ASS_HEAD + "".join(events)


def dlg(start: str, end: str, text: str, style: str = "Default", kind: str = "Dialogue") -> str:
    return f"{kind}: 0,{start},{end},{style},,0,0,0,,{text}\n"


def test_srt_tags_entities_and_exact_timestamps():
    srt = "1\n00:01:02,345 --> 00:01:04,006\n<i>Hi</i>&nbsp;there &amp; you\n<b>second</b>\n"
    cues = parse_subtitles(srt, "srt")
    assert cues == [Cue(0, 62345, 64006, "Hi there & you\nsecond")]


def test_ass_override_tags_and_newlines():
    text = ass(dlg("0:00:01.00", "0:00:02.50", r"{\an8\pos(10,10)}Hello\Nworld\hx"))
    cues = parse_subtitles(text, "ass")
    assert [(c.start_ms, c.end_ms, c.text) for c in cues] == [(1000, 2500, "Hello\nworld x")]


def test_ass_drawings_comments_and_empty_removed():
    text = ass(
        dlg("0:00:01.00", "0:00:02.00", r"{\p1}m 0 0 l 10 10{\p0}"),
        dlg("0:00:01.00", "0:00:02.00", "note", kind="Comment"),
        dlg("0:00:03.00", "0:00:04.00", r"{\i1}{\i0}"),
        dlg("0:00:05.00", "0:00:06.00", "Keep"),
    )
    assert [c.text for c in parse_subtitles(text, "ass")] == ["Keep"]


def test_ass_sign_skip_toggle():
    sign = dlg("0:00:01.00", "0:00:02.00", r"{\pos(100,100)}SIGN", style="Sign")
    text = ass(sign, dlg("0:00:03.00", "0:00:04.00", "talk"))
    assert [c.text for c in parse_subtitles(text, "ass", skip_ass_signs=True)] == ["talk"]
    assert [c.text for c in parse_subtitles(text, "ass", skip_ass_signs=False)] == ["SIGN", "talk"]


def test_ssa_parses():
    text = (
        "[Script Info]\nScriptType: v4.00\n\n[V4 Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, TertiaryColour, "
        "BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
        "MarginV, AlphaLevel, Encoding\n"
        "Style: Default,Arial,20,16777215,255,0,0,0,0,1,2,2,2,10,10,10,0,1\n\n[Events]\n"
        "Format: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: Marked=0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello\\NSSA\n"
    )
    assert [c.text for c in parse_subtitles(text, "ssa")] == ["Hello\nSSA"]


def test_webvtt():
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n<b>Hey</b>\nthere\n\n00:00:03.000 --> 00:00:04.000\nyo\n"
    cues = parse_subtitles(vtt, "vtt")
    assert [(c.start_ms, c.end_ms, c.text) for c in cues] == [
        (1000, 2000, "Hey\nthere"),
        (3000, 4000, "yo"),
    ]


def test_sorted_reindexed_and_invalid_durations_dropped():
    srt = (
        "1\n00:00:05,000 --> 00:00:06,000\nlate\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nearly\n\n"
        "3\n00:00:03,000 --> 00:00:03,000\nzero\n"
    )
    cues = parse_subtitles(srt, "srt")
    assert [(c.index, c.text) for c in cues] == [(0, "early"), (1, "late")]


def test_dedupe_identical_and_overlapping_duplicates():
    srt = (
        "1\n00:00:01,000 --> 00:00:03,000\nsame\n\n"
        "2\n00:00:01,000 --> 00:00:03,000\nsame\n\n"
        "3\n00:00:02,000 --> 00:00:04,000\nsame\n\n"
        "4\n00:00:05,000 --> 00:00:06,000\nsame\n"
    )
    cues = parse_subtitles(srt, "srt")
    assert [(c.start_ms, c.end_ms) for c in cues] == [(1000, 3000), (5000, 6000)]


def test_load_cues_encoding_fallback(tmp_path: Path):
    p = tmp_path / "a.srt"
    p.write_bytes("1\n00:00:01,000 --> 00:00:02,000\nbl\u00e5b\u00e6rgr\u00f8d\n".encode("cp1252"))
    assert load_cues(p)[0].text == "bl\u00e5b\u00e6rgr\u00f8d"
    q = tmp_path / "b.srt"
    q.write_bytes(b"\xef\xbb\xbf1\n00:00:01,000 --> 00:00:02,000\nbom\n")
    assert load_cues(q)[0].text == "bom"


def test_wrap_short_stays_single_line():
    assert wrap_lines("Hello there") == "Hello there"
    assert wrap_lines("Hello\nthere") == "Hello there"


def test_wrap_balanced_two_lines_no_word_loss():
    text = "This is a rather long subtitle line that needs wrapping"
    out = wrap_lines(text)
    lines = out.split("\n")
    assert len(lines) == 2
    assert " ".join(lines) == text
    assert max(map(len, lines)) <= 42
    assert abs(len(lines[0]) - len(lines[1])) < 12


def test_wrap_overflow_keeps_extra_lines():
    text = " ".join(["word"] * 40)
    out = wrap_lines(text, width=20, max_lines=2)
    assert len(out.split("\n")) > 2
    assert " ".join(out.split()) == text


def test_wrap_single_huge_word():
    assert wrap_lines("x" * 60) == "x" * 60


def test_dash_dialogue_detection():
    assert is_dash_dialogue("- Hi\n- Yo")
    assert is_dash_dialogue("Intro\n\u2013 Yo")
    assert not is_dash_dialogue("well-known thing")


def test_serialize_srt_crlf_numbering_no_bom():
    cues = [Cue(5, 1000, 2500, "Hello\nworld"), Cue(9, 3_661_001, 3_662_000, "Bye")]
    data = serialize_srt(cues)
    assert not data.startswith(b"\xef\xbb\xbf")
    assert data == (
        b"1\r\n00:00:01,000 --> 00:00:02,500\r\nHello\r\nworld\r\n\r\n"
        b"2\r\n01:01:01,001 --> 01:01:02,000\r\nBye\r\n\r\n"
    )
    assert b"\n" not in data.replace(b"\r\n", b"")


def test_serialize_unicode_utf8():
    assert "blåbær".encode() in serialize_srt([Cue(0, 0, 1, "blåbær")])


def test_write_srt_overwrite_and_no_temp_left(tmp_path: Path):
    out = tmp_path / "x.srt"
    write_srt(out, [Cue(0, 0, 1000, "a")], overwrite=False)
    with pytest.raises(FileExistsError):
        write_srt(out, [Cue(0, 0, 1000, "b")], overwrite=False)
    assert b"a" in out.read_bytes()
    write_srt(out, [Cue(0, 0, 1000, "b")], overwrite=True)
    assert b"\r\nb\r\n" in out.read_bytes()
    assert [p.name for p in tmp_path.iterdir()] == ["x.srt"]


def test_write_srt_race_target_appears_after_check(tmp_path: Path, monkeypatch):
    out = tmp_path / "x.srt"
    real_rename = os.rename

    def racing_rename(src, dst, *a, **k):
        Path(dst).write_bytes(b"other")
        return real_rename(src, dst, *a, **k)

    monkeypatch.setattr(os, "rename", racing_rename)
    with pytest.raises(FileExistsError):
        write_srt(out, [Cue(0, 0, 1000, "a")], overwrite=False)
    assert out.read_bytes() == b"other"
    assert [p.name for p in tmp_path.iterdir()] == ["x.srt"]
