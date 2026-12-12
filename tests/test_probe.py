from __future__ import annotations

import json

from subtrans.core.probe import parse_probe_json

CANNED = json.loads("""
{"streams": [
 {"index": 2, "codec_name": "subrip", "codec_type": "subtitle",
  "disposition": {"default": 0, "forced": 0, "hearing_impaired": 0},
  "tags": {"language": "dan", "title": "cc"}},
 {"index": 3, "codec_name": "subrip", "codec_type": "subtitle",
  "disposition": {"default": 1, "forced": 0},
  "tags": {"LANGUAGE": "dan"}},
 {"index": 4, "codec_name": "hdmv_pgs_subtitle", "codec_type": "subtitle",
  "disposition": {"forced": 1}, "tags": {"language": "eng", "title": "Forced"}},
 {"index": 5, "codec_name": "ass", "codec_type": "subtitle",
  "disposition": {"hearing_impaired": 1}, "tags": {"title": "Dialogue"}}
]}
""")


def test_parse_canned_probe():
    t = parse_probe_json(CANNED)
    assert [x.sub_index for x in t] == [0, 1, 2, 3]
    assert [x.stream_index for x in t] == [2, 3, 4, 5]
    assert t[0].hearing_impaired and t[0].title == "cc" and t[0].language == "dan"
    assert not t[1].hearing_impaired and t[1].default and t[1].language == "dan"
    assert t[2].forced and not t[2].is_text
    assert t[3].is_text and t[3].hearing_impaired and t[3].language is None


def test_frame_count_tags():
    def fc(tags):
        data = {"streams": [{"index": 0, "codec_name": "subrip", "tags": tags}]}
        return parse_probe_json(data)[0].frame_count

    assert fc({"NUMBER_OF_FRAMES": "354"}) == 354
    assert fc({"NUMBER_OF_FRAMES-eng": "20"}) == 20
    assert fc({"NUMBER_OF_FRAMES": "x"}) is None and fc({}) is None


def test_empty_and_missing_streams():
    assert parse_probe_json({}) == []
    assert parse_probe_json({"streams": []}) == []


def test_hi_title_variants():
    def hi(title: str) -> bool:
        data = {"streams": [{"index": 0, "codec_name": "subrip", "tags": {"title": title}}]}
        return parse_probe_json(data)[0].hearing_impaired

    assert hi("English SDH") and hi("Hearing Impaired") and hi("CC")
    assert not hi("Accent") and not hi("Dansk")
