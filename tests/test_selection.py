from __future__ import annotations

from conftest import make_track
from subtrans.core.models import FileStatus
from subtrans.core.selection import SkipReason, choose_track, choose_track_explained


def test_real_media_cc_vs_plain_picks_plain():
    tracks = [
        make_track(0, stream_index=2, title="cc", hearing_impaired=True),
        make_track(1, stream_index=3),
    ]
    assert choose_track(tracks).stream_index == 3


def test_no_streams_and_image_only():
    r = choose_track([])
    assert isinstance(r, SkipReason) and r.status is FileStatus.SKIPPED_NO_SUBS
    r = choose_track([make_track(0, codec="hdmv_pgs_subtitle", is_text=False)])
    assert r.status is FileStatus.SKIPPED_IMAGE_ONLY and "hdmv_pgs_subtitle" in r.message


def test_english_only_skipped_but_foreign_wins_over_english():
    eng = make_track(0, language="eng")
    assert choose_track([eng]).status is FileStatus.SKIPPED_ENGLISH_ONLY
    assert choose_track([eng, make_track(1, language="fre")]).sub_index == 1


def test_forced_excluded_unless_override():
    forced = make_track(0, forced=True)
    assert choose_track([forced]).status is FileStatus.SKIPPED_NO_SUBS
    assert choose_track([forced], track_override=0) is forced


def test_ranking_default_then_lowest():
    a, b, c = make_track(0), make_track(1, default=True), make_track(2, default=True)
    assert choose_track([a, b, c]) is b
    assert choose_track([a, make_track(1)]) is a


def test_override_rules():
    img = make_track(0, codec="dvd_subtitle", is_text=False)
    txt = make_track(1)
    assert choose_track([img, txt], track_override=1) is txt
    r = choose_track([img, txt], track_override=0)
    assert r.status is FileStatus.FAILED and "image" in r.message
    r = choose_track([img, txt], track_override=7)
    assert r.status is FileStatus.FAILED and "does not exist" in r.message


def test_source_language_override_filters():
    da, sv = make_track(0, language="dan"), make_track(1, language="swe")
    assert choose_track([da, sv], source_lang_override="sv") is sv
    assert choose_track([da, sv], source_lang_override="Danish") is da
    und = make_track(0, language="und")
    assert choose_track([und], source_lang_override="de") is und
    assert choose_track([da], source_lang_override="de").status is FileStatus.SKIPPED_NO_SUBS


def test_partial_plain_track_loses_to_full_sdh():
    cc = make_track(0, stream_index=2, title="cc", hearing_impaired=True, frame_count=354)
    plain = make_track(1, stream_index=3, frame_count=20)
    r, note = choose_track_explained([cc, plain])
    assert r is cc and "partial" in note and "#1" in note


def test_both_full_prefers_plain():
    cc = make_track(0, hearing_impaired=True, frame_count=300)
    plain = make_track(1, frame_count=290)
    r, note = choose_track_explained([cc, plain])
    assert r is plain and note is None


def test_unknown_counts_keep_old_behaviour():
    cc = make_track(0, hearing_impaired=True)
    plain = make_track(1)
    assert choose_track([cc, plain]) is plain
    small = [make_track(0, hearing_impaired=True, frame_count=30), make_track(1, frame_count=5)]
    assert choose_track(small).sub_index == 1  # max < 40: partial rule off
