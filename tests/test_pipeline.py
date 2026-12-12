from __future__ import annotations

from pathlib import Path

from conftest import make_track
from subtrans.core.cancel import CancelToken
from subtrans.core.models import FileStatus
from subtrans.core.pipeline import BatchCallbacks, BatchRunner, process_file
from subtrans.core.settings import AppSettings
from subtrans.translate.base import TranslationError, TranslationProvider


class FakeProvider(TranslationProvider):
    name = "fake"

    def __init__(self, fn=None, prepare_error=None):
        self.fn = fn or (lambda c: f"EN {' '.join(c.text.split())}")
        self.prepare_error = prepare_error
        self.prepared = 0
        self.closed = 0
        self.seen = []

    def prepare(self, log):
        self.prepared += 1
        if self.prepare_error:
            raise self.prepare_error

    def translate(self, cues, source_lang, progress, cancel):
        self.seen.append((list(cues), source_lang))
        out = []
        for i, c in enumerate(cues, 1):
            cancel.raise_if_cancelled()
            out.append(self.fn(c))
            progress(i, len(cues))
        return out

    def close(self):
        self.closed += 1


def mkv(tmp_path: Path, name="ep.mkv") -> Path:
    p = tmp_path / name
    p.touch()
    return p


def run_one(p, settings=None, provider=None, cancel=None, **kw):
    provider = provider or FakeProvider()
    return process_file(
        p, settings or AppSettings(), lambda: provider, cancel or CancelToken(), **kw
    ), provider


def test_done_writes_srt_with_alignment_and_wrapping(fake_media, tmp_path):
    p = mkv(tmp_path)
    res, prov = run_one(p)
    assert res.status is FileStatus.DONE, res.message
    assert res.output == tmp_path / "ep.srt" and res.cue_count == 3
    assert prov.seen[0][1] == "dan"
    data = res.output.read_bytes()
    assert data.startswith(b"1\r\n00:00:01,000 --> 00:00:02,500\r\nEN Hej verden\r\n")
    assert b"00:00:03,000 --> 00:00:04,000\r\n" in data


def test_dash_cues_not_rewrapped(fake_media, tmp_path):
    p = mkv(tmp_path)
    fake_media["srt"] = "1\n00:00:01,000 --> 00:00:02,000\n- Hvad?\n- Ingenting.\n"
    prov = FakeProvider(lambda c: "- What?\n- Nothing at all that you could think of really, no")
    res, _ = run_one(p, provider=prov)
    body = res.output.read_bytes().decode()
    assert "- What?\r\n- Nothing at all that you could think of really, no\r\n" in body


def test_long_translation_wrapped(fake_media, tmp_path):
    p = mkv(tmp_path)
    prov = FakeProvider(lambda c: "word " * 20)
    res, _ = run_one(p, provider=prov)
    assert b"\r\n" in res.output.read_bytes().split(b"\r\n\r\n")[0].split(b"\r\n", 2)[2]


def test_alignment_mismatch_fails(fake_media, tmp_path):
    p = mkv(tmp_path)

    class Short(FakeProvider):
        def translate(self, cues, source_lang, progress, cancel):
            return ["x"] * (len(cues) - 1)

    res, _ = run_one(p, provider=Short())
    assert res.status is FileStatus.FAILED and "2 translations for 3 cues" in res.message
    assert not (tmp_path / "ep.srt").exists()


def test_existing_skipped_and_overwrite(fake_media, tmp_path):
    p = mkv(tmp_path)
    (tmp_path / "ep.srt").write_text("old")
    res, prov = run_one(p)
    assert res.status is FileStatus.SKIPPED_EXISTS and not prov.seen
    assert (tmp_path / "ep.srt").read_text() == "old"
    res, _ = run_one(p, settings=AppSettings(overwrite=True))
    assert res.status is FileStatus.DONE
    assert b"EN Hej" in (tmp_path / "ep.srt").read_bytes()


def test_skip_statuses_do_not_need_provider(fake_media, tmp_path):
    p = mkv(tmp_path)

    def boom():
        raise AssertionError("provider must not be created")

    for tracks, status in [
        ([], FileStatus.SKIPPED_NO_SUBS),
        ([make_track(0, codec="hdmv_pgs_subtitle", is_text=False)], FileStatus.SKIPPED_IMAGE_ONLY),
        ([make_track(0, language="eng")], FileStatus.SKIPPED_ENGLISH_ONLY),
    ]:
        fake_media["tracks"] = tracks
        res = process_file(p, AppSettings(), boom, CancelToken())
        assert res.status is status


def test_no_cues_fails(fake_media, tmp_path):
    fake_media["srt"] = "1\n00:00:01,000 --> 00:00:02,000\n\n"
    res, _ = run_one(mkv(tmp_path))
    assert res.status is FileStatus.FAILED and "no cues" in res.message


def test_unknown_language_passes_none(fake_media, tmp_path):
    fake_media["tracks"] = [make_track(0, language="und")]
    res, prov = run_one(mkv(tmp_path))
    assert res.status is FileStatus.DONE and prov.seen[0][1] is None
    s = AppSettings(source_lang_override="da", overwrite=True)
    _, prov = run_one(mkv(tmp_path), settings=s)
    assert prov.seen[0][1] == "da"


def test_limit_cues_writes_debug_file(fake_media, tmp_path):
    p = mkv(tmp_path)
    res, _ = run_one(p, limit_cues=1)
    assert res.output == tmp_path / "ep.debug.srt" and res.cue_count == 1
    assert not (tmp_path / "ep.srt").exists()


def test_cancel_mid_translate(fake_media, tmp_path):
    cancel = CancelToken()
    prov = FakeProvider(lambda c: (cancel.cancel(), "x")[1])
    res, _ = run_one(mkv(tmp_path), provider=prov, cancel=cancel)
    assert res.status is FileStatus.CANCELLED
    assert not (tmp_path / "ep.srt").exists()


def test_progress_stages_monotonic(fake_media, tmp_path):
    seen = []
    run_one(mkv(tmp_path), on_progress=lambda s, f: seen.append((s, f)))
    fracs = [f for _, f in seen]
    assert fracs == sorted(fracs) and fracs[-1] == 1.0
    assert {s for s, _ in seen} == {"probe", "extract", "translate", "write"}


def test_batch_error_isolation(fake_media, tmp_path):
    files = [mkv(tmp_path, f"e{i}.mkv") for i in range(3)]
    prov = FakeProvider(lambda c: (_ for _ in ()).throw(RuntimeError("boom")) if False else "ok")
    calls = {"n": 0}
    orig = prov.translate

    def flaky(cues, sl, progress, cancel):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return orig(cues, sl, progress, cancel)

    prov.translate = flaky
    done = []
    runner = BatchRunner(
        AppSettings(), lambda s: prov, CancelToken(),
        BatchCallbacks(on_file_done=lambda i, n, r: done.append((i, n, r.status))),
    )  # fmt: skip
    res = runner.run(files)
    assert [r.status for r in res] == [FileStatus.DONE, FileStatus.FAILED, FileStatus.DONE]
    assert "RuntimeError: boom" in res[1].message
    assert [d[:2] for d in done] == [(0, 3), (1, 3), (2, 3)]
    assert prov.prepared == 1 and prov.closed == 1


def test_batch_cancel_marks_remaining(fake_media, tmp_path):
    files = [mkv(tmp_path, f"e{i}.mkv") for i in range(3)]
    cancel = CancelToken()
    prov = FakeProvider()
    cb = BatchCallbacks(on_file_done=lambda i, n, r: cancel.cancel() if i == 0 else None)
    res = BatchRunner(AppSettings(), lambda s: prov, cancel, cb).run(files)
    assert [r.status for r in res] == [FileStatus.DONE, FileStatus.CANCELLED, FileStatus.CANCELLED]
    assert prov.closed == 1


def test_batch_prepare_failure_is_batch_level(fake_media, tmp_path):
    files = [mkv(tmp_path, f"e{i}.mkv") for i in range(3)]
    prov = FakeProvider(prepare_error=TranslationError("start Ollama"))
    res = BatchRunner(AppSettings(), lambda s: prov, CancelToken()).run(files)
    assert all(r.status is FileStatus.FAILED and r.message == "start Ollama" for r in res)
    assert prov.prepared == 1 and prov.closed == 1


def test_batch_lazy_provider_not_created_when_nothing_to_translate(fake_media, tmp_path):
    fake_media["tracks"] = []
    created = []
    res = BatchRunner(AppSettings(), lambda s: created.append(1), CancelToken()).run(
        [mkv(tmp_path)]
    )
    assert res[0].status is FileStatus.SKIPPED_NO_SUBS and not created
