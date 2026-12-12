from pathlib import Path
from types import SimpleNamespace

import pytest

from subtrans.core.cancel import CancelledError, CancelToken
from subtrans.core.models import Cue
from subtrans.translate import nllb_ct2
from subtrans.translate.base import TranslationError
from subtrans.translate.nllb_ct2 import NllbCt2Provider


class FakeSP:
    def encode(self, text, out_type=str):
        return ["▁" + w for w in text.split()]

    def decode(self, pieces):
        return "".join(pieces).replace("▁", " ").strip()


def make_fake_ct2(
    fail_cuda_warmup=False, cuda=True, supported=("int8", "int8_float16", "float16", "float32")
):
    calls = []

    class FakeTranslator:
        def __init__(self, path, device="cpu", compute_type="default", **kw):
            self.device = device
            self.compute_type = compute_type
            FakeTranslator.instances.append(self)

        def translate_batch(self, src, **kw):
            calls.append((self.device, src, kw))
            if self.device == "cuda" and fail_cuda_warmup:
                raise RuntimeError("cublas64_12.dll not found")
            res = []
            for s in src:
                words = [t.lstrip("▁").upper() for t in s[1:-1]]
                hyp = [kw["target_prefix"][0][0], *["▁" + w for w in words], "</s>"]
                res.append(SimpleNamespace(hypotheses=[hyp]))
            return res

    FakeTranslator.instances = []
    mod = SimpleNamespace(
        Translator=FakeTranslator,
        get_cuda_device_count=lambda: 1 if cuda else 0,
        get_supported_compute_types=lambda dev: set(supported),
    )
    return mod, calls


@pytest.fixture
def patch(monkeypatch, tmp_path):
    def apply(**kw):
        mod, calls = make_fake_ct2(**kw)
        monkeypatch.setattr(nllb_ct2, "_import_ct2", lambda: mod)
        monkeypatch.setattr(nllb_ct2, "_load_sentencepiece", lambda p: FakeSP())
        monkeypatch.setattr(
            nllb_ct2, "ensure_model", lambda *a, **k: (tmp_path, tmp_path / "sp.model")
        )
        return mod, calls

    return apply


def cues(*texts):
    return [Cue(i, i * 1000, i * 1000 + 900, t) for i, t in enumerate(texts)]


def test_exact_tokens_prefix_and_decode(patch):
    mod, calls = patch()
    p = NllbCt2Provider(beam_size=3, batch_size=8)
    logs = []
    p.prepare(logs.append)
    assert (p.used_device, p.used_compute_type) == ("cuda", "int8_float16")
    calls.clear()
    out = p.translate(cues("hej verden"), "dan", lambda a, b: None, CancelToken())
    assert out == ["HEJ VERDEN"]  # target-lang token and </s> dropped
    dev, src, kw = calls[0]
    assert src == [["dan_Latn", "▁hej", "▁verden", "</s>"]]
    assert kw["target_prefix"] == [["eng_Latn"]]
    assert kw["beam_size"] == 3 and kw["max_batch_size"] == 8 and kw["batch_type"] == "examples"
    assert kw["no_repeat_ngram_size"] == 3 and kw["repetition_penalty"] == pytest.approx(1.1)
    assert kw["max_decoding_length"] == min(256, 2 * 4 + 16)


def test_order_untranslatable_and_dialogue(patch):
    mod, calls = patch()
    p = NllbCt2Provider(batch_size=2)
    p.prepare(lambda m: None)
    calls.clear()
    cs = cues("a bbb cc", "[musik]", "- ja\n- nej nej nej", "d", "♪", "ee ff")
    prog = []
    out = p.translate(cs, "da", lambda d, t: prog.append((d, t)), CancelToken())
    assert out == ["A BBB CC", "[musik]", "- JA\n- NEJ NEJ NEJ", "D", "♪", "EE FF"]
    sent = [s for _, src, _ in calls for s in src]
    assert all("▁musik" not in s and "♪" not in "".join(s) for s in sent)
    assert len(sent) == 5
    assert prog[-1] == (6, 6)
    assert [d for d, _ in prog] == sorted(d for d, _ in prog)


def test_batches_and_cancel(patch):
    mod, calls = patch()
    p = NllbCt2Provider(batch_size=2)
    p.prepare(lambda m: None)
    calls.clear()
    tok = CancelToken()

    def progress(d, t):
        if d >= 1:
            tok.cancel()

    with pytest.raises(CancelledError):
        p.translate(cues(*["x"] * 7), "dan", progress, tok)
    assert len(calls) == 1  # cancelled between batches


def test_unknown_source_language(patch):
    patch()
    p = NllbCt2Provider()
    p.prepare(lambda m: None)
    for lang in (None, "xx-nonsense"):
        with pytest.raises(TranslationError, match="Source language"):
            p.translate(cues("a"), lang, lambda a, b: None, CancelToken())


def test_cuda_warmup_failure_falls_back_to_cpu(patch):
    mod, calls = patch(fail_cuda_warmup=True)
    p = NllbCt2Provider()
    logs = []
    p.prepare(logs.append)
    assert (p.used_device, p.used_compute_type) == ("cpu", "int8")
    assert any("falling back to CPU" in m for m in logs)
    assert p.translate(cues("hej"), "dan", lambda a, b: None, CancelToken()) == ["HEJ"]


def test_no_cuda_and_explicit_compute_type(patch):
    patch(cuda=False, supported=("int8", "float32"))
    p = NllbCt2Provider(compute_type="float16")
    logs = []
    p.prepare(logs.append)
    assert (p.used_device, p.used_compute_type) == ("cpu", "int8")


def test_close(patch):
    patch()
    p = NllbCt2Provider()
    p.prepare(lambda m: None)
    p.close()
    assert p._translator is None


def test_pinned_default_revision():
    assert nllb_ct2.DEFAULT_MODEL in nllb_ct2.PINNED_REVISIONS


def test_ensure_model_uses_local_files_without_network(tmp_path):
    d = tmp_path / "JustFrederik__x"
    d.mkdir()
    for n in ("model.bin", "config.json", "shared_vocabulary.txt", "sentencepiece.bpe.model"):
        (d / n).write_bytes(b"x")
    model_dir, sp = nllb_ct2.ensure_model("JustFrederik/x", tmp_path, None, lambda m: None)
    assert model_dir == d and sp == Path(d / "sentencepiece.bpe.model")


def test_multi_sentence_cue_sent_as_separate_inputs(patch):
    mod, calls = patch()
    p = NllbCt2Provider(batch_size=8)
    p.prepare(lambda m: None)
    calls.clear()
    out = p.translate(cues("Jeg er Marie.\nMarie?", "Hej"), "dan", lambda a, b: None, CancelToken())
    sent = [s for _, src, _ in calls for s in src]
    assert len(sent) == 3
    assert out == ["JEG ER MARIE. MARIE?", "HEJ"]


@pytest.mark.parametrize("bad", ["../evil", "a/b/c", "relative/dir/..", "x", "a b/c", "C:/x/y", ""])
def test_invalid_model_id_rejected(tmp_path, bad):
    with pytest.raises(TranslationError):
        nllb_ct2.ensure_model(bad, tmp_path, None, lambda m: None)


def test_relative_existing_dir_rejected(tmp_path, monkeypatch):
    (tmp_path / "mdl").mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(TranslationError):
        nllb_ct2.ensure_model("mdl", tmp_path, None, lambda m: None)


def test_unpinned_custom_repo_warns(tmp_path):
    d = tmp_path / "me__x"
    d.mkdir()
    for n in ("model.bin", "config.json", "shared_vocabulary.txt", "sentencepiece.bpe.model"):
        (d / n).write_bytes(b"x")
    logs = []
    nllb_ct2.ensure_model("me/x", tmp_path, None, logs.append)
    assert any("no pinned revision" in m for m in logs)


def _fake_snapshot(monkeypatch, calls):
    import sys
    import types

    def snap(repo_id, revision, local_dir, allow_patterns):
        calls.append(revision)
        for n in ("model.bin", "config.json", "shared_vocabulary.txt", "sentencepiece.bpe.model"):
            (Path(local_dir) / n).write_bytes(b"y")

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snap)
    )


def test_revision_marker_written_and_mismatch_redownloads(tmp_path, monkeypatch):
    calls = []
    _fake_snapshot(monkeypatch, calls)
    mid = nllb_ct2.DEFAULT_MODEL
    pin = nllb_ct2.PINNED_REVISIONS[mid]
    d, _ = nllb_ct2.ensure_model(mid, tmp_path, None, lambda m: None)
    assert (d / nllb_ct2.REVISION_MARKER).read_text() == pin and calls == [pin]
    nllb_ct2.ensure_model(mid, tmp_path, None, lambda m: None)
    assert calls == [pin]  # marker matches: no re-download
    (d / nllb_ct2.REVISION_MARKER).write_text("old")
    nllb_ct2.ensure_model(mid, tmp_path, None, lambda m: None)
    assert calls == [pin, pin]
    assert (d / nllb_ct2.REVISION_MARKER).read_text() == pin


def test_missing_marker_on_complete_dir_is_written_not_redownloaded(tmp_path, monkeypatch):
    calls = []
    _fake_snapshot(monkeypatch, calls)
    mid = nllb_ct2.DEFAULT_MODEL
    d = tmp_path / mid.replace("/", "__")
    d.mkdir()
    for n in ("model.bin", "config.json", "shared_vocabulary.txt", "sentencepiece.bpe.model"):
        (d / n).write_bytes(b"x")
    nllb_ct2.ensure_model(mid, tmp_path, None, lambda m: None)
    assert calls == []
    assert (d / nllb_ct2.REVISION_MARKER).read_text() == nllb_ct2.PINNED_REVISIONS[mid]


def test_cuda_dll_dirs_ignore_sys_path_and_path_env(tmp_path, monkeypatch):
    import os
    import sys

    evil = tmp_path / "nvidia" / "x" / "bin"
    evil.mkdir(parents=True)
    (evil / "evil.dll").write_bytes(b"")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nllb_ct2, "_nvidia_roots", lambda: [])
    before = os.environ.get("PATH")
    added = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p), raising=False)
    assert nllb_ct2.add_cuda_dll_dirs() == [] and added == []
    assert os.environ.get("PATH") == before
    monkeypatch.setattr(nllb_ct2, "_nvidia_roots", lambda: [tmp_path / "nvidia"])
    got = nllb_ct2.add_cuda_dll_dirs()
    assert got == [str(evil)] and os.environ.get("PATH") == before
