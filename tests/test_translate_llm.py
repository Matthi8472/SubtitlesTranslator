import io
import json
import urllib.error

import pytest

from subtrans.core.cancel import CancelledError, CancelToken
from subtrans.core.models import Cue
from subtrans.core.settings import AppSettings
from subtrans.translate.base import TranslationError
from subtrans.translate.llm_openai import LlmOpenAIProvider
from subtrans.translate.registry import ENGINES, create_provider, list_llm_models


class Resp:
    def __init__(self, obj):
        self._b = json.dumps(obj).encode()

    def read(self, n=-1):
        return self._b if n < 0 else self._b[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, models=("gemma:latest", "nomic-embed-text"), chat=None):
        self.models = list(models)
        self.chat = chat
        self.requests = []

    def open(self, req, timeout=None):
        url = req.full_url
        body = json.loads(req.data) if req.data else None
        self.requests.append((req.get_method(), url, body, dict(req.header_items())))
        if url.endswith("/models"):
            return Resp({"data": [{"id": m} for m in self.models]})
        result = self.chat(body, len(self.requests))
        if isinstance(result, Exception):
            raise result
        return Resp({"choices": [{"message": {"content": result}}]})


def good_chat(body, n):
    user = json.loads(body["messages"][1]["content"])
    return json.dumps(
        {"translations": [{"id": t["id"], "text": "EN " + t["text"]} for t in user["translate"]]}
    )


def cues(*texts):
    return [Cue(i, i, i + 1, t) for i, t in enumerate(texts)]


def make(opener, **kw):
    return LlmOpenAIProvider(model="gemma", opener=opener, sleep=lambda s: None, **kw)


def test_prepare_ok_and_request_shape():
    op = FakeOpener(chat=good_chat)
    p = make(op, api_key="SECRET", batch_size=2, context=1)
    logs = []
    p.prepare(logs.append)
    assert not any("SECRET" in m for m in logs)
    out = p.translate(
        cues("hej", "[musik]", "farvel", "ja"), "da", lambda a, b: None, CancelToken()
    )
    assert out == ["EN hej", "[musik]", "EN farvel", "EN ja"]
    chats = [r for r in op.requests if r[1].endswith("/chat/completions")]
    assert len(chats) == 2
    body = chats[0][2]
    assert body["response_format"] == {"type": "json_object"}
    assert body["options"] == {"num_ctx": 8192} and body["max_tokens"] == 4096
    user = json.loads(body["messages"][1]["content"])
    assert user["source_language"] == "da" and user["translate"][0] == {"id": 1, "text": "hej"}
    assert user["context_after"] == ["ja"] or user["context_after"] == ["farvel"]
    assert chats[0][3]["Authorization"] == "Bearer SECRET"
    sent = [
        t["text"] for c in chats for t in json.loads(c[2]["messages"][1]["content"])["translate"]
    ]
    assert "[musik]" not in sent


def test_prepare_unreachable_actionable():
    class Down:
        def open(self, req, timeout=None):
            raise urllib.error.URLError("refused")

    with pytest.raises(TranslationError, match="ollama serve"):
        make(Down()).prepare(lambda m: None)


def test_prepare_model_checks():
    op = FakeOpener()
    with pytest.raises(TranslationError, match="no LLM model selected"):
        LlmOpenAIProvider(model="", opener=op).prepare(lambda m: None)
    with pytest.raises(TranslationError, match="not found"):
        LlmOpenAIProvider(model="zzz", opener=op).prepare(lambda m: None)
    LlmOpenAIProvider(model="gemma", opener=op).prepare(lambda m: None)  # :latest tolerated


def test_non_loopback_warning():
    logs = []
    LlmOpenAIProvider(base_url="http://example.com/v1", model="gemma", opener=FakeOpener()).prepare(
        logs.append
    )
    assert any("not local" in m for m in logs)


def test_transport_error_retry_once_then_ok():
    state = {"n": 0}

    def chat(body, n):
        state["n"] += 1
        if state["n"] == 1:
            return urllib.error.URLError("reset")
        return good_chat(body, n)

    p = make(FakeOpener(chat=chat))
    assert p.translate(cues("a"), "da", lambda a, b: None, CancelToken()) == ["EN a"]


def test_transport_error_twice_raises():
    p = make(FakeOpener(chat=lambda b, n: urllib.error.URLError("down")))
    with pytest.raises(TranslationError, match="after retry"):
        p.translate(cues("a"), "da", lambda a, b: None, CancelToken())


def test_http_404_raises_with_detail():
    err = urllib.error.HTTPError("u", 404, "nf", {}, io.BytesIO(b"model missing"))
    p = make(FakeOpener(chat=lambda b, n: err))
    with pytest.raises(TranslationError, match="404"):
        p.translate(cues("a"), None, lambda a, b: None, CancelToken())


def test_misaligned_then_recovers_via_split():
    def chat(body, n):
        user = json.loads(body["messages"][1]["content"])
        if len(user["translate"]) > 1:
            return "<think>..</think>I cannot"
        return good_chat(body, n)

    p = make(FakeOpener(chat=chat), batch_size=4)
    logs = []
    p.prepare(logs.append)
    out = p.translate(cues("a", "b", "c"), "da", lambda a, b: None, CancelToken())
    assert out == ["EN a", "EN b", "EN c"]
    assert any("splitting" in m for m in logs)


def test_cancel_before_call():
    tok = CancelToken()
    tok.cancel()
    op = FakeOpener(chat=good_chat)
    with pytest.raises(CancelledError):
        make(op).translate(cues("a"), "da", lambda a, b: None, tok)
    assert not [r for r in op.requests if "chat" in r[1]]


def test_registry():
    assert set(ENGINES) == {"nllb", "llm"}
    s = AppSettings()
    assert create_provider(s).name == "nllb"
    s.engine = "llm"
    assert create_provider(s).name == "llm"
    s.engine = "x"
    with pytest.raises(TranslationError):
        create_provider(s)


def test_list_llm_models_filters_embed_and_swallows_errors():
    import subtrans.translate.llm_openai as mod

    orig = mod._opener
    mod._opener = lambda: FakeOpener(models=["b", "a", "bge-embed-x"])
    try:
        assert list_llm_models("http://x/v1") == ["a", "b"]
    finally:
        mod._opener = orig
    assert list_llm_models("http://127.0.0.1:1/v1", timeout=0.5) == []


def test_base_url_scheme_required():
    with pytest.raises(TranslationError, match="http"):
        LlmOpenAIProvider(base_url="file:///etc/passwd", model="m", opener=FakeOpener()).prepare(
            lambda m: None
        )
    assert list_llm_models("ftp://x/v1") == []
    assert list_llm_models("javascript:alert(1)") == []


def test_opener_no_proxy_and_refuses_redirect(monkeypatch):
    from urllib.request import HTTPRedirectHandler, ProxyHandler, Request

    from subtrans.translate import llm_openai

    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    op = llm_openai._opener()
    assert not any(isinstance(h, ProxyHandler) for h in op.handlers)
    redirects = [h for h in op.handlers if isinstance(h, HTTPRedirectHandler)]
    assert len(redirects) == 1
    with pytest.raises(urllib.error.HTTPError):
        redirects[0].redirect_request(
            Request("http://127.0.0.1/a"), io.BytesIO(b""), 302, "Found", {}, "http://evil/x"
        )


def test_response_size_cap():
    from subtrans.translate import llm_openai

    class Big:
        def open(self, req, timeout=None):
            r = Resp({})
            r._b = b" " * (llm_openai.MAX_RESPONSE_BYTES + 5)
            return r

    with pytest.raises(TranslationError, match="4 MB"):
        llm_openai._http_json("GET", "http://127.0.0.1/x", "", 1.0, opener=Big())


def test_backoff_is_cancel_aware():
    tok = CancelToken()
    slept = []

    def sleep(s):
        slept.append(s)
        tok.cancel()

    p = LlmOpenAIProvider(
        model="m",
        opener=FakeOpener(chat=lambda b, n: urllib.error.URLError("down")),
        sleep=sleep,
    )
    with pytest.raises(CancelledError):
        p.translate(cues("a"), "da", lambda a, b: None, tok)
    assert len(slept) == 1 and slept[0] <= 0.1
