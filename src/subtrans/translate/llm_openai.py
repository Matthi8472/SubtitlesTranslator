"""OpenAI-compatible chat-completions provider (Ollama, llama-server, LM Studio...)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import urlparse

from subtrans.translate.alignment import (
    SYSTEM_PROMPT,
    build_plan,
    default_budget,
    translate_aligned,
)
from subtrans.translate.base import ProgressFn, TranslationError, TranslationProvider

if TYPE_CHECKING:
    from subtrans.core.cancel import CancelToken
    from subtrans.core.models import Cue

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise urllib.error.HTTPError(
            req.full_url, code, f"redirect refused ({newurl})", headers, fp
        )


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def check_base_url(base_url: str) -> None:
    try:
        parsed = urlparse(base_url)
    except ValueError as exc:
        raise TranslationError(f"invalid LLM base URL: {exc}") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise TranslationError("LLM base URL must be an http:// or https:// URL")


def _http_json(
    method: str,
    url: str,
    api_key: str,
    timeout: float,
    body: dict[str, Any] | None = None,
    opener: urllib.request.OpenerDirector | None = None,
) -> Any:
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with (opener or _opener()).open(req, timeout=timeout) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise TranslationError("LLM response exceeds the 4 MB limit")
    return json.loads(raw.decode("utf-8", errors="replace"))


def list_models(
    base_url: str, api_key: str = "", timeout: float = 5.0, opener: Any = None
) -> list[str]:
    """Model ids from GET {base_url}/models (embedding models filtered out)."""
    check_base_url(base_url)
    url = base_url.rstrip("/") + "/models"
    data = _http_json("GET", url, api_key, timeout, opener=opener)
    items = data.get("data", []) if isinstance(data, dict) else data
    names = [m["id"] for m in items if isinstance(m, dict) and isinstance(m.get("id"), str)]
    return sorted(n for n in names if "embed" not in n.lower())


class LlmOpenAIProvider(TranslationProvider):
    name: ClassVar[str] = "llm"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = "",
        api_key: str = "",
        batch_size: int = 25,
        context: int = 4,
        temperature: float = 0.2,
        timeout: float = 120.0,
        max_tokens: int = 4096,
        opener: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model
        self.api_key = api_key
        self.batch_size = max(1, int(batch_size))
        self.context = max(0, int(context))
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._opener = opener
        self._sleep = sleep
        self._json_mode = True
        self._cancel: CancelToken | None = None
        self._log: Callable[[str], None] = lambda m: None

    # ------------------------------------------------------------------ setup
    def prepare(self, log: Callable[[str], None]) -> None:
        self._log = log
        check_base_url(self.base_url)
        host = urlparse(self.base_url).hostname or ""
        if host.lower() not in _LOOPBACK:
            log(
                f"warning: LLM endpoint {host} is not local - subtitle text will leave this machine"
            )
        try:
            names = list_models(self.base_url, self.api_key, min(self.timeout, 15.0), self._opener)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise TranslationError(
                f"cannot reach the LLM server at {self.base_url} ({exc}). "
                "Start it (Ollama: run `ollama serve`) or fix the URL in settings."
            ) from exc
        if not self.model:
            raise TranslationError(
                "no LLM model selected - pick one in settings"
                + (f" (available: {', '.join(names)})" if names else " (server lists no models)")
            )
        if names and self.model not in names and f"{self.model}:latest" not in names:
            raise TranslationError(
                f"model '{self.model}' not found on the server (available: {', '.join(names)}). "
                f"For Ollama: `ollama pull {self.model}`"
            )
        log(f"LLM endpoint OK, model {self.model}")

    # ------------------------------------------------------------------ HTTP call
    def _build_body(self, payload: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
            "options": {"num_ctx": 8192},
        }
        if self._json_mode:
            body["response_format"] = {"type": "json_object"}
        return body

    def call(self, payload: dict[str, Any]) -> str:
        url = self.base_url + "/chat/completions"
        last: Exception | None = None
        for attempt in range(2):
            if self._cancel is not None:
                self._cancel.raise_if_cancelled()
            try:
                data = _http_json(
                    "POST", url, self.api_key, self.timeout, self._build_body(payload), self._opener
                )
                return str(data["choices"][0]["message"]["content"] or "")
            except urllib.error.HTTPError as exc:
                detail = (
                    exc.read().decode("utf-8", errors="replace")[:300]
                    if hasattr(exc, "read")
                    else ""
                )
                if exc.code in (400, 422) and self._json_mode and "response_format" in detail:
                    self._json_mode = False
                    self._log("server rejected response_format; continuing without it")
                    last = exc
                    continue
                if exc.code in (400, 401, 403, 404):
                    raise TranslationError(f"LLM request failed: HTTP {exc.code} {detail}") from exc
                last = exc
            except (
                urllib.error.URLError,
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                last = exc
            if attempt == 0:
                self._backoff(1.5)
        raise TranslationError(f"LLM request failed after retry: {last}") from last

    def _backoff(self, seconds: float) -> None:
        step = 0.1
        waited = 0.0
        while waited < seconds:
            if self._cancel is not None:
                self._cancel.raise_if_cancelled()
            self._sleep(step)
            waited += step

    # ------------------------------------------------------------------ translate
    def translate(
        self,
        cues: Sequence[Cue],
        source_lang: str | None,
        progress: ProgressFn,
        cancel: CancelToken,
    ) -> list[str]:
        self._cancel = cancel
        plan = build_plan(cues)
        n_cues = len(cues)
        progress(plan.cues_done(0), n_cues)
        out = translate_aligned(
            plan.texts,
            self.call,
            self.batch_size,
            self.context,
            cancel,
            default_budget(len(plan.texts), self.batch_size),
            self._log,
            source_language=source_lang,
            progress=lambda d, _t: progress(plan.cues_done(d), n_cues),
        )
        progress(n_cues, n_cues)
        return plan.assemble(out)
