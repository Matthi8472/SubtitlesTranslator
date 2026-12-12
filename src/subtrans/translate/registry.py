"""Engine registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from subtrans.translate.base import TranslationError, TranslationProvider

if TYPE_CHECKING:
    from subtrans.core.settings import AppSettings

ENGINES: dict[str, str] = {
    "nllb": "NLLB-200 (CTranslate2, fast)",
    "llm": "Local LLM (OpenAI-compatible)",
}


def create_provider(settings: AppSettings) -> TranslationProvider:
    if settings.engine == "nllb":
        from subtrans.core.settings import resolve_models_dir
        from subtrans.translate.nllb_ct2 import NllbCt2Provider

        n = settings.nllb
        return NllbCt2Provider(
            model_id=n.model_id,
            models_dir=resolve_models_dir(settings),
            device=n.device,
            compute_type=n.compute_type,
            beam_size=n.beam_size,
            batch_size=n.batch_size,
        )
    if settings.engine == "llm":
        from subtrans.translate.llm_openai import LlmOpenAIProvider

        m = settings.llm
        return LlmOpenAIProvider(
            base_url=m.base_url,
            model=m.model,
            api_key=m.api_key,
            batch_size=m.batch_size,
            context=m.context,
            temperature=m.temperature,
            timeout=m.timeout,
            max_tokens=m.max_tokens,
        )
    raise TranslationError(f"unknown translation engine: {settings.engine!r}")


def list_llm_models(base_url: str, api_key: str = "", timeout: float = 5.0) -> list[str]:
    """Model ids offered by an OpenAI-compatible server (for the GUI); [] on any failure."""
    from subtrans.translate.llm_openai import check_base_url, list_models

    try:
        check_base_url(base_url)
        return list_models(base_url, api_key, timeout)
    except Exception:
        return []
