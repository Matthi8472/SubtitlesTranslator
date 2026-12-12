"""NLLB-200 via CTranslate2 (offline after a one-time model download)."""

from __future__ import annotations

import gc
import importlib.util
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from subtrans.core.languages import nllb_code
from subtrans.translate.alignment import build_plan, capitalize_like
from subtrans.translate.base import ProgressFn, TranslationError, TranslationProvider

if TYPE_CHECKING:
    from subtrans.core.cancel import CancelToken
    from subtrans.core.models import Cue

DEFAULT_MODEL = "JustFrederik/nllb-200-distilled-600M-ct2-int8"

# Verified on the HF Hub: each repo holds model.bin, shared_vocabulary.txt, sentencepiece.bpe.model.
PINNED_REVISIONS: dict[str, str] = {
    "JustFrederik/nllb-200-distilled-600M-ct2-int8": "302d78f00e6fdb50a1064059df7c392b735e9d05",
    "JustFrederik/nllb-200-distilled-1.3B-ct2-int8": "30c36268408177b0fce2bfcfa205d877accd327d",
}

TARGET_LANG = "eng_Latn"
_REPO_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
REVISION_MARKER = ".subtrans_revision"
_LANG_TOKEN = re.compile(r"^[a-z]{3}_[A-Z][a-z]{3}$")
_DOWNLOAD_PATTERNS = [
    "config.json",
    "model.bin",
    "shared_vocabulary.*",
    "sentencepiece.bpe.model",
    "*.model",
]


def _nvidia_roots() -> list[Path]:
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "nvidia")
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        roots.extend(Path(loc) for loc in spec.submodule_search_locations)
    return roots


def add_cuda_dll_dirs() -> list[str]:
    """Make pip-installed nvidia-* DLLs (cublas/cudnn) loadable before importing ctranslate2."""
    added: list[str] = []
    if sys.platform != "win32":
        return added
    for root in _nvidia_roots():
        try:
            candidates = [d / "bin" for d in root.iterdir() if d.is_dir()] if root.is_dir() else []
        except OSError:
            continue
        for d in candidates:
            if d.is_dir() and any(d.glob("*.dll")) and str(d) not in added:
                try:
                    os.add_dll_directory(str(d))
                    added.append(str(d))
                except OSError:
                    continue
                _preload(d)
    return added


def _preload(d: Path) -> None:
    """ctranslate2 loads cublas/cudnn by bare name (ignores add_dll_directory);
    loading them by absolute path first makes that lookup hit the loaded module."""
    import ctypes

    for pattern in ("cublasLt64_*.dll", "cublas64_*.dll", "cudnn*64_*.dll"):
        for dll in sorted(d.glob(pattern)):
            try:
                ctypes.WinDLL(str(dll))
            except OSError:
                pass  # optional; a real load failure surfaces in ctranslate2 and falls back to CPU


def _import_ct2() -> Any:
    add_cuda_dll_dirs()
    import ctranslate2

    return ctranslate2


def _load_sentencepiece(path: Path) -> Any:
    import sentencepiece as spm

    return spm.SentencePieceProcessor(model_file=str(path))


def default_models_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "SubtitlesTranslator" / "models"


def _model_files_present(d: Path) -> tuple[bool, Path | None]:
    if not (d / "model.bin").is_file() or not (d / "config.json").is_file():
        return False, None
    if not any(
        (d / n).is_file() for n in ("shared_vocabulary.txt", "shared_vocabulary.json")
    ) and not (any(d.glob("source_vocabulary.*")) and any(d.glob("target_vocabulary.*"))):
        return False, None
    sp = d / "sentencepiece.bpe.model"
    if not sp.is_file():
        found = sorted(d.glob("*.model"))
        if not found:
            return False, None
        sp = found[0]
    return True, sp


def ensure_model(
    model_id: str, models_dir: Path, revision: str | None, log: Callable[[str], None]
) -> tuple[Path, Path]:
    """Return (model_dir, sentencepiece_path); downloads on first use."""
    local = Path(model_id)
    if _REPO_ID.match(model_id):
        local_dir = None
    elif local.is_absolute() and local.is_dir():
        local_dir = local
    else:
        raise TranslationError(
            f"invalid NLLB model {model_id!r}: use a Hugging Face repo id 'owner/name' "
            "or an absolute path to an existing model folder"
        )
    if local_dir is not None:
        ok, sp = _model_files_present(local_dir)
        if not ok or sp is None:
            raise TranslationError(
                f"{local_dir} is not a CTranslate2 NLLB model folder "
                "(model.bin/sentencepiece missing)"
            )
        return local_dir, sp
    rev = revision or PINNED_REVISIONS.get(model_id)
    if rev is None:
        log(f"warning: model {model_id} has no pinned revision (unverified latest)")
    target = Path(models_dir) / model_id.replace("/", "__")
    marker = target / REVISION_MARKER
    ok, sp = _model_files_present(target)
    if ok and sp is not None:
        if rev is None:
            return target, sp
        try:
            have = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
        except OSError:
            have = None
        if have is None:
            try:
                marker.write_text(rev, encoding="utf-8")
            except OSError as exc:
                log(f"could not write revision marker: {exc}")
            return target, sp
        if have == rev:
            return target, sp
        log(f"model {model_id} revision {have[:12]} != pinned {rev[:12]}; re-downloading")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise TranslationError("huggingface_hub is not installed") from exc
    log(f"downloading model {model_id} (one-time) to {target} ...")
    target.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=model_id,
            revision=rev,
            local_dir=str(target),
            allow_patterns=_DOWNLOAD_PATTERNS,
        )
    except Exception as exc:
        raise TranslationError(
            f"could not download NLLB model '{model_id}': {exc}. Check the internet connection "
            f"(needed once), or place the converted model folder at {target}"
        ) from exc
    ok, sp = _model_files_present(target)
    if not ok or sp is None:
        raise TranslationError(
            f"model {model_id!r} lacks model files after download; "
            "pick a pre-converted CTranslate2 NLLB repo"
        )
    if rev is not None:
        try:
            marker.write_text(rev, encoding="utf-8")
        except OSError as exc:
            log(f"could not write revision marker: {exc}")
    return target, sp


class NllbCt2Provider(TranslationProvider):
    name: ClassVar[str] = "nllb"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        models_dir: str | Path | None = None,
        device: str = "auto",
        compute_type: str = "auto",
        beam_size: int = 4,
        batch_size: int = 32,
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id or DEFAULT_MODEL
        self.models_dir = Path(models_dir) if models_dir else default_models_dir()
        self.device = device or "auto"
        self.compute_type = compute_type or "auto"
        self.beam_size = max(1, int(beam_size))
        self.batch_size = max(1, int(batch_size))
        self.revision = revision
        self.used_device: str | None = None
        self.used_compute_type: str | None = None
        self._ct2: Any = None
        self._translator: Any = None
        self._sp: Any = None
        self._model_dir: Path | None = None

    # ------------------------------------------------------------------ setup
    def _pick_compute_type(self, device: str, log: Callable[[str], None]) -> str:
        ct2 = self._ct2
        try:
            supported = set(ct2.get_supported_compute_types(device))
        except Exception:  # pragma: no cover
            supported = set()
        wanted = self.compute_type
        if wanted == "auto":
            prefs = (
                ["int8_float16", "float16", "int8", "float32"]
                if device == "cuda"
                else ["int8", "float32"]
            )
        else:
            prefs = (
                [wanted, "int8_float16", "float16", "int8", "float32"]
                if device == "cuda"
                else [wanted, "int8", "float32"]
            )
        for cand in prefs:
            if not supported or cand in supported:
                if cand != wanted and wanted != "auto":
                    log(f"compute type {wanted} unsupported on {device}; using {cand}")
                return cand
        return "float32"

    def _build(self, device: str, log: Callable[[str], None]) -> None:
        assert self._model_dir is not None
        ctype = self._pick_compute_type(device, log)
        kwargs: dict[str, Any] = {"device": device, "compute_type": ctype}
        if device == "cpu":
            kwargs["inter_threads"] = 1
        self._translator = self._ct2.Translator(str(self._model_dir), **kwargs)
        self.used_device, self.used_compute_type = device, ctype

    def _warm_up(self) -> None:
        self._translate_tokens(["Hej"], "dan_Latn")

    def prepare(self, log: Callable[[str], None]) -> None:
        try:
            self._ct2 = _import_ct2()
        except ImportError as exc:
            raise TranslationError(f"ctranslate2 could not be loaded: {exc}") from exc
        self._model_dir, sp_path = ensure_model(self.model_id, self.models_dir, self.revision, log)
        self._sp = _load_sentencepiece(sp_path)
        dev = self.device
        if dev == "auto":
            try:
                dev = "cuda" if self._ct2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                dev = "cpu"
        if dev == "cuda":
            try:
                self._build("cuda", log)
                self._warm_up()
            except Exception as exc:  # CUDA init / DLL / OOM problems -> CPU
                log(f"CUDA unavailable ({exc}); falling back to CPU")
                self._drop_translator()
                dev = "cpu"
        if dev != "cuda":
            try:
                self._build("cpu", log)
                self._warm_up()
            except Exception as exc:
                raise TranslationError(f"could not load NLLB model on CPU: {exc}") from exc
        log(f"NLLB ready on {self.used_device} ({self.used_compute_type})")

    def _drop_translator(self) -> None:
        self._translator = None
        gc.collect()

    # ------------------------------------------------------------------ translate
    def _translate_tokens(self, texts: Sequence[str], src_code: str) -> list[str]:
        sp = self._sp
        src = [[src_code, *sp.encode(t, out_type=str), "</s>"] for t in texts]
        max_len = min(256, 2 * max(len(s) for s in src) + 16)
        results = self._translator.translate_batch(
            src,
            target_prefix=[[TARGET_LANG]] * len(src),
            beam_size=self.beam_size,
            max_batch_size=self.batch_size,
            batch_type="examples",
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            max_decoding_length=max_len,
        )
        out = []
        for r in results:
            toks = [t for t in r.hypotheses[0][1:] if t != "</s>" and not _LANG_TOKEN.match(t)]
            out.append(sp.decode(toks).strip())
        return out

    def translate(
        self,
        cues: Sequence[Cue],
        source_lang: str | None,
        progress: ProgressFn,
        cancel: CancelToken,
    ) -> list[str]:
        src_code = nllb_code(source_lang)
        if src_code is None:
            raise TranslationError(
                "source language unknown for NLLB - set 'Source language' in the settings"
                + (f" (unsupported tag: {source_lang!r})" if source_lang else "")
            )
        if self._translator is None:
            raise TranslationError("NLLB provider not prepared")
        plan = build_plan(cues, sentence_split=True)
        n_cues = len(cues)
        texts = plan.texts
        # longest first within the whole job reduces padding; positions restored afterwards
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        translated: list[str] = [""] * len(texts)
        done = 0
        progress(plan.cues_done(0), n_cues)
        for s in range(0, len(order), self.batch_size):
            cancel.raise_if_cancelled()
            idx = order[s : s + self.batch_size]
            outs = self._translate_tokens([texts[i] for i in idx], src_code)
            for i, o in zip(idx, outs, strict=True):
                translated[i] = capitalize_like(texts[i], o) if o else texts[i]
            done += len(idx)
            progress(plan.cues_done(done), n_cues)
        cancel.raise_if_cancelled()
        progress(n_cues, n_cues)
        return plan.assemble(translated)

    def close(self) -> None:
        self._drop_translator()
        self._sp = None
