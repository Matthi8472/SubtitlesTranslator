"""Persistent application settings (JSON, validated per field)."""

from __future__ import annotations

import json
import math
import os
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

DEFAULT_NLLB_MODEL = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
APP_DIR_NAME = "SubtitlesTranslator"


@dataclass
class NllbSettings:
    model_id: str = DEFAULT_NLLB_MODEL
    device: str = "auto"  # auto | cuda | cpu
    compute_type: str = "auto"  # auto | int8 | float16 | float32
    beam_size: int = 4
    batch_size: int = 32


@dataclass
class LlmSettings:
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = ""
    api_key: str = ""
    batch_size: int = 25
    context: int = 4
    temperature: float = 0.2
    timeout: float = 120.0
    max_tokens: int = 4096


@dataclass
class AppSettings:
    engine: str = "nllb"  # nllb | llm
    nllb: NllbSettings = field(default_factory=NllbSettings)
    llm: LlmSettings = field(default_factory=LlmSettings)
    source_lang_override: str | None = None
    track_override: int | None = None
    recursive: bool = False
    overwrite: bool = False
    skip_ass_signs: bool = True
    ffmpeg_dir: str = ""
    models_dir: str = ""


_RANGES: dict[str, tuple[float, float]] = {
    "beam_size": (1, 10),
    "batch_size": (1, 256),
    "context": (0, 20),
    "temperature": (0.0, 2.0),
    "timeout": (5.0, 1800.0),
    "max_tokens": (256, 32768),
}
_CHOICES = {
    "engine": {"nllb", "llm"},
    "device": {"auto", "cuda", "cpu"},
    "compute_type": {"auto", "int8", "int8_float16", "float16", "float32"},
}


def _type_ok(hint: Any, value: Any) -> bool:
    allowed = typing.get_args(hint) or (hint,)
    if value is None:
        return type(None) in allowed
    for t in allowed:
        if t is bool and isinstance(value, bool):
            return True
        if t is int and isinstance(value, int) and not isinstance(value, bool):
            return True
        if t is float and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t is str and isinstance(value, str):
            return True
    return False


def _build(cls: type, data: Any) -> Any:
    obj = cls()
    if not isinstance(data, dict):
        return obj
    hints = typing.get_type_hints(cls)
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        current = getattr(obj, f.name)
        if is_dataclass(current):
            setattr(obj, f.name, _build(type(current), value))
            continue
        if not _type_ok(hints[f.name], value):
            continue
        if f.name in _CHOICES and value not in _CHOICES[f.name]:
            continue
        if f.name in _RANGES and isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                continue
            lo, hi = _RANGES[f.name]
            value = type(current)(min(max(value, lo), hi))
        if isinstance(current, float) and isinstance(value, int):
            value = float(value)
        setattr(obj, f.name, value)
    return obj


def settings_from_dict(data: Any) -> AppSettings:
    return _build(AppSettings, data)


def settings_path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / APP_DIR_NAME / "settings.json"


def default_models_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_DIR_NAME / "models"


def resolve_models_dir(settings: AppSettings) -> Path:
    return Path(settings.models_dir) if settings.models_dir else default_models_dir()


def load_settings(path: Path | None = None) -> AppSettings:
    p = path or settings_path()
    try:
        return settings_from_dict(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return AppSettings()


def save_settings(settings: AppSettings, path: Path | None = None) -> None:
    p = path or settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
