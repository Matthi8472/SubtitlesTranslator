from __future__ import annotations

import json
from pathlib import Path

from subtrans.core.settings import (
    DEFAULT_NLLB_MODEL,
    AppSettings,
    load_settings,
    save_settings,
    settings_from_dict,
)


def test_defaults():
    s = AppSettings()
    assert s.engine == "nllb" and s.nllb.model_id == DEFAULT_NLLB_MODEL
    assert s.llm.base_url.endswith("/v1") and s.skip_ass_signs and not s.overwrite


def test_roundtrip(tmp_path: Path):
    p = tmp_path / "s" / "settings.json"
    s = AppSettings(engine="llm", overwrite=True, track_override=3, source_lang_override="da")
    s.nllb.beam_size = 2
    s.llm.temperature = 0.5
    save_settings(s, p)
    assert load_settings(p) == s
    assert [x.name for x in p.parent.iterdir()] == ["settings.json"]


def test_invalid_file_falls_back(tmp_path: Path):
    p = tmp_path / "settings.json"
    assert load_settings(p) == AppSettings()
    p.write_text("{not json", encoding="utf-8")
    assert load_settings(p) == AppSettings()
    p.write_text("[1,2]", encoding="utf-8")
    assert load_settings(p) == AppSettings()


def test_per_field_validation():
    s = settings_from_dict(
        {
            "engine": "bogus",
            "overwrite": "yes",
            "track_override": True,
            "recursive": True,
            "nllb": {"beam_size": "4", "batch_size": 0, "device": "cuda"},
            "llm": {"temperature": 1, "timeout": -5, "model": 7, "unknown": 1},
            "ffmpeg_dir": "C:/ff",
        }
    )
    d = AppSettings()
    assert s.engine == d.engine and s.overwrite is False and s.track_override is None
    assert s.recursive is True and s.ffmpeg_dir == "C:/ff"
    assert s.nllb.beam_size == d.nllb.beam_size and s.nllb.batch_size == 1
    assert s.nllb.device == "cuda"
    assert s.llm.temperature == 1.0 and isinstance(s.llm.temperature, float)
    assert s.llm.timeout == 5.0 and s.llm.model == ""
    json.dumps(s.__dict__, default=lambda o: o.__dict__)
