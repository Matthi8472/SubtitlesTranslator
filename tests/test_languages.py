from __future__ import annotations

import pytest

from subtrans.core.languages import is_english, is_unknown, nllb_code


@pytest.mark.parametrize(
    ("tag", "code"),
    [
        ("dan", "dan_Latn"), ("da", "dan_Latn"), ("Danish", "dan_Latn"), ("DA-dk", "dan_Latn"),
        ("nor", "nob_Latn"), ("nb", "nob_Latn"), ("no", "nob_Latn"),
        ("zho", "zho_Hans"), ("chi", "zho_Hans"), ("ara", "arb_Arab"),
        ("per", "pes_Arab"), ("fas", "pes_Arab"), ("srp", "srp_Cyrl"),
        ("hrv", "hrv_Latn"), ("bos", "bos_Latn"), ("ger", "deu_Latn"), ("fre", "fra_Latn"),
        ("dan_Latn", "dan_Latn"),
    ],
)  # fmt: skip
def test_nllb_codes(tag, code):
    assert nllb_code(tag) == code


def test_unknown_and_english():
    assert nllb_code("xyz") is None and nllb_code(None) is None
    assert is_unknown(None) and is_unknown("und") and is_unknown("UND") and not is_unknown("dan")
    assert is_english("eng") and is_english("EN") and is_english("en-US") and not is_english("dan")
