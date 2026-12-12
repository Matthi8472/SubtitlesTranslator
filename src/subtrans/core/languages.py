"""Language tag normalisation and NLLB-200 code mapping."""

from __future__ import annotations

import re

# (iso639-1, [iso639-2 codes], english name, NLLB code)
_LANGS: list[tuple[str, tuple[str, ...], str, str]] = [
    ("af", ("afr",), "afrikaans", "afr_Latn"),
    ("sq", ("sqi", "alb"), "albanian", "als_Latn"),
    ("ar", ("ara",), "arabic", "arb_Arab"),
    ("hy", ("hye", "arm"), "armenian", "hye_Armn"),
    ("az", ("aze",), "azerbaijani", "azj_Latn"),
    ("eu", ("eus", "baq"), "basque", "eus_Latn"),
    ("be", ("bel",), "belarusian", "bel_Cyrl"),
    ("bn", ("ben",), "bengali", "ben_Beng"),
    ("bs", ("bos",), "bosnian", "bos_Latn"),
    ("bg", ("bul",), "bulgarian", "bul_Cyrl"),
    ("ca", ("cat",), "catalan", "cat_Latn"),
    ("zh", ("zho", "chi"), "chinese", "zho_Hans"),
    ("hr", ("hrv",), "croatian", "hrv_Latn"),
    ("cs", ("ces", "cze"), "czech", "ces_Latn"),
    ("da", ("dan",), "danish", "dan_Latn"),
    ("nl", ("nld", "dut"), "dutch", "nld_Latn"),
    ("en", ("eng",), "english", "eng_Latn"),
    ("et", ("est",), "estonian", "est_Latn"),
    ("fi", ("fin",), "finnish", "fin_Latn"),
    ("fr", ("fra", "fre"), "french", "fra_Latn"),
    ("gl", ("glg",), "galician", "glg_Latn"),
    ("ka", ("kat", "geo"), "georgian", "kat_Geor"),
    ("de", ("deu", "ger"), "german", "deu_Latn"),
    ("el", ("ell", "gre"), "greek", "ell_Grek"),
    ("gu", ("guj",), "gujarati", "guj_Gujr"),
    ("he", ("heb",), "hebrew", "heb_Hebr"),
    ("hi", ("hin",), "hindi", "hin_Deva"),
    ("hu", ("hun",), "hungarian", "hun_Latn"),
    ("is", ("isl", "ice"), "icelandic", "isl_Latn"),
    ("id", ("ind",), "indonesian", "ind_Latn"),
    ("ga", ("gle",), "irish", "gle_Latn"),
    ("it", ("ita",), "italian", "ita_Latn"),
    ("ja", ("jpn",), "japanese", "jpn_Jpan"),
    ("kn", ("kan",), "kannada", "kan_Knda"),
    ("kk", ("kaz",), "kazakh", "kaz_Cyrl"),
    ("ko", ("kor",), "korean", "kor_Hang"),
    ("lv", ("lav",), "latvian", "lvs_Latn"),
    ("lt", ("lit",), "lithuanian", "lit_Latn"),
    ("mk", ("mkd", "mac"), "macedonian", "mkd_Cyrl"),
    ("ms", ("msa", "may"), "malay", "zsm_Latn"),
    ("ml", ("mal",), "malayalam", "mal_Mlym"),
    ("mt", ("mlt",), "maltese", "mlt_Latn"),
    ("mr", ("mar",), "marathi", "mar_Deva"),
    ("mn", ("mon",), "mongolian", "khk_Cyrl"),
    ("ne", ("nep",), "nepali", "npi_Deva"),
    ("nb", ("nob",), "norwegian bokmal", "nob_Latn"),
    ("nn", ("nno",), "norwegian nynorsk", "nno_Latn"),
    ("fa", ("fas", "per"), "persian", "pes_Arab"),
    ("pl", ("pol",), "polish", "pol_Latn"),
    ("pt", ("por",), "portuguese", "por_Latn"),
    ("pa", ("pan",), "punjabi", "pan_Guru"),
    ("ro", ("ron", "rum"), "romanian", "ron_Latn"),
    ("ru", ("rus",), "russian", "rus_Cyrl"),
    ("sr", ("srp",), "serbian", "srp_Cyrl"),
    ("sk", ("slk", "slo"), "slovak", "slk_Latn"),
    ("sl", ("slv",), "slovenian", "slv_Latn"),
    ("es", ("spa",), "spanish", "spa_Latn"),
    ("sw", ("swa",), "swahili", "swh_Latn"),
    ("sv", ("swe",), "swedish", "swe_Latn"),
    ("tl", ("fil", "tgl"), "filipino", "tgl_Latn"),
    ("ta", ("tam",), "tamil", "tam_Taml"),
    ("te", ("tel",), "telugu", "tel_Telu"),
    ("th", ("tha",), "thai", "tha_Thai"),
    ("tr", ("tur",), "turkish", "tur_Latn"),
    ("uk", ("ukr",), "ukrainian", "ukr_Cyrl"),
    ("ur", ("urd",), "urdu", "urd_Arab"),
    ("uz", ("uzb",), "uzbek", "uzn_Latn"),
    ("vi", ("vie",), "vietnamese", "vie_Latn"),
    ("cy", ("cym", "wel"), "welsh", "cym_Latn"),
]

_TABLE: dict[str, str] = {}
for _c1, _c2s, _name, _nllb in _LANGS:
    for _k in (_c1, *_c2s, _name):
        _TABLE[_k] = _nllb
_TABLE.update({"no": "nob_Latn", "nor": "nob_Latn", "norwegian": "nob_Latn", "tgl": "tgl_Latn"})

_UNKNOWN = {"", "und", "mis", "mul", "zxx", "unknown", "undetermined"}
_NLLB_RE = re.compile(r"^[a-z]{3}_[A-Z][a-z]{3}$")
ENGLISH_KEYS = frozenset({"en", "eng", "english"})


def normalize(tag: str | None) -> str:
    """Lowercase a raw tag and drop region suffixes ('da-DK' -> 'da')."""
    if not tag:
        return ""
    raw = tag.strip()
    if _NLLB_RE.match(raw):
        return raw
    t = raw.lower()
    return t if t in _TABLE else re.split(r"[-_]", t, maxsplit=1)[0]


def is_unknown(tag: str | None) -> bool:
    return normalize(tag) in _UNKNOWN


def is_english(tag: str | None) -> bool:
    n = normalize(tag)
    return n in ENGLISH_KEYS or n == "eng_Latn"


def nllb_code(tag: str | None) -> str | None:
    """Map a language tag/name to an NLLB-200 code, or None when unknown."""
    n = normalize(tag)
    if _NLLB_RE.match(n):
        return n
    return _TABLE.get(n)
