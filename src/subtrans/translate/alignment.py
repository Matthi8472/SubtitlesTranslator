"""Pure alignment logic shared by providers: untranslatable detection, dialogue
segments, chunking with context, payload building, response parsing/validation and a
split-retry driver. No network, no model code."""

from __future__ import annotations

import bisect
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from subtrans.translate.base import TranslationError

if TYPE_CHECKING:
    from subtrans.core.cancel import CancelToken
    from subtrans.core.models import Cue

# ---------------------------------------------------------------- untranslatable / segments

_BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}|<[^>]*>")
_DASH_LINE = re.compile(r"^\s*[-–—]\s*")


def is_untranslatable(text: str) -> bool:
    """True for empty, music-only, bracketed-SDH-only or punctuation-only text."""
    stripped = _BRACKETED.sub(" ", text)
    return not any(ch.isalnum() for ch in stripped)


def is_dialogue(text: str) -> bool:
    return any(_DASH_LINE.match(line) for line in text.split("\n"))


def split_segments(text: str) -> list[str]:
    """Split a cue into translation segments.

    Dialogue cues (a line starts with a dash) yield one segment per dashed speaker turn,
    dashes removed; other cues yield a single segment with lines joined by a space.
    """
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return [""]
    if not is_dialogue(text):
        return [" ".join(lines)]
    segments: list[str] = []
    for ln in lines:
        if _DASH_LINE.match(ln):
            segments.append(_DASH_LINE.sub("", ln, count=1).strip())
        elif segments:
            segments[-1] = f"{segments[-1]} {ln}".strip()
        else:
            segments.append(ln)
    return segments


def join_segments(segments: Sequence[str], dialogue: bool) -> str:
    """Inverse of split_segments for translated segments."""
    if dialogue:
        return "\n".join(f"- {s.strip()}" for s in segments)
    return " ".join(s.strip() for s in segments).strip()


_SENT_END = re.compile(r"[.!?…]+[\"'»”’)\]]*(?:\s+|$)")
_ABBREVIATIONS = frozenset(
    {"kl", "hr", "fru", "dvs", "osv", "f.eks", "fx", "bl.a", "m.fl", "mr", "mrs", "ms", "dr",
     "st", "nr", "ca", "evt", "jf", "pga", "vs", "etc", "prof", "jr", "sr", "mv", "m.m", "o.s.v",
     "d.v.s", "kr", "tlf", "ang", "inkl", "ifm", "iflg", "mht", "mfl"}
)  # fmt: skip


def _is_sentence_boundary(text: str, m: re.Match[str]) -> bool:
    punct = m.group(0).rstrip()
    rest = text[m.end() :]
    if not rest.strip():
        return False
    core = punct.rstrip("\"'»”’)]")
    nxt = rest.lstrip()[0]
    if core in {".", "…"} or core.startswith(".."):
        words = text[: m.start()].split()
        prev = words[-1].strip("\"'«“‘([").lower() if words else ""
        if core == "." and (prev in _ABBREVIATIONS or (len(prev) == 1 and prev.isalpha())):
            return False
        if core == "." and prev.isdigit() and not nxt.isupper():
            return False
        if nxt.islower():
            return False
    return True


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at [.!?…] (plus closing quotes) followed by whitespace.

    Abbreviations (kl., hr., dvs., osv., f.eks. ...), numbers ("2.5", "den 5. maj") and
    ellipses followed by lowercase text do not split. Newlines count as whitespace.
    """
    flat = " ".join(ln.strip() for ln in text.split("\n") if ln.strip())
    if not flat:
        return [text.strip()] if text.strip() else []
    out: list[str] = []
    start = 0
    for m in _SENT_END.finditer(flat):
        if _is_sentence_boundary(flat, m):
            out.append(flat[start : m.end()].strip())
            start = m.end()
    tail = flat[start:].strip()
    if tail:
        out.append(tail)
    return out


def capitalize_like(source: str, translated: str) -> str:
    """Uppercase the first letter of `translated` when `source` starts uppercase."""
    s = source.lstrip("\"'«»“”‘’([-– ")
    if not (s and s[0].isupper()):
        return translated
    for i, ch in enumerate(translated):
        if ch.isalpha():
            return translated[:i] + ch.upper() + translated[i + 1 :]
        if ch.isdigit():
            break
    return translated


@dataclass
class CuePlan:
    """Maps cues -> translatable segments and back."""

    cues: Sequence[Cue]
    segments: list[list[str]]
    dialogue: list[bool]
    texts: list[str]  # translatable units (segments or sentences), in order
    _slots: list[list[list[int]]]  # per cue/segment: indices into texts (empty = passthrough)
    _ends: list[int]  # cumulative translatable units after each cue

    def cues_done(self, units_done: int) -> int:
        return bisect.bisect_right(self._ends, units_done)

    def assemble(self, translated: Sequence[str]) -> list[str]:
        if len(translated) != len(self.texts):
            raise TranslationError(
                f"internal error: expected {len(self.texts)} translations, got {len(translated)}"
            )
        out: list[str] = []
        for segs, slots, dlg in zip(self.segments, self._slots, self.dialogue, strict=True):
            parts = [
                segs[k] if not idxs else " ".join(translated[i] for i in idxs)
                for k, idxs in enumerate(slots)
            ]
            out.append(join_segments(parts, dlg))
        return out


def build_plan(cues: Sequence[Cue], sentence_split: bool = False) -> CuePlan:
    """With sentence_split every sentence of a segment becomes its own text unit."""
    segments: list[list[str]] = []
    dialogue: list[bool] = []
    texts: list[str] = []
    slots: list[list[list[int]]] = []
    ends: list[int] = []
    for cue in cues:
        segs = split_segments(cue.text)
        cue_slots: list[list[int]] = []
        for seg in segs:
            if is_untranslatable(seg):
                cue_slots.append([])
                continue
            units = [seg]
            if sentence_split:
                parts = split_sentences(seg)
                if not any(is_untranslatable(u) for u in parts):
                    units = parts
            cue_slots.append(list(range(len(texts), len(texts) + len(units))))
            texts.extend(units)
        segments.append(segs)
        dialogue.append(is_dialogue(cue.text))
        slots.append(cue_slots)
        ends.append(len(texts))
    return CuePlan(cues, segments, dialogue, texts, slots, ends)


# ---------------------------------------------------------------- payload / parsing

SYSTEM_PROMPT = (
    "You are a professional subtitle translator. Translate every subtitle line from the "
    "source language into natural, fluent English, keeping meaning, tone and register. "
    "Rules: output exactly one translation per input id; never merge, split, skip or "
    "reorder items; keep names and numbers; do not add commentary. The 'context_before' "
    "and 'context_after' arrays are for reference only and must NOT be translated. "
    'Respond with JSON only: {"translations":[{"id":1,"text":"..."}]}'
)


def build_payload(
    texts: Sequence[str],
    start: int,
    end: int,
    context: int,
    source_language: str | None,
) -> dict[str, Any]:
    """Payload for texts[start:end] with local ids 1..n and context cues on both sides."""
    before = list(texts[max(0, start - context) : start]) if context > 0 else []
    after = list(texts[end : end + context]) if context > 0 else []
    return {
        "source_language": source_language or "auto-detect",
        "context_before": before,
        "translate": [{"id": i + 1, "text": t} for i, t in enumerate(texts[start:end])],
        "context_after": after,
    }


class AlignmentError(Exception):
    """Response could not be parsed or does not align with the request."""


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAIL = re.compile(r"^.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.DOTALL)


_MAX_JSON_ATTEMPTS = 40


def _extract_json(raw: str) -> Any:
    text = raw
    if "</think>" in text.lower():
        text = _THINK_BLOCK.sub("", text)
        text = _THINK_TAIL.sub("", text)
    fence = _FENCE.search(text)
    candidates = [fence.group(1)] if fence else []
    candidates.append(text)
    decoder = json.JSONDecoder()
    for cand in candidates:
        start, end = cand.find("{"), cand.rfind("}")
        if 0 <= start < end:
            try:
                obj = json.loads(cand[start : end + 1])
            except ValueError:
                pass
            else:
                if isinstance(obj, (dict, list)):
                    return obj
        attempts = 0
        for m in re.finditer(r"[{\[]", cand):
            attempts += 1
            if attempts > _MAX_JSON_ATTEMPTS:
                break
            try:
                obj, _ = decoder.raw_decode(cand[m.start() :])
            except ValueError:
                continue
            if isinstance(obj, (dict, list)):
                return obj
    raise AlignmentError("response contains no JSON object")


def parse_response(raw: str) -> list[tuple[int, str]]:
    """Return [(id, text)] in response order. Ids may be int or str."""
    obj = _extract_json(raw)
    if isinstance(obj, dict):
        items = obj.get("translations")
        if items is None:
            raise AlignmentError('JSON has no "translations" key')
    else:
        items = obj
    if not isinstance(items, list):
        raise AlignmentError('"translations" is not a list')
    pairs: list[tuple[int, str]] = []
    for it in items:
        if not isinstance(it, dict) or "id" not in it or "text" not in it:
            raise AlignmentError("translation entry without id/text")
        try:
            tid = int(str(it["id"]).strip())
        except ValueError as exc:
            raise AlignmentError(f"non-numeric id {it['id']!r}") from exc
        if not isinstance(it["text"], str):
            raise AlignmentError(f"id {tid}: text is not a string")
        pairs.append((tid, it["text"].strip()))
    return pairs


def validate_pairs(pairs: Sequence[tuple[int, str]], n: int) -> list[str]:
    """Ids must be exactly 1..n, no duplicates, no empty text. Returns texts ordered by id."""
    ids = [p[0] for p in pairs]
    if len(ids) != len(set(ids)):
        raise AlignmentError("duplicate ids in response")
    expected = set(range(1, n + 1))
    got = set(ids)
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise AlignmentError(f"id mismatch (missing={missing}, extra={extra})")
    by_id = dict(pairs)
    out = []
    for i in range(1, n + 1):
        if not by_id[i]:
            raise AlignmentError(f"empty translation for id {i}")
        out.append(by_id[i])
    return out


def parse_and_validate(raw: str, n: int) -> list[str]:
    return validate_pairs(parse_response(raw), n)


# ---------------------------------------------------------------- split-retry driver


class Budget:
    """Global call budget per file."""

    def __init__(self, total: int) -> None:
        self.remaining = total

    def consume(self) -> None:
        if self.remaining <= 0:
            raise TranslationError(
                "translation call budget exhausted - the model keeps returning misaligned output; "
                "try a larger/instruction-following model or a smaller batch size"
            )
        self.remaining -= 1


def default_budget(n_items: int, batch_size: int) -> int:
    chunks = -(-n_items // max(1, batch_size))
    return 4 * chunks + 20


def translate_aligned(
    items: Sequence[str],
    call: Callable[[dict[str, Any]], str],
    batch_size: int,
    context: int,
    cancel: CancelToken,
    budget: Budget | int,
    log: Callable[[str], None],
    source_language: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Translate `items` (all translatable) via `call(payload) -> raw response text`.

    Chunks of `batch_size`; a chunk whose response fails validation is retried once, then
    split in halves recursively; a single item failing twice raises TranslationError.
    """
    bud = budget if isinstance(budget, Budget) else Budget(budget)
    n_total = len(items)
    results: list[str | None] = [None] * n_total
    done = 0

    def attempt(start: int, end: int) -> list[str] | None:
        cancel.raise_if_cancelled()
        bud.consume()
        payload = build_payload(items, start, end, context, source_language)
        raw = call(payload)
        try:
            return parse_and_validate(raw, end - start)
        except AlignmentError as exc:
            log(f"alignment problem on cues {start + 1}-{end}: {exc}")
            return None

    def solve(start: int, end: int) -> None:
        nonlocal done
        for _ in range(2):
            out = attempt(start, end)
            if out is not None:
                results[start:end] = out
                done += end - start
                if progress:
                    progress(done, n_total)
                return
        if end - start == 1:
            raise TranslationError(
                f"the model failed to return a valid translation for: {items[start][:80]!r}"
            )
        mid = (start + end) // 2
        log(f"splitting chunk of {end - start} into {mid - start} + {end - mid}")
        solve(start, mid)
        solve(mid, end)

    step = max(1, batch_size)
    for s in range(0, n_total, step):
        solve(s, min(s + step, n_total))
    return [r if r is not None else "" for r in results]
