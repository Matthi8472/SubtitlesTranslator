import json

import pytest

from subtrans.core.cancel import CancelledError, CancelToken
from subtrans.core.models import Cue
from subtrans.translate.alignment import (
    AlignmentError,
    build_payload,
    build_plan,
    capitalize_like,
    is_untranslatable,
    join_segments,
    parse_and_validate,
    split_segments,
    split_sentences,
    translate_aligned,
)
from subtrans.translate.base import TranslationError


def resp(pairs):
    return json.dumps({"translations": [{"id": i, "text": t} for i, t in pairs]})


def echo_call(payload):
    return resp((it["id"], "T:" + it["text"]) for it in payload["translate"])


# ---- helpers


@pytest.mark.parametrize(
    "t", ["", "  ", "♪♪", "♪ ♫ ♪", "[musik]", "(griner)", "[a] (b)", "...", "- ?!", "<i>♪</i>"]
)
def test_untranslatable_true(t):
    assert is_untranslatable(t)


@pytest.mark.parametrize("t", ["Hej", "[musik] Hej", "42", "♪ la la ♪"])
def test_untranslatable_false(t):
    assert not is_untranslatable(t)


def test_segments_plain_and_dialogue():
    assert split_segments("Hello\nthere") == ["Hello there"]
    assert join_segments(["Hi you"], False) == "Hi you"
    segs = split_segments("- Hej.\n– Hvem er du?\nfortsat")
    assert segs == ["Hej.", "Hvem er du? fortsat"]
    assert join_segments(["Hi.", "Who?"], True) == "- Hi.\n- Who?"


def test_plan_roundtrip_and_passthrough():
    cues = [
        Cue(0, 0, 1, "Hej"),
        Cue(1, 1, 2, "[musik]"),
        Cue(2, 2, 3, "- Ja\n- [dør]"),
        Cue(3, 3, 4, "♪"),
    ]
    plan = build_plan(cues)
    assert plan.texts == ["Hej", "Ja"]
    out = plan.assemble(["Hi", "Yes"])
    assert out == ["Hi", "[musik]", "- Yes\n- [dør]", "♪"]
    assert [plan.cues_done(n) for n in (0, 1, 2)] == [0, 2, 4]


# ---- parser


def test_parse_perfect():
    assert parse_and_validate(resp([(1, "a"), (2, "b")]), 2) == ["a", "b"]


def test_parse_string_ids_out_of_order():
    raw = '{"translations":[{"id":" 2 ","text":"b"},{"id":"1","text":"a"}]}'
    assert parse_and_validate(raw, 2) == ["a", "b"]


def test_parse_think_fence_prose():
    raw = "<think>hmm {not json}</think>\nSure! Here:\n```json\n" + resp([(1, "a")]) + "\n```\nDone"
    assert parse_and_validate(raw, 1) == ["a"]
    assert parse_and_validate("Sure thing: " + resp([(1, "a")]), 1) == ["a"]
    assert parse_and_validate("reasoning...</think>" + resp([(1, "a")]), 1) == ["a"]


@pytest.mark.parametrize(
    "raw",
    [
        resp([(1, "a")]),
        resp([(1, "a"), (2, "b"), (3, "c")]),
        resp([(1, "a"), (1, "b")]),
        resp([(1, "a"), (3, "b")]),
        resp([(1, "a"), (2, "")]),
        "no json",
        '{"x":1}',
    ],
)
def test_parse_invalid(raw):
    with pytest.raises(AlignmentError):
        parse_and_validate(raw, 2)


def test_payload_context():
    items = [f"t{i}" for i in range(10)]
    p = build_payload(items, 4, 6, 2, "da")
    assert p["context_before"] == ["t2", "t3"] and p["context_after"] == ["t6", "t7"]
    assert p["translate"] == [{"id": 1, "text": "t4"}, {"id": 2, "text": "t5"}]
    assert p["source_language"] == "da"


# ---- driver


def run(items, call, batch=4, context=1, budget=1000, cancel=None, logs=None):
    return translate_aligned(
        items,
        call,
        batch,
        context,
        cancel or CancelToken(),
        budget,
        (logs.append if logs is not None else (lambda m: None)),
    )


def test_driver_perfect_chunks():
    items = [f"s{i}" for i in range(10)]
    payloads = []

    def call(p):
        payloads.append(p)
        return echo_call(p)

    assert run(items, call) == ["T:" + s for s in items]
    assert [len(p["translate"]) for p in payloads] == [4, 4, 2]
    assert payloads[1]["context_before"] == ["s3"]


def test_driver_retry_then_ok():
    calls = []

    def call(p):
        calls.append(p)
        if len(calls) == 1:
            return resp([(1, "x")])  # missing ids
        return echo_call(p)

    assert run(["a", "b", "c"], call) == ["T:a", "T:b", "T:c"]
    assert len(calls) == 2


@pytest.mark.parametrize("bad", ["extra", "dup", "wrongcount"])
def test_driver_bad_forms_split_to_singles(bad):
    sizes = []

    def call(p):
        n = len(p["translate"])
        sizes.append(n)
        if n > 1:
            if bad == "extra":
                return resp([(i, "x") for i in range(1, n + 2)])
            if bad == "dup":
                return resp([(1, "x")] * n)
            return resp([(1, "x")])
        return echo_call(p)

    assert run(["a", "b", "c", "d"], call) == ["T:a", "T:b", "T:c", "T:d"]
    assert 1 in sizes and sizes[:2] == [4, 4]


def test_driver_single_fails_raises():
    with pytest.raises(TranslationError):
        run(["a"], lambda p: "garbage")


def test_driver_budget_exhausted():
    with pytest.raises(TranslationError, match="budget"):
        run(["a", "b"], lambda p: "garbage", budget=3)


def test_driver_cancel():
    tok = CancelToken()
    calls = []

    def call(p):
        calls.append(1)
        tok.cancel()
        return echo_call(p)

    with pytest.raises(CancelledError):
        run([f"s{i}" for i in range(10)], call, cancel=tok)
    assert len(calls) == 1


def test_driver_think_and_string_ids():
    def call(p):
        body = json.dumps(
            {
                "translations": [
                    {"id": str(it["id"]), "text": "T" + it["text"]} for it in p["translate"]
                ]
            }
        )
        return "<think>x</think>```json\n" + body + "\n```"

    assert run(["a", "b"], call) == ["Ta", "Tb"]


def test_untranslatable_never_sent_via_plan():
    cues = [Cue(0, 0, 1, "[musik]"), Cue(1, 1, 2, "Hej"), Cue(2, 2, 3, "♪")]
    plan = build_plan(cues)
    sent = []

    def call(p):
        sent.extend(it["text"] for it in p["translate"])
        return echo_call(p)

    out = plan.assemble(run(plan.texts, call))
    assert sent == ["Hej"]
    assert out == ["[musik]", "T:Hej", "♪"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Han kommer.\nDer var spandauere.", ["Han kommer.", "Der var spandauere."]),
        ("Jeg er Marie.\nMarie?", ["Jeg er Marie.", "Marie?"]),
        ("Det er kl. 8. Vi skal gå nu.", ["Det er kl. 8.", "Vi skal gå nu."]),
        ("Tag 2.5 liter, dvs. meget.", ["Tag 2.5 liter, dvs. meget."]),
        ("Han købte øl, vin osv. og gik.", ["Han købte øl, vin osv. og gik."]),
        ("Fx f.eks. dette. Ja.", ["Fx f.eks. dette.", "Ja."]),
        ("Jeg ved det ikke...", ["Jeg ved det ikke..."]),
        ("Øh... jeg ved det ikke.", ["Øh... jeg ved det ikke."]),
        ("Nej... Det må du ikke.", ["Nej...", "Det må du ikke."]),
        ("Hvad?! Hvorfor?!", ["Hvad?!", "Hvorfor?!"]),
        ('Han sagde "Nej." Så gik han.', ['Han sagde "Nej."', "Så gik han."]),
        ("Hvad laver I?", ["Hvad laver I?"]),
        ("", []),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_capitalize_like():
    assert capitalize_like("Jeg er Marie", "my name is Marie") == "My name is Marie"
    assert capitalize_like("jeg er", "i am") == "i am"
    assert capitalize_like("- Hej", '"hello"') == '"Hello"'


def test_plan_sentence_split_preserves_cues():
    cues = [
        Cue(0, 0, 1, "Ok. Nej."),
        Cue(1, 1, 2, "[musik]"),
        Cue(2, 2, 3, "- Hej. Du?\n- Ja."),
        Cue(3, 3, 4, "Én"),
    ]
    plan = build_plan(cues, sentence_split=True)
    assert plan.texts == ["Ok.", "Nej.", "Hej.", "Du?", "Ja.", "Én"]
    assert plan.cues_done(1) == 0 and plan.cues_done(2) == 2 and plan.cues_done(6) == 4
    out = plan.assemble([t.lower() for t in plan.texts])
    assert out == ["ok. nej.", "[musik]", "- hej. du?\n- ja.", "én"]
    assert build_plan(cues).texts == ["Ok. Nej.", "Hej. Du?", "Ja.", "Én"]


def test_extract_json_hostile_input_is_fast():
    import time

    from subtrans.translate.alignment import AlignmentError, _extract_json

    t = time.perf_counter()
    for hostile in ("{" * 400_000, "<think>" * 200_000, "[{" * 200_000 + "x"):
        with pytest.raises(AlignmentError):
            _extract_json(hostile)
    assert time.perf_counter() - t < 5
    assert _extract_json('noise {"a": 1} tail') == {"a": 1}
