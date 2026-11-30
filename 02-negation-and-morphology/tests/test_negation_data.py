from types import SimpleNamespace
from collections import defaultdict

from negation_data import generate, rows, FORMATS, sentence, VERBS


def test_marker_and_word_spans():
    for fmt in FORMATS:
        for i in range(len(VERBS)):
            for tense in ("past", "habitual"):
                for positive in (False, True):
                    text, span, marker, word = sentence(fmt, "X001", i, tense, positive)
                    assert text[slice(*span)] == word
                    assert (marker is None) == positive
                    if marker:
                        expected = {"en": {"not"}, "fr": {"pas"}, "tr_suffix": {"ma","me","maz","mez"},
                                    "tr_degil": {"değil"}}[fmt]
                        assert text[slice(*marker)] in expected


def test_matched_rows():
    for task in ("polarity", "inference"):
        data = generate(SimpleNamespace(n_dev=10, n_test=10, seed=42, task=task, position="end"))
        all_rows = list(rows(data))
        assert len(all_rows) == 20*2*4*2
        groups = defaultdict(list)
        for r in all_rows:
            groups[(r["id"], r["variant"], r["condition"])].append(r)
            assert r["prompt"][slice(*r["word_span"])] == r["word"]
            if r["marker_span"]:
                assert r["fact"] < 0 and r["marker_span"][1] < len(r["prefix"])
        assert all(len({r["answer"] for r in group}) == 1 for group in groups.values())
        assert not ({r["predicate"] for r in all_rows if r["split"] == "dev"} &
                    {r["predicate"] for r in all_rows if r["split"] == "test"})
