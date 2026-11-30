from collections import defaultdict
from types import SimpleNamespace

from symbolic_data import generate, rows, FORMATS
from logic_study.data import rows as natural_rows


def test_symbolic_matches_natural():
    data = generate(SimpleNamespace(source_data=None,n_dev=10,n_test=10,seed=42))
    records = list(rows(data))
    assert len(records) == 20*2*5*2
    assert [r for r in records if r["language"] in ("en","fr","tr")] == list(natural_rows(data))
    groups = defaultdict(list)
    for r in records:
        groups[r["id"],r["variant"],r["condition"]].append(r)
        if r["language"] == "ascii":
            assert "=>" in r["prompt"]
        if r["language"] == "unicode":
            assert "→" in r["prompt"]
    for group in groups.values():
        assert {r["language"] for r in group} == set(FORMATS)
        assert len({r["answer"] for r in group}) == 1
        assert len({r["outcome"] for r in group}) == 1
