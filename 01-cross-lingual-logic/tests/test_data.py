from collections import Counter, defaultdict

from logic_study.data import entailment, generate, rows, FAMILIES


def test_truth_table():
    assert entailment(1, [(1, 2)], 2) == "entailed"
    assert entailment(-2, [(1, 2)], 1) == "contradicted"
    assert entailment(1, [(1, 2), (2, 3)], 3) == "entailed"
    assert entailment(2, [(1, 2)], 1) == "unknown"
    assert entailment(-1, [(1, 2)], 2) == "unknown"
    assert entailment(-1, [(-1, -2)], 2) == "contradicted"


def test_counterfactuals_and_splits():
    data = generate(20, 30, 42)
    assert data == generate(20, 30, 42)
    assert data != generate(20, 30, 43)
    records = list(rows(data))
    assert len(records) == 50 * 12
    groups = defaultdict(list)
    for row in records:
        groups[row["id"], row["variant"]].append(row)
    for group in groups.values():
        clean = [r for r in group if r["condition"] == "clean"]
        corrupt = [r for r in group if r["condition"] == "corrupt"]
        assert len(clean) == len(corrupt) == 3
        assert len({r["answer"] for r in clean}) == 1
        assert len({r["answer"] for r in corrupt}) == 1
        assert clean[0]["answer"] != corrupt[0]["answer"]
        for c, d in zip(clean, corrupt):
            assert c["language"] == d["language"]
            assert c["prompt"][len(c["prefix"]):] == d["prompt"][len(d["prefix"]):]
    prefixes = defaultdict(set)
    for r in records:
        prefixes[r["id"], r["language"], r["condition"]].add(r["prefix"])
    assert all(len(p) == 1 for p in prefixes.values())
    dev_names = {n for i in data["instances"] if i["split"] == "dev" for n in i["names"]}
    test_names = {n for i in data["instances"] if i["split"] == "test" for n in i["names"]}
    assert not dev_names & test_names
    assert Counter(i["family"] for i in data["instances"] if i["split"] == "test") == dict.fromkeys(FAMILIES, 6)
