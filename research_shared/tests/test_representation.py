import numpy as np

from research_shared.representation import fit_probe, score_probe, cosine, representation_tables


def test_probe_and_cosine():
    x = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
    y = np.array([0, 0, 1, 1])
    assert np.array_equal(score_probe(fit_probe(x, y), x), y)
    assert np.isclose(cosine(x[0], x[-1]), -1.0)


def test_representation_tables():
    items, x = [], []
    for split in ("dev", "test"):
        for i in range(4):
            for lang in ("en", "tr"):
                for sign in (-1, 1):
                    items.append({"id": f"{split}-{i}", "split": split, "language": lang,
                                  "condition": "clean" if sign > 0 else "corrupt",
                                  "family": "test", "outcome": "entailed", "answer": "A",
                                  "fact": sign, "position": 10})
                    x.append([sign, i, int(lang == "tr")])
    tables = representation_tables(items, {0: np.array(x, float)}, ("en", "tr"), n_boot=20)
    assert len(tables["probe_summary"]) == 4
    assert all(row["balanced_accuracy"] == 1 for row in tables["probe_summary"])
    assert len(tables["similarity_summary"]) == 2
