import numpy as np
import torch

from logic_study.analysis import baseline_summary, cluster_bootstrap
from logic_study.data import generate, rows
from logic_study.experiment import margin, select_cases, donor_for, random_replacement


def test_margin_and_bootstrap():
    assert np.isclose(margin([2.0, 0.0, 0.0], "A"), 2 - np.log(2))
    records = [{"id": "a", "x": 2.0}, {"id": "a", "x": 4.0}, {"id": "b", "x": 6.0}]
    result = cluster_bootstrap(records, lambda r: [r["x"]], lambda s: float(s[0] / s[-1]), n_boot=100)
    assert result["estimate"] == 4.0
    assert result["n_ids"] == 2
    assert result["lo"] <= result["estimate"] <= result["hi"]


def test_selection_and_controls():
    records = [{**r, "prediction": r["answer"]} for r in rows(generate(10, 30, 42))]
    cases, info = select_cases(records, "correct", 2, 42)
    assert len(cases) == 4 and info["selected_ids"] == 2
    sample = next(r for r in records if r["split"] == "test" and r["condition"] == "clean")
    donor = donor_for(sample, records, 42)
    assert donor["id"] != sample["id"]
    assert all(donor[k] == sample[k] for k in ("answer", "outcome", "language"))
    bad = next(r for r in records if r["id"] == cases[0][0] and r["variant"] == cases[0][1])
    bad["prediction"] = "B" if bad["answer"] == "A" else "A"
    cases_all, _ = select_cases(records, "correct", 0, 42)
    assert (bad["id"], bad["variant"]) not in cases_all
    clean, corrupt = torch.randn(32), torch.randn(32)
    rand = random_replacement(clean, corrupt, 42)
    torch.testing.assert_close((rand - corrupt).norm(), (clean - corrupt).norm())
    torch.testing.assert_close(rand, random_replacement(clean, corrupt, 42))


def test_baseline_summary_ties_and_cluster_ci():
    records = [dict(id=id_, split="dev", language="en", family="modus_ponens",
                    condition="clean", outcome="entailed", tokens=10, answer="A",
                    prediction=prediction, logits=logits)
               for id_, prediction, logits in [("a", "A", [2, 2, 0]), ("a", "A", [2, 0, 0]),
                                                ("b", "B", [0, 1, 0]), ("b", "B", [0, 1, 0])]]
    summary = baseline_summary(records, seed=42, n_boot=100)[0]
    assert summary["accuracy"] == 0.5 and summary["n_ids"] == 2
    assert summary["top_logit_tie_rate"] == 0.25
    assert summary["accuracy_lo"] == 0 and summary["accuracy_hi"] == 1
