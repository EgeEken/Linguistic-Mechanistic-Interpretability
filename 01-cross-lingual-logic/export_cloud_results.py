"""Export compact real-model decisions and metadata; do not publish raw run caches."""

import argparse
from collections import defaultdict

import numpy as np
from pathlib import Path

from logic_study.analysis import baseline_summary, hypotheses, patch_summary, read_patches, ratio, write_csv
from logic_study.data import LABELS, read_json, write_json
from logic_study.experiment import margin, select_cases


def export(run, output):
    saved = read_json(run / "baseline.json")
    records = saved["records"]
    name = saved["meta"]["model"].split("/")[-1]
    decisions = []
    for r in records:
        decisions.append({**{k: r[k] for k in ("id", "split", "family", "variant", "language", "condition", "outcome", "answer", "prediction", "tokens", "prefix_tokens")},
                          "correct": int(r["prediction"] == r["answer"]),
                          "top_tie": int(r["logits"].count(max(r["logits"])) > 1),
                          "top_includes_correct": int(r["logits"][LABELS.index(r["answer"])] == max(r["logits"])),
                          "correct_margin": margin(r["logits"], r["answer"])})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / f"{name}-decisions.csv", decisions)
    summary = baseline_summary(records)
    write_csv(output / f"{name}-baseline.csv", summary)
    cases, info = select_cases(records, "correct", 0, 42)
    dev = {r["language"]: r["accuracy"] for r in summary if r["split"] == "dev" and r["family"] == r["condition"] == r["outcome"] == "all"}
    info.update({"eligible_paired_ids": len({id_ for id_, v in cases if (id_, 1 - v) in cases}),
                 "gate_passed": min(dev.values()) >= 0.6, "dev_accuracy": dev,
                 "min_dev_accuracy": 0.6})
    write_json(output / f"{name}-metadata.json", {**saved["meta"], "n_prompts": len(records), "competence": info})

    patches = read_patches(run)
    if patches:
        config = read_json(run / "patch_config.json")
        layers = sorted({r["layer"] for r in patches})
        write_csv(output / "patch_summary.csv", patch_summary(patches, 42, 1000))
        write_json(output / "hypotheses.json", {**hypotheses(patches, config, 42, 1000),
                                                "exploratory": config["exploratory"],
                                                "completed_layers": layers,
                                                "complete": layers == config["layers"],
                                                "selection": config["selection"]})
        write_json(output / "patch_config.json", config)
        write_json(output / "sanity_checks.json", read_json(run / "sanity_checks.json"))
        grouped = defaultdict(list)
        for r in patches:
            grouped[r["layer"], r["control"], "within" if r["source"] == r["target"] else "cross"].append(r)
        aggregate = []
        for (layer, control, pair_type), group in sorted(grouped.items()):
            effect = np.array([r["effect"] for r in group])
            denominator = np.array([r["denominator"] for r in group])
            aggregate.append({"layer": layer, "control": control, "pair_type": pair_type,
                              "n": len(group), "n_ids": len({r["id"] for r in group}),
                              "mean_effect": float(effect.mean()), "mean_denominator": float(denominator.mean()),
                              "recovery": ratio(effect.sum(), denominator.sum()),
                              "patched_accuracy": float(np.mean([r["prediction"] == r["answer"] for r in group]))})
        write_csv(output / "control_aggregate.csv", aggregate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.output)
