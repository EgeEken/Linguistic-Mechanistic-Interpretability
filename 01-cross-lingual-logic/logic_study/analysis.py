import csv
from collections import defaultdict

import numpy as np

from .data import LANGUAGES, OUTCOMES, read_json, write_json


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_by(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 1e-6 else None


def cluster_bootstrap(rows, value, statistic, seed=42, n_boot=1000):
    groups = group_by(rows, ("id",))
    if not groups:
        return {"estimate": None, "lo": None, "hi": None, "n_ids": 0}
    sums = np.array([np.sum([value(r) for r in group], axis=0) for group in groups.values()])
    counts = np.array([len(group) for group in groups.values()])[:, None]
    aggregate = np.concatenate([sums, counts], axis=1)
    estimate = statistic(aggregate.sum(axis=0))
    rng = np.random.default_rng(seed)
    samples = aggregate[rng.integers(len(groups), size=(n_boot, len(groups)))].sum(axis=1)
    values = [statistic(s) for s in samples]
    finite = [v for v in values if v is not None and np.isfinite(v)]
    # Do not report a misleading CI when denominators are often nonpositive.
    ci = np.quantile(finite, [0.025, 0.975]) if len(groups) > 1 and len(finite) >= 0.95 * n_boot else (None, None)
    return {"estimate": estimate, "lo": None if ci[0] is None else float(ci[0]),
            "hi": None if ci[1] is None else float(ci[1]), "n_ids": len(groups)}


def baseline_summary(records, seed=42, n_boot=1000):
    output = []
    for fields in [("split", "language"), ("split", "language", "family"),
                   ("split", "language", "condition"), ("split", "language", "outcome")]:
        for keys, group in sorted(group_by(records, fields).items()):
            correct = [r["prediction"] == r["answer"] for r in group]
            ci = cluster_bootstrap(group, lambda r: [float(r["prediction"] == r["answer"])],
                                   lambda s: float(s[0] / s[-1]), seed, n_boot)
            recalls = [np.mean([r["prediction"] == r["answer"] for r in group if r["outcome"] == outcome])
                       for outcome in OUTCOMES if any(r["outcome"] == outcome for r in group)]
            output.append({
                **{field: dict(zip(fields, keys)).get(field, "all") for field in ("split", "language", "family", "condition", "outcome")},
                "n": len(group), "n_ids": ci["n_ids"], "accuracy": float(np.mean(correct)),
                "accuracy_lo": ci["lo"], "accuracy_hi": ci["hi"],
                "top_logit_tie_rate": float(np.mean([r["logits"].count(max(r["logits"])) > 1 for r in group])),
                "macro_recall_present_classes": float(np.mean(recalls)),
                "mean_tokens": float(np.mean([r["tokens"] for r in group])),
            })
    return output


def read_patches(directory):
    output = []
    for path in sorted((directory / "patches").glob("layer_*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for k in ("layer", "variant", "source_prefix_tokens", "target_prefix_tokens", "source_tokens", "target_tokens"):
                    row[k] = int(row[k])
                for k in ("clean_margin", "corrupt_margin", "patched_margin"):
                    row[k] = float(row[k])
                row["effect"] = row["patched_margin"] - row["corrupt_margin"]
                row["denominator"] = row["clean_margin"] - row["corrupt_margin"]
                output.append(row)
    return output


def patch_summary(patches, seed, n_boot):
    output = []
    for fields in [("layer", "source", "target", "control"),
                   ("layer", "source", "target", "control", "family")]:
        for keys, group in sorted(group_by(patches, fields).items()):
            recovery = cluster_bootstrap(group, lambda r: [r["effect"], r["denominator"]],
                                         lambda s: ratio(s[0], s[1]), seed, n_boot)
            effect = cluster_bootstrap(group, lambda r: [r["effect"]],
                                       lambda s: float(s[0] / s[-1]), seed, n_boot)
            output.append({
                **dict(zip(fields[:4], keys[:4])), "family": keys[4] if len(keys) == 5 else "all",
                "n": len(group), "n_ids": recovery["n_ids"],
                "recovery": recovery["estimate"], "recovery_lo": recovery["lo"], "recovery_hi": recovery["hi"],
                "mean_effect": effect["estimate"], "effect_lo": effect["lo"], "effect_hi": effect["hi"],
                "mean_denominator": float(np.mean([r["denominator"] for r in group])),
                "patched_accuracy": float(np.mean([r["prediction"] == r["answer"] for r in group])),
            })
    return output


def hypotheses(patches, config, seed, n_boot):
    n = config["baseline"]["n_layers"]
    transfer = [r for r in patches if r["control"] == "transfer"]
    mid = n // 2
    middle = [r for r in transfer if r["layer"] == mid]
    pairs = []
    for (id_, variant), group in group_by(middle, ("id", "variant")).items():
        cross = [r for r in group if r["source"] != r["target"]]
        within = [r for r in group if r["source"] == r["target"]]
        if len(cross) == 6 and len(within) == 3:
            pairs.append({"id": id_, "cross": np.mean([r["effect"] for r in cross]),
                          "cross_den": np.mean([r["denominator"] for r in cross]),
                          "within": np.mean([r["effect"] for r in within]),
                          "within_den": np.mean([r["denominator"] for r in within])})
    h1 = cluster_bootstrap(
        pairs, lambda r: [r["cross"], r["cross_den"], r["within"], r["within_den"]],
        lambda s: float((s[0] / s[1]) / (s[2] / s[3])) if min(s[1], s[2], s[3]) > 1e-6 else None,
        seed, n_boot)
    h1["layer"] = mid
    h1["equivalence_margin"] = [0.8, 1.2]
    h1["equivalent"] = None if h1["lo"] is None else bool(h1["lo"] >= 0.8 and h1["hi"] <= 1.2)

    early_pairs = []
    for (id_, variant, layer), group in group_by([r for r in transfer if r["layer"] < n / 4],
                                                 ("id", "variant", "layer")).items():
        lookup = {(r["source"], r["target"]): r for r in group}
        for direction in (0, 1):
            tr_key, fr_key = (("en", "tr"), ("en", "fr")) if direction == 0 else (("tr", "en"), ("fr", "en"))
            if tr_key not in lookup or fr_key not in lookup:
                continue
            tr, fr = lookup[tr_key], lookup[fr_key]
            prefix_gap = abs(abs(tr["source_prefix_tokens"] - tr["target_prefix_tokens"]) -
                             abs(fr["source_prefix_tokens"] - fr["target_prefix_tokens"]))
            full_gap = abs(abs(tr["source_tokens"] - tr["target_tokens"]) -
                           abs(fr["source_tokens"] - fr["target_tokens"]))
            early_pairs.append({"id": id_, "tr": tr["effect"], "tr_den": tr["denominator"],
                                "fr": fr["effect"], "fr_den": fr["denominator"],
                                "matched": prefix_gap <= 8 and full_gap <= 8})
    def h2_stat(group):
        return cluster_bootstrap(group, lambda r: [r["tr"], r["tr_den"], r["fr"], r["fr_den"]],
                                 lambda s: float(s[2] / s[3] - s[0] / s[1]) if min(s[1], s[3]) > 1e-6 else None,
                                 seed, n_boot)
    h2 = {"all": h2_stat(early_pairs),
          "length_matched": h2_stat([r for r in early_pairs if r["matched"]]),
          "length_gap_tolerance_tokens": 8}

    paired = []
    for (id_, layer, source, target), group in group_by(
            [r for r in patches if r["layer"] == mid and r["source"] != r["target"]
             and r["control"] in ("transfer", "unrelated")], ("id", "layer", "source", "target")).items():
        lookup = {(r["variant"], r["control"]): r for r in group}
        if len(lookup) != 4:
            continue
        a, b = lookup[(0, "transfer")], lookup[(1, "transfer")]
        if a["answer"] == b["answer"]:
            continue
        diffs = [lookup[(v, "transfer")]["effect"] - lookup[(v, "unrelated")]["effect"] for v in (0, 1)]
        paired.append({"id": id_, "minimum_advantage": min(diffs),
                       "both_positive": float(min(a["effect"], b["effect"]) > 0),
                       "both_correct": float(a["prediction"] == a["answer"] and b["prediction"] == b["answer"])})
    h3 = {
        "layer": mid,
        "minimum_advantage_over_unrelated": cluster_bootstrap(
            paired, lambda r: [r["minimum_advantage"]], lambda s: float(s[0] / s[-1]), seed, n_boot),
        "both_effects_positive": cluster_bootstrap(
            paired, lambda r: [r["both_positive"]], lambda s: float(s[0] / s[-1]), seed, n_boot),
        "both_patched_answers_correct": cluster_bootstrap(
            paired, lambda r: [r["both_correct"]], lambda s: float(s[0] / s[-1]), seed, n_boot),
    }
    return {"H1_cross_within_ratio": h1, "H2_fr_minus_tr_recovery": h2, "H3_paired_continuations": h3}


def plots(directory, baseline, summary, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = [r for r in baseline if r["split"] == "test" and r["family"] == r["condition"] == r["outcome"] == "all"]
    fig, ax = plt.subplots()
    ax.bar([r["language"] for r in test], [r["accuracy"] for r in test])
    ax.axhline(1 / 3, linestyle="--", color="gray", label="Uniform chance")
    ax.set(ylim=(0, 1), ylabel="Accuracy", title="Held-out baseline")
    ax.legend()
    fig.savefig(directory / "baseline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    if not summary:
        return
    overall = [r for r in summary if r["family"] == "all"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, sharey=True)
    for i, source in enumerate(LANGUAGES):
        for j, target in enumerate(LANGUAGES):
            ax = axes[i, j]
            for control in config["controls"]:
                subset = sorted([r for r in overall if r["source"] == source and r["target"] == target and r["control"] == control],
                                key=lambda r: r["layer"])
                if not subset:
                    continue
                x = [r["layer"] for r in subset]
                y = [np.nan if r["recovery"] is None else r["recovery"] for r in subset]
                lo = [np.nan if r["recovery_lo"] is None else r["recovery_lo"] for r in subset]
                hi = [np.nan if r["recovery_hi"] is None else r["recovery_hi"] for r in subset]
                line, = ax.plot(x, y, marker=".", label=control)
                ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.12)
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set_title(f"{source.upper()} → {target.upper()}")
            if i == 2:
                ax.set_xlabel("Layer (zero-based)")
            if j == 0:
                ax.set_ylabel("Recovery")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(directory / "layer_transfer.png", dpi=160)
    plt.close(fig)
    mid = config["baseline"]["n_layers"] // 2
    matrix = np.full((3, 3), np.nan)
    for row in overall:
        if row["control"] == "transfer" and row["layer"] == mid and row["recovery"] is not None:
            matrix[LANGUAGES.index(row["source"]), LANGUAGES.index(row["target"])] = row["recovery"]
    if np.isfinite(matrix).any():
        fig, ax = plt.subplots()
        im = ax.imshow(matrix, cmap="coolwarm", vmin=min(0, float(np.nanmin(matrix))), vmax=max(1, float(np.nanmax(matrix))))
        ax.set(xticks=range(3), yticks=range(3), xticklabels=LANGUAGES, yticklabels=LANGUAGES,
               xlabel="Target", ylabel="Source", title=f"Premise transfer, layer {mid}")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax, label="Recovery")
        fig.savefig(directory / "transfer_matrix.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def analyze(directory, seed=42, n_boot=1000):
    baseline = baseline_summary(read_json(directory / "baseline.json")["records"], seed, n_boot)
    write_csv(directory / "baseline_summary.csv", baseline)
    patches = read_patches(directory)
    if not patches:
        plots(directory, baseline, [], {})
        print(f"Baseline analysis saved to {directory}")
        return
    config = read_json(directory / "patch_config.json")
    actual = sorted({r["layer"] for r in patches})
    expected_rows = config["selection"]["selected_cases"] * 9 * len(config["controls"])
    for layer in actual:
        if sum(r["layer"] == layer for r in patches) != expected_rows:
            raise ValueError(f"Incomplete layer {layer}")
    summary = patch_summary(patches, seed, n_boot)
    write_csv(directory / "patch_summary.csv", summary)
    results = hypotheses(patches, config, seed, n_boot)
    results["complete"] = actual == config["layers"]
    results["completed_layers"] = actual
    results["exploratory"] = config["exploratory"]
    results["selection"] = config["selection"]
    results["bootstrap_seed"] = seed
    results["bootstrap_replicates"] = n_boot
    write_json(directory / "hypotheses.json", results)
    plots(directory, baseline, summary, config)
    print(f"Analysis saved to {directory}; complete={results['complete']}, exploratory={results['exploratory']}")
