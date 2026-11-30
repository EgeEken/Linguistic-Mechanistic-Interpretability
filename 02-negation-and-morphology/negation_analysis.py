import numpy as np

from logic_study.analysis import cluster_bootstrap, group_by, ratio, write_csv
from logic_study.data import read_json, write_json
from research_shared.logic_cli import transfer_contrast, read_table


def regression_rows(records):
    # Use only negative verbal-suffix propositions. Both continuations stay in the ID cluster.
    return [r for r in records if r["split"] == "test" and r["language"] == "tr_suffix"
            and r["fact"] < 0 and "marker_crossing" in r]


def regression_design(records):
    predicates = sorted({r["predicate"] for r in records})
    families = sorted({r["family"] for r in records})
    x = np.array([[1, r["word_tokens"], r["marker_crossing"], r["frequency"],
                   len(r["word"]), r["tokens"], int(r["tense"] == "habitual"),
                   *[int(r["predicate"] == p) for p in predicates[1:]],
                   *[int(r["family"] == f) for f in families[1:]]] for r in records], dtype=float)
    y = np.array([int(r["prediction"] != r["answer"]) for r in records], dtype=float)
    return x, y


def coefficients(x, y):
    # Check whether the fragmentation coefficients are individually identifiable.
    if not len(x):
        return [None, None]
    out = []
    for j in (1, 2):
        nuisance = np.delete(x, j, axis=1)
        residual = x[:, j] - nuisance @ np.linalg.lstsq(nuisance, x[:, j], rcond=None)[0]
        if residual @ residual < 1e-8:
            out.append(None)
        else:
            out.append(float(residual @ y / (residual @ residual)))
    return out


def regression(records, seed, n_boot):
    if not records:
        return {"n": 0, "word_tokens": None, "marker_crossing": None}
    x, y = regression_design(records)
    groups = group_by([{"id": r["id"], "i": i} for i, r in enumerate(records)], ("id",))
    indices = [[r["i"] for r in group] for group in groups.values()]
    rng = np.random.default_rng(seed)
    estimates = coefficients(x, y)
    samples = []
    for _ in range(n_boot):
        idx = np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])
        samples.append(coefficients(x[idx], y[idx]))
    output = {"n": len(records), "n_ids": len(indices), "n_predicates": len({r["predicate"] for r in records}),
              "metric": "linear probability of error; conditional associations, not tokenizer causality"}
    for j, name in enumerate(("word_tokens", "marker_crossing")):
        values = [s[j] for s in samples if s[j] is not None]
        ci = np.quantile(values, [.025, .975]).tolist() if len(values) >= .95*n_boot and len(indices) > 1 else [None, None]
        output[name] = {"estimate": estimates[j], "lo": ci[0], "hi": ci[1]}
    return output


def compare(args, saved):
    other = read_json(args.compare / "baseline.json")
    if saved["meta"]["dataset_hash"] != other["meta"]["dataset_hash"]:
        raise ValueError("Compare identical generated datasets")
    if saved["meta"]["model"] == other["meta"]["model"]:
        raise ValueError("H3 comparison requires different checkpoints")
    # Same logical examples; tokenizer-specific regressors remain different by design.
    keys = lambda r: (r["id"], r["variant"], r["condition"])
    left, right = regression_rows(saved["records"]), regression_rows(other["records"])
    match = {keys(r) for r in left} & {keys(r) for r in right}
    left, right = sorted([r for r in left if keys(r) in match], key=keys), sorted([r for r in right if keys(r) in match], key=keys)
    if not match:
        raise ValueError("No shared negative Turkish examples")
    x, y = regression_design(left)
    z, w = regression_design(right)
    groups = group_by([{"id": r["id"], "i": i} for i, r in enumerate(left)], ("id",))
    indices = [[r["i"] for r in group] for group in groups.values()]
    rng = np.random.default_rng(args.seed)
    def contrast(idx):
        a, b = coefficients(x[idx], y[idx]), coefficients(z[idx], w[idx])
        return [u-v if u is not None and v is not None else None for u, v in zip(a, b)]
    estimate = contrast(np.arange(len(left)))
    samples = [contrast(np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))]))
               for _ in range(args.bootstrap)]
    output = {"left": saved["meta"]["model"], "right": other["meta"]["model"],
              "contrast": "left error slope minus right error slope", "n": len(left), "n_ids": len(indices)}
    for j, name in enumerate(("word_tokens", "marker_crossing")):
        valid = [s[j] for s in samples if s[j] is not None]
        ci = np.quantile(valid, [.025, .975]).tolist() if len(valid) >= .95*args.bootstrap and len(indices)>1 else [None,None]
        output[name] = {"estimate": estimate[j], "lo": ci[0], "hi": ci[1]}
    write_json(args.run_dir / "model_comparison.json", output)


def analyze(args, saved, patches, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = saved["records"]
    neg = regression_rows(records)
    write_json(args.run_dir / "fragmentation_regression.json", regression(neg, args.seed, args.bootstrap))
    grouped = group_by([r for r in records if r["split"] == "test"], ("language", "tense"))
    output = []
    for (fmt, tense), group in sorted(grouped.items()):
        for polarity in (-1, 1):
            subset = [r for r in group if r["fact"]*polarity > 0]
            if not subset:
                continue
            ci = cluster_bootstrap(subset, lambda r: [int(r["prediction"] == r["answer"])],
                                   lambda s: float(s[0]/s[-1]), args.seed, args.bootstrap)
            output.append({"language": fmt, "tense": tense, "polarity": polarity, **ci})
    write_csv(args.run_dir / "polarity_accuracy.csv", output)
    if neg:
        fig, ax = plt.subplots()
        by = group_by(neg, ("word_tokens",))
        xs = sorted(by)
        ax.bar([str(k[0]) for k in xs], [np.mean([r["prediction"] != r["answer"] for r in by[k]]) for k in xs])
        ax.set(xlabel="Tokens overlapping negative verb", ylabel="Error rate", ylim=(0,1))
        fig.savefig(args.run_dir / "fragmentation.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    probe = read_table(args.run_dir / "probe_summary.csv")
    if probe:
        fig, ax = plt.subplots()
        for key, group in group_by(probe, ("source","target")).items():
            if key[0] == "tr_suffix" or key[0] == key[1]:
                group.sort(key=lambda r: int(r["layer"]))
                ax.plot([int(r["layer"]) for r in group], [float(r["balanced_accuracy"]) for r in group],
                        label=" → ".join(key))
        ax.axhline(.5, ls="--", color="gray")
        ax.set(xlabel="Layer", ylabel="Polarity probe balanced accuracy", ylim=(0,1))
        ax.legend(fontsize=7)
        fig.savefig(args.run_dir / "polarity_probes.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    if patches:
        n = config["baseline"]["n_layers"]
        formats = config["formats"]
        result = {"complete": config["complete"], "exploratory": config["exploratory"],
                  "selection": config["selection"], "mid_layer": n//2, "contrasts": {}}
        for target in formats:
            if target == "tr_suffix":
                continue
            pairs = {("tr_suffix", target), (target, "tr_suffix")}
            for layer in [x for x in config["completed_layers"] if x < n/4 or x == n//2]:
                result["contrasts"][f"tr_suffix-{target}-L{layer}"] = transfer_contrast(
                    patches, layer, pairs, args.seed, args.bootstrap)
        # Cross/within recovery ratios use the same target and underlying examples.
        ratios = []
        selected = [r for r in patches if r["control"] == "transfer"]
        for (layer, source, target), group in group_by(selected, ("layer","source","target")).items():
            if source == target:
                continue
            diagonal = {(r["id"],r["variant"]): r for r in selected
                        if r["layer"] == layer and r["source"] == r["target"] == target}
            paired = [{"id": r["id"], "cross": r["effect"], "within": diagonal[(r["id"],r["variant"])]["effect"]}
                      for r in group if (r["id"],r["variant"]) in diagonal]
            ci = cluster_bootstrap(paired, lambda r: [r["cross"],r["within"]],
                                   lambda s: ratio(s[0], s[1]), args.seed, args.bootstrap)
            ratios.append({"layer": layer,"source": source,"target": target,**ci})
        write_csv(args.run_dir / "cross_within_ratio.csv", ratios)
        result["H1"] = "Inspect early/middle cross-within ratios (candidate equivalence interval [0.8, 1.2]), same-premise and unrelated controls; contrast Turkish constructions separately."
        result["H2"] = "fragmentation_regression.json"
        write_json(args.run_dir / "hypotheses.json", result)
    if args.compare:
        compare(args, saved)
