import numpy as np

from logic_study.analysis import cluster_bootstrap, group_by, write_csv
from logic_study.data import write_json
from research_shared.logic_cli import read_table, transfer_contrast
from symbolic_data import SYMBOLS


def symbolic_pair(source, target):
    return (source in SYMBOLS) != (target in SYMBOLS)


def representation_hypotheses(args, saved):
    directory = args.run_dir
    mid = saved["meta"]["n_layers"]//2
    similarities = read_table(directory / "similarity_pairs.csv")
    probes = read_table(directory / "probe_predictions.csv")
    result = {"mid_layer": mid}
    relevant = [r for r in similarities if symbolic_pair(r["source"], r["target"]) and int(r["layer"]) == mid]
    result["H1_matched_minus_control"] = cluster_bootstrap(
        relevant, lambda r: [float(r["matched"])-float(r["control"])], lambda s: float(s[0]/s[-1]),
        args.seed, args.bootstrap)
    relevant = [r for r in probes if symbolic_pair(r["source"], r["target"]) and int(r["layer"]) == mid]
    for direction in ("symbol_to_natural", "natural_to_symbol"):
        subset = [r for r in relevant if (r["source"] in SYMBOLS) == (direction == "symbol_to_natural")]
        result["H2_" + direction] = cluster_bootstrap(
            subset, lambda r: [int(r["correct"])], lambda s: float(s[0]/s[-1]), args.seed, args.bootstrap)
    return result


def h3(patches, config, seed, n_boot):
    mid = config["baseline"]["n_layers"]//2
    result = {}
    for direction in ("symbol_to_natural", "natural_to_symbol"):
        relevant = [r for r in patches if r["layer"] == mid and symbolic_pair(r["source"],r["target"])
                    and (r["source"] in SYMBOLS) == (direction == "symbol_to_natural")
                    and r["control"] in ("transfer","unrelated")]
        records = []
        for key, group in group_by(relevant, ("id","source","target")).items():
            by = {(r["variant"],r["control"]): r for r in group}
            if len(by) != 4 or by[0,"transfer"]["answer"] == by[1,"transfer"]["answer"]:
                continue
            differences = [by[v,"transfer"]["effect"]-by[v,"unrelated"]["effect"] for v in (0,1)]
            records.append({"id": key[0], "minimum_advantage": min(differences),
                            "both_correct": int(all(by[v,"transfer"]["prediction"] == by[v,"transfer"]["answer"]
                                                    for v in (0,1)))})
        pairs = {(r["source"],r["target"]) for r in relevant}
        result[direction] = {
            "transfer_minus_unrelated": transfer_contrast(patches, mid, pairs, seed, n_boot),
            "paired_minimum_advantage": cluster_bootstrap(
                records, lambda r: [r["minimum_advantage"]], lambda s: float(s[0]/s[-1]), seed, n_boot),
            "paired_accuracy": cluster_bootstrap(
                records, lambda r: [r["both_correct"]], lambda s: float(s[0]/s[-1]), seed, n_boot),
        }
    return result


def analyze(args, saved, patches, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = args.run_dir
    result = representation_hypotheses(args, saved)
    probe = read_table(directory / "probe_summary.csv")
    similarity = read_table(directory / "similarity_summary.csv")
    for table, metric, name, ylabel in [
        (probe,"balanced_accuracy","cross_format_probes","Polarity probe balanced accuracy"),
        (similarity,"estimate","cross_format_similarity","Matched − unrelated cosine"),
    ]:
        if not table:
            continue
        fig, ax = plt.subplots()
        for (source,target), group in group_by(table, ("source","target")).items():
            if not symbolic_pair(source,target):
                continue
            group.sort(key=lambda r: int(r["layer"]))
            ax.plot([int(r["layer"]) for r in group], [float(r[metric]) for r in group], label=f"{source}→{target}")
        ax.axhline(.5 if metric == "balanced_accuracy" else 0, ls="--", color="gray")
        ax.set(xlabel="Layer (zero-based)", ylabel=ylabel)
        ax.legend(fontsize=6, ncol=2)
        fig.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    if patches:
        result.update({"H3": h3(patches,config,args.seed,args.bootstrap),
                       "patch_complete": config["complete"], "patch_exploratory": config["exploratory"],
                       "selection": config["selection"]})
    write_json(directory / "hypotheses.json", result)
