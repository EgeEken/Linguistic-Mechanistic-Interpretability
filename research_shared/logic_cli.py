import argparse
import csv
from pathlib import Path

import numpy as np

from logic_study.data import read_json, write_json
from logic_study.experiment import baseline, patch, dataset_hash
from logic_study.analysis import baseline_summary, patch_summary, read_patches, write_csv, cluster_bootstrap, group_by, ratio
from .representation import representations

PROFILES = {"smoke": (10, 30, 2, 14), "pilot": (60, 120, 12, 4), "full": (100, 500, 60, 1)}
QWEN = ("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-0.6B-Base")
KUMRU = "vngrs/Kumru-2B-Base"
CROISSANT = "croissantllm/CroissantLLMBase"


def common_arguments(parser, models):
    parser.add_argument("--profile", choices=PROFILES, default="pilot")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", choices=models, default=models[0])
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-dev", type=int)
    parser.add_argument("--n-test", type=int)
    parser.add_argument("--layer-stride", type=int)
    parser.add_argument("--max-instances", type=int)
    parser.add_argument("--selection", choices=("correct", "all"), default="correct")
    parser.add_argument("--min-dev-accuracy", type=float, default=0.60)
    parser.add_argument("--allow-low-accuracy", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)


def finalize(args):
    for name, default in zip(("n_dev", "n_test", "max_instances", "layer_stride"), PROFILES[args.profile]):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if min(args.batch_size, args.layer_stride, args.bootstrap, args.n_dev, args.n_test) <= 0 or args.max_instances < 0:
        raise ValueError("Invalid experiment sizes")
    if not 0 <= args.min_dev_accuracy <= 1:
        raise ValueError("Accuracy gate outside [0,1]")
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    return args


def transfer_contrast(patches, layer, pairs, seed, n_boot):
    # Transfer versus unrelated, paired by logical ID, continuation and direction.
    grouped = group_by([r for r in patches if r["layer"] == layer and (r["source"], r["target"]) in pairs
                        and r["control"] in ("transfer", "unrelated")], ("id", "variant", "source", "target"))
    records = []
    for key, group in grouped.items():
        by = {r["control"]: r for r in group}
        if len(by) == 2:
            records.append({"id": key[0], "difference": by["transfer"]["effect"]-by["unrelated"]["effect"]})
    return cluster_bootstrap(records, lambda r: [r["difference"]], lambda s: float(s[0]/s[-1]), seed, n_boot)


def summarize_logic(directory, formats, seed, n_boot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = read_json(directory / "baseline.json")
    baseline_rows = baseline_summary(saved["records"])
    write_csv(directory / "baseline_summary.csv", baseline_rows)
    overview = [r for r in baseline_rows if r["split"] == "test" and r["family"] == r["condition"] == r["outcome"] == "all"]
    fig, ax = plt.subplots()
    ax.bar([r["language"] for r in overview], [r["accuracy"] for r in overview])
    ax.set(ylim=(0, 1), ylabel="Accuracy", title="Held-out baseline")
    ax.axhline(1/3, color="gray", ls="--")
    fig.savefig(directory / "baseline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    patches = read_patches(directory)
    if not patches:
        return [], {}
    config = read_json(directory / "patch_config.json")
    layers = sorted({r["layer"] for r in patches})
    expected = config["selection"]["selected_cases"] * len(formats)**2 * len(config["controls"])
    if any(sum(r["layer"] == layer for r in patches) != expected for layer in layers):
        raise ValueError("Incomplete patch layer")
    summary = patch_summary(patches, seed, n_boot)
    write_csv(directory / "patch_summary.csv", summary)
    overall = [r for r in summary if r["family"] == "all"]
    n = len(formats)
    fig, axes = plt.subplots(n, n, figsize=(3*n, 2.5*n), sharex=True, sharey=True, squeeze=False)
    for i, source in enumerate(formats):
        for j, target in enumerate(formats):
            ax = axes[i, j]
            for control in config["controls"]:
                subset = [r for r in overall if r["source"] == source and r["target"] == target and r["control"] == control]
                y = [np.nan if r["recovery"] is None else r["recovery"] for r in subset]
                ax.plot([r["layer"] for r in subset], y, marker=".", label=control)
            ax.axhline(0, color="gray", lw=.7)
            ax.set_title(f"{source} → {target}")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(directory / "layer_transfer.png", dpi=150)
    plt.close(fig)
    mid = config["baseline"]["n_layers"]//2
    matrix = np.full((n, n), np.nan)
    for r in overall:
        if r["layer"] == mid and r["control"] == "transfer" and r["recovery"] is not None:
            matrix[formats.index(r["source"]), formats.index(r["target"])] = r["recovery"]
    if np.isfinite(matrix).any():
        fig, ax = plt.subplots()
        im = ax.imshow(matrix, cmap="coolwarm", vmin=min(0, float(np.nanmin(matrix))), vmax=max(1, float(np.nanmax(matrix))))
        ax.set(xticks=range(n), yticks=range(n), xticklabels=formats, yticklabels=formats, xlabel="Target", ylabel="Source")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.savefig(directory / "transfer_matrix.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return patches, {**config, "complete": layers == config["layers"], "completed_layers": layers}


def read_table(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def execute(args, generator, row_builder, formats, study_analysis, paired=True, probes=True):
    directory = args.run_dir
    path = directory / "dataset.json"
    if args.stage in ("generate", "run"):
        dataset = generator(args)
        if path.exists() and dataset_hash(read_json(path)) != dataset_hash(dataset):
            raise ValueError("Dataset changed; use a new run directory")
        write_json(path, dataset)
        print(f"Dataset: {len(dataset['instances'])} instances; formats={formats}", flush=True)
    if args.stage == "generate":
        return
    dataset = read_json(path)
    base_path = directory / "baseline.json"
    if args.stage in ("run", "baseline") and not base_path.exists():
        baseline(args, dataset, directory, row_builder, formats)
    saved = read_json(base_path)
    meta = saved["meta"]
    if meta["dataset_hash"] != dataset_hash(dataset) or meta["model"] != args.model or meta.get("formats") != list(formats):
        raise ValueError("Existing baseline does not match requested dataset, model or formats")
    if args.revision != "main" and meta["revision"] != args.revision:
        raise ValueError("Model revision changed")
    if args.stage in ("run", "baseline", "analyze"):
        patches, config = summarize_logic(directory, formats, args.seed, args.bootstrap)
        study_analysis(args, saved, patches, config)
    if args.stage in ("run", "representations") and probes:
        representations(args, dataset, directory, row_builder, formats, meta)
    if args.stage in ("run", "patch"):
        patch(args, dataset, directory, row_builder, formats, paired=paired)
    if args.stage in ("run", "representations", "patch"):
        patches, config = summarize_logic(directory, formats, args.seed, args.bootstrap)
        study_analysis(args, saved, patches, config)
