from collections import defaultdict
import itertools

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from logic_study.analysis import cluster_bootstrap, group_by, write_csv
from logic_study.data import write_json
from logic_study.experiment import get_runner
from logic_study.model import batches


def capture_prefixes(runner, records, layers, batch_size):
    prepared = [runner.prepare(row) for row in records]
    unique = {}
    for row in prepared:
        k = row["id"], row["language"], row["condition"]
        previous = unique.setdefault(k, row)
        if previous["ids"][:previous["position"]+1] != row["ids"][:row["position"]+1]:
            raise ValueError("Prefix differs across continuations")
    items = list(unique.values())
    states = {layer: [] for layer in layers}
    for batch in batches(items, batch_size):
        inputs = [{**row, "ids": row["ids"][:row["position"]+1]} for row in batch]
        _, cache = runner.forward(inputs, capture=layers)
        for layer in layers:
            states[layer].append(cache[layer].float().numpy())
    return items, {layer: np.concatenate(parts) for layer, parts in states.items()}


def fit_probe(x, y):
    if len(set(y)) < 2:
        raise ValueError("Probe training requires both classes")
    scale = np.sqrt(np.mean(np.var(x, axis=0)))
    if scale < 1e-8:
        scale = 1.0
    mean = x.mean(axis=0)
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=0)
    model.fit((x-mean)/scale, y)
    return model, mean, scale


def score_probe(fit, x):
    model, mean, scale = fit
    return model.predict((x-mean)/scale)


def cosine(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-12 else 0.0


def representation_tables(items, states, formats, seed=42, n_boot=1000):
    dev = np.array([r["split"] == "dev" for r in items])
    test = ~dev
    labels = np.array([int(r["fact"] > 0) for r in items])
    languages = np.array([r["language"] for r in items])
    lookup = {(r["id"], r["language"], r["condition"]): i for i, r in enumerate(items)}
    candidates_by_key = defaultdict(list)
    for i, row in enumerate(items):
        if row["split"] == "test":
            candidates_by_key[(row["language"], row["family"], row["outcome"], row["answer"], labels[i])].append(i)
    probe_rows, sim_rows, rsa_rows, lang_rows = [], [], [], []
    for layer, matrix in states.items():
        centers = {lang: matrix[dev & (languages == lang)].mean(axis=0) for lang in formats}
        centered = np.stack([x-centers[r["language"]] for x, r in zip(matrix, items)])
        fit = fit_probe(matrix[dev], languages[dev])
        predictions = score_probe(fit, matrix[test])
        for i, pred in zip(np.flatnonzero(test), predictions):
            lang_rows.append({"id": items[i]["id"], "layer": layer, "language": str(languages[i]),
                              "prediction": str(pred), "correct": int(pred == languages[i])})
        for source in formats:
            src = dev & (languages == source)
            fit = fit_probe(matrix[src], labels[src])
            for target in formats:
                mask = test & (languages == target)
                predictions = score_probe(fit, matrix[mask])
                for i, pred in zip(np.flatnonzero(mask), predictions):
                    r = items[i]
                    probe_rows.append({"id": r["id"], "layer": layer, "source": source, "target": target,
                                       "condition": r["condition"], "label": int(labels[i]),
                                       "prediction": int(pred), "correct": int(pred == labels[i])})
                if source == target:
                    continue
                src_ids = np.flatnonzero(test & (languages == source))
                target_ids = np.flatnonzero(mask)
                matched_source, matched_target = [], []
                for i in src_ids:
                    row = items[i]
                    j = lookup[(row["id"], target, row["condition"])]
                    # Match the continuation outcome, answer label, family and polarity.
                    candidates = [k for k in candidates_by_key[(target, row["family"], items[j]["outcome"], items[j]["answer"], labels[j])]
                                  if items[k]["id"] != row["id"]]
                    if not candidates:
                        continue
                    k = min(candidates, key=lambda k: (abs(items[k]["position"]-items[j]["position"]), items[k]["id"]))
                    sim_rows.append({"id": row["id"], "layer": layer, "source": source, "target": target,
                                     "condition": row["condition"], "matched": cosine(centered[i], centered[j]),
                                     "control": cosine(centered[i], centered[k]),
                                     "length_gap": abs(items[k]["position"]-items[j]["position"])})
                    matched_source.append(i)
                    matched_target.append(j)
                # Matched-instance representational similarity of pairwise geometry.
                if len(matched_source) >= 4:
                    # Bound quadratic geometry computation; identical deterministic subset in every layer.
                    subset = np.random.default_rng(seed).choice(len(matched_source), min(256, len(matched_source)), replace=False)
                    a, b = centered[np.array(matched_source)[subset]], centered[np.array(matched_target)[subset]]
                    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
                    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
                    triu = np.triu_indices(len(a), 1)
                    va, vb = (a @ a.T)[triu], (b @ b.T)[triu]
                    corr = np.corrcoef(va, vb)[0, 1] if np.std(va) > 0 and np.std(vb) > 0 else None
                    rsa_rows.append({"layer": layer, "source": source, "target": target,
                                     "n": len(a), "rsa_pearson": None if corr is None else float(corr)})
    summary = []
    for (layer, source, target), group in sorted(group_by(probe_rows, ("layer", "source", "target")).items()):
        ci = cluster_bootstrap(group, lambda r: [r["correct"]], lambda s: float(s[0]/s[-1]), seed, n_boot)
        summary.append({"layer": layer, "source": source, "target": target,
                        "balanced_accuracy": float(balanced_accuracy_score([r["label"] for r in group],
                                                                          [r["prediction"] for r in group])), **ci})
    similarity = []
    for (layer, source, target), group in sorted(group_by(sim_rows, ("layer", "source", "target")).items()):
        ci = cluster_bootstrap(group, lambda r: [r["matched"]-r["control"]],
                               lambda s: float(s[0]/s[-1]), seed, n_boot)
        similarity.append({"layer": layer, "source": source, "target": target,
                           "mean_matched": float(np.mean([r["matched"] for r in group])),
                           "mean_control": float(np.mean([r["control"] for r in group])),
                           "mean_length_gap": float(np.mean([r["length_gap"] for r in group])), **ci})
    lang_summary = []
    for (layer,), group in sorted(group_by(lang_rows, ("layer",)).items()):
        ci = cluster_bootstrap(group, lambda r: [r["correct"]], lambda s: float(s[0]/s[-1]), seed, n_boot)
        lang_summary.append({"layer": layer, **ci})
    return {"probe_predictions": probe_rows, "probe_summary": summary,
            "similarity_pairs": sim_rows, "similarity_summary": similarity,
            "rsa": rsa_rows, "language_probe_predictions": lang_rows, "language_probe_summary": lang_summary}


def representations(args, dataset, directory, row_builder, formats, baseline_meta):
    runner, dtype = get_runner(args, baseline_meta["revision"])
    if dtype != baseline_meta["dtype"] or str(runner.device) != baseline_meta["device"]:
        raise ValueError("Match baseline device and dtype")
    n = len(runner.layers)
    layers = sorted(set(range(0, n, args.layer_stride)) | {n//2, n-1})
    # Use one continuation per instance; the premise is identical for both.
    records = [r for r in row_builder(dataset) if r["language"] in formats and r["variant"] == 0]
    items, states = capture_prefixes(runner, records, layers, args.batch_size)
    tables = representation_tables(items, states, formats, args.seed, args.bootstrap)
    for name, table in tables.items():
        write_csv(directory / f"{name}.csv", table)
    write_json(directory / "representation_config.json", {"baseline": baseline_meta, "layers": layers,
               "n_prefixes": len(items), "probe_C": 1.0, "seed": args.seed, "bootstrap": args.bootstrap})
    return tables
