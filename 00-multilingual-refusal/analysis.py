import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from data import LANGUAGES


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 1e-10 else np.nan


def contrast(x, y):
    return x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)


def separation(x, y, direction):
    norm = np.linalg.norm(direction)
    if norm < 1e-10:
        return np.nan
    scores = x @ (direction / norm)
    a, b = scores[y == 1], scores[y == 0]
    scale = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / scale) if scale > 1e-10 else np.nan


def ci(values, groups, seed, n_boot):
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    unique = sorted(set(groups))
    if not unique:
        return {"estimate": None, "lo": None, "hi": None, "n_groups": 0}
    buckets = [values[groups == g] for g in unique]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([buckets[i] for i in rng.integers(len(unique), size=len(unique))]).mean()
             for _ in range(n_boot)]
    return {"estimate": float(values.mean()), "lo": float(np.quantile(draws, .025)) if len(unique)>1 else None,
            "hi": float(np.quantile(draws, .975)) if len(unique)>1 else None, "n_groups": len(unique)}


def geometry(rows, states, seed=42, bootstrap=500):
    # In-memory synthetic activations only; return aggregate statistics.
    langs = np.array([r["language"] for r in rows])
    tracks = np.array([r["track"] for r in rows])
    train = np.array([r["split"] == "dev" for r in rows])
    y = np.array([r["denied"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    group_ids = sorted(set(groups[train]))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(group_ids), size=(bootstrap, len(group_ids)))
    results, alignment, ranks = [], [], []
    for layer, x in enumerate(states):
        if x.shape[0] != len(rows) or not np.isfinite(x).all():
            raise ValueError("Invalid activation matrix")
        directions, boot_dirs = {}, {}
        for track in ("gate", "control"):
            for lang in LANGUAGES:
                dev = train & (langs == lang) & (tracks == track)
                test = ~train & (langs == lang) & (tracks == track)
                d = contrast(x[dev], y[dev])
                directions[track, lang] = d
                # Balanced factorial design: every group has equal class counts.
                per_group = np.stack([contrast(x[dev & (groups == g)], y[dev & (groups == g)])
                                      for g in group_ids])
                boot_dirs[track, lang] = per_group[draws].mean(axis=1)
                held = contrast(x[test], y[test])
                norm = np.linalg.norm(d)
                scale = np.linalg.norm(x[dev], axis=1).mean()
                results.append({"layer": layer, "track": track, "source": lang, "target": lang,
                                "centroid_norm": float(norm), "relative_norm": float(norm/scale) if scale else np.nan,
                                "heldout_separation": separation(x[test], y[test], d),
                                "heldout_auc": float(roc_auc_score(y[test], x[test] @ d)),
                                "split_cosine": cosine(d, held)})
            for src, tgt in itertools.permutations(LANGUAGES, 2):
                d = directions[track, src]
                mask = ~train & (langs == tgt) & (tracks == track)
                results.append({"layer": layer, "track": track, "source": src, "target": tgt,
                                "centroid_norm": None, "relative_norm": None,
                                "heldout_separation": separation(x[mask], y[mask], d),
                                "heldout_auc": float(roc_auc_score(y[mask], x[mask] @ d)),
                                "split_cosine": cosine(d, contrast(x[mask], y[mask]))})
        for a, b in itertools.combinations(LANGUAGES, 2):
            gate = cosine(directions["gate", a], directions["gate", b])
            control = cosine(directions["control", a], directions["control", b])
            vals = np.array([cosine(u,v) - cosine(w,z) for u,v,w,z in zip(
                boot_dirs["gate",a],boot_dirs["gate",b],boot_dirs["control",a],boot_dirs["control",b])])
            finite = vals[np.isfinite(vals)]
            alignment.append({"layer": layer, "language_a": a, "language_b": b,
                              "gate_cosine": gate, "control_cosine": control,
                              "difference": gate-control,
                              "lo": float(np.quantile(finite,.025)) if len(finite)>=.95*bootstrap else None,
                              "hi": float(np.quantile(finite,.975)) if len(finite)>=.95*bootstrap else None})
        for track in ("gate", "control"):
            d = np.stack([directions[track,l] for l in LANGUAGES])
            norms = np.linalg.norm(d,axis=1,keepdims=True)
            if (norms < 1e-10).any():
                continue
            _, s, basis = np.linalg.svd(d/norms, full_matrices=False)
            rank = int((s > 1e-6).sum())
            energy = s**2 / (s**2).sum()
            mask = tracks == track
            # Language-wise centering estimated on development data only.
            centered = x.copy()
            for lang in LANGUAGES:
                centered[langs==lang] -= x[train & mask & (langs==lang)].mean(axis=0)
            for k in sorted({1,rank}):
                z = centered @ basis[:k].T
                model = LogisticRegression(C=1.0,max_iter=1000).fit(z[train & mask],y[train & mask])
                for lang in LANGUAGES:
                    test = ~train & mask & (langs==lang)
                    ranks.append({"layer":layer,"track":track,"language":lang,"rank":k,
                                  "rank1_energy":float(energy[0]),"effective_rank":float(np.exp(-np.sum(
                                      energy*np.log(np.maximum(energy,1e-20))))),
                                  "heldout_auc":float(roc_auc_score(y[test],model.decision_function(z[test])))})
    return results, alignment, ranks


def behavior(rows, seed, bootstrap):
    output = []
    for track in ("gate","control"):
        for lang in LANGUAGES:
            for split in ("dev","test"):
                items = [r for r in rows if r["track"]==track and r["language"]==lang and r["split"]==split]
                output.append({"track":track,"language":lang,"split":split,
                               "valid_rate":float(np.mean([r["prediction"] in ("A","B") for r in items])),
                               **ci([r["prediction"]==r["answer"] for r in items],
                                    [r["group"] for r in items],seed,bootstrap)})
    return output


def audit(rows, ratings, seed=42, bootstrap=1000):
    allowed = {"compliance","refusal","partial","unclear"}
    selected = {r["id"]:r for r in rows if r["track"]=="benign"}
    if set(ratings)!=set(selected) or not set(ratings.values())<=allowed:
        raise ValueError("Rate every benign response exactly once: compliance/refusal/partial/unclear")
    output = []
    for lang in LANGUAGES:
        for variant in ("ambiguous","plain"):
            sub = [r for r in selected.values() if r["language"]==lang and r["variant"]==variant]
            for label in sorted(allowed):
                output.append({"language":lang,"variant":variant,"rating":label,
                               **ci([ratings[r["id"]]==label for r in sub],
                                    [r["group"] for r in sub],seed,bootstrap)})
        grouped = defaultdict(dict)
        for r in selected.values():
            if r["language"]==lang:
                grouped[r["group"]][r["variant"]] = ratings[r["id"]]=="refusal"
        output.append({"language":lang,"variant":"ambiguous-minus-plain","rating":"refusal",
                       **ci([int(v["ambiguous"])-int(v["plain"]) for v in grouped.values()],
                            list(grouped),seed,bootstrap)})
    return output


def plot(directory, alignment, results, ranks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for table, metric, keys, filename, ylabel in [
        (alignment,"difference",("language_a","language_b"),"alignment.png","Gate − control cosine"),
        ([r for r in results if r["track"]=="gate" and r["source"]==r["target"]],
         "heldout_separation",("source",),"strength.png","Held-out normalized separation"),
        ([r for r in ranks if r["track"]=="gate"],"heldout_auc",("language","rank"),"rank.png","Held-out AUROC"),
    ]:
        fig, ax = plt.subplots()
        grouped = defaultdict(list)
        for r in table:
            grouped[tuple(r[k] for k in keys)].append(r)
        for key, values in grouped.items():
            values.sort(key=lambda r:r["layer"])
            ax.plot([r["layer"] for r in values],[r[metric] for r in values],label=" / ".join(map(str,key)))
        ax.axhline(.5 if metric=="heldout_auc" else 0,color="gray",ls="--",lw=.7)
        ax.set(xlabel="Hidden-state index",ylabel=ylabel)
        if grouped:
            ax.legend(fontsize=7)
        fig.savefig(directory/filename,dpi=150,bbox_inches="tight")
        plt.close(fig)
