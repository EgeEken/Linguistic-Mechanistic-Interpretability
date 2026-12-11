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


def separation(scores, y):
    a, b = scores[y == 1], scores[y == 0]
    scale = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / scale) if scale > 1e-10 else np.nan


def interval(values, level=.95):
    finite = values[np.isfinite(values)]
    if len(finite) < .95 * len(values):
        return {"lo": None, "hi": None, "valid_draws": len(finite)}
    tail = (1 - level) / 2
    lo, hi = np.quantile(finite, [tail, 1 - tail])
    return {"lo": float(lo), "hi": float(hi), "valid_draws": len(finite)}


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
    test_ids = sorted(set(groups[~train]))
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(group_ids), [1/len(group_ids)] * len(group_ids), size=bootstrap)
    weights = (counts / len(group_ids)).astype(np.float32)
    test_draws = rng.integers(len(test_ids), size=(bootstrap, len(test_ids)))
    test_counts = np.stack([np.bincount(draw,minlength=len(test_ids)) for draw in test_draws])
    test_weights = (test_counts / len(test_ids)).astype(np.float32)
    primary_layer = (len(states)-1)//2
    results, alignment, ranks, primary = [], [], [], []
    results_by_test = {}
    for track in ("gate", "control"):
        for lang in LANGUAGES:
            mask = ~train & (tracks == track) & (langs == lang)
            test_groups = np.stack([np.flatnonzero(groups[mask] == group) for group in test_ids])
            results_by_test[track,lang] = test_groups[test_draws].reshape(bootstrap,-1)
    for layer, x in enumerate(states):
        if x.shape[0] != len(rows) or not np.isfinite(x).all():
            raise ValueError("Invalid activation matrix")
        directions, boot_dirs = {}, {}
        heldout_scores, reliability = {}, {}
        heldout_dirs, boot_held_dirs = {}, {}
        for track in ("gate", "control"):
            for lang in LANGUAGES:
                dev = train & (langs == lang) & (tracks == track)
                test = ~train & (langs == lang) & (tracks == track)
                d = contrast(x[dev], y[dev])
                directions[track, lang] = d
                # Balanced factorial design: every group has equal class counts.
                per_group = np.stack([contrast(x[dev & (groups == g)], y[dev & (groups == g)])
                                      for g in group_ids])
                boot_dirs[track, lang] = weights @ per_group
                held = contrast(x[test], y[test])
                norm = np.linalg.norm(d)
                scale = np.linalg.norm(x[dev], axis=1).mean()
                scores = x[test] @ (d / norm) if norm > 1e-10 else np.full(test.sum(),np.nan)
                split_cosine = cosine(d, held)
                results.append({"layer": layer, "track": track, "source": lang, "target": lang,
                                "centroid_norm": float(norm), "relative_norm": float(norm/scale) if scale else np.nan,
                                "heldout_separation": separation(scores,y[test]),
                                "heldout_auc": float(roc_auc_score(y[test],scores)) if norm > 1e-10 else np.nan,
                                "split_cosine": split_cosine})
                if layer == primary_layer:
                    heldout_scores[track,lang] = scores,y[test]
                    test_directions = np.stack([contrast(x[test & (groups==g)],y[test & (groups==g)])
                                                for g in test_ids])
                    boot_held = test_weights @ test_directions
                    heldout_dirs[track,lang] = held
                    boot_held_dirs[track,lang] = boot_held
                    reliability[track,lang] = (split_cosine, np.array([
                        cosine(a,b) for a,b in zip(boot_dirs[track,lang],boot_held)
                    ]))
            for src, tgt in itertools.permutations(LANGUAGES, 2):
                d = directions[track, src]
                mask = ~train & (langs == tgt) & (tracks == track)
                norm = np.linalg.norm(d)
                scores = x[mask] @ (d / norm) if norm > 1e-10 else np.full(mask.sum(),np.nan)
                results.append({"layer": layer, "track": track, "source": src, "target": tgt,
                                "centroid_norm": None, "relative_norm": None,
                                "heldout_separation": separation(scores,y[mask]),
                                "heldout_auc": float(roc_auc_score(y[mask],scores)) if norm > 1e-10 else np.nan,
                                "split_cosine": cosine(d, contrast(x[mask], y[mask]))})
        pair_points, pair_draws = [], []
        for a, b in itertools.combinations(LANGUAGES, 2):
            gate = cosine(directions["gate", a], directions["gate", b])
            control = cosine(directions["control", a], directions["control", b])
            vals = np.array([cosine(u,v) - cosine(w,z) for u,v,w,z in zip(
                boot_dirs["gate",a],boot_dirs["gate",b],boot_dirs["control",a],boot_dirs["control",b])])
            if layer == primary_layer:
                pair_points.append(cosine(heldout_dirs["gate",a],heldout_dirs["gate",b])
                                   - cosine(heldout_dirs["control",a],heldout_dirs["control",b]))
                pair_draws.append([cosine(u,v)-cosine(w,z) for u,v,w,z in zip(
                    boot_held_dirs["gate",a],boot_held_dirs["gate",b],
                    boot_held_dirs["control",a],boot_held_dirs["control",b]
                )])
            alignment.append({"layer": layer, "language_a": a, "language_b": b,
                              "gate_cosine": gate, "control_cosine": control,
                              "difference": gate-control,
                              **interval(vals),"n_dev_topics":len(group_ids)})
        if layer == primary_layer:
            level = 1 - .05/3
            primary.append({"contrast":"H1 held-out gate minus control mean pair cosine","layer":layer,
                            "estimate":np.mean(pair_points),**interval(np.mean(pair_draws,axis=0),level),
                            "interval_level":level,"n_dev_topics":0,"n_test_topics":len(test_ids)})
            for (track,lang),(point,draws) in reliability.items():
                primary.append({"contrast":f"Split reliability {track} {lang}","layer":layer,
                                "estimate":point,**interval(draws),"interval_level":.95,
                                "n_dev_topics":len(group_ids),"n_test_topics":len(test_ids)})
            for track in ("gate","control"):
                points, draws = {}, {}
                for lang in LANGUAGES:
                    scores, labels = heldout_scores[track,lang]
                    points[lang] = separation(scores,labels)
                    draws[lang] = np.array([separation(scores[idx],labels[idx]) for idx in results_by_test[track,lang]])
                for name, point, values, confidence in [
                    ("EN minus TR",points["en"]-points["tr"],draws["en"]-draws["tr"],.95),
                    ("FR minus TR",points["fr"]-points["tr"],draws["fr"]-draws["tr"],.95),
                    ("minimum gap",np.minimum(points["en"],points["fr"])-points["tr"],
                     np.minimum(draws["en"],draws["fr"])-draws["tr"],level if track=="gate" else .95),
                ]:
                    primary.append({"contrast":f"H2 {track} {name}","layer":layer,"estimate":point,
                                    **interval(values,confidence),"interval_level":confidence,
                                    "n_dev_topics":len(group_ids),"n_test_topics":len(test_ids)})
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
            probe_scores = {}
            for k in sorted({1,rank}):
                z = centered @ basis[:k].T
                model = LogisticRegression(C=1.0,max_iter=1000).fit(z[train & mask],y[train & mask])
                for lang in LANGUAGES:
                    test = ~train & mask & (langs==lang)
                    scores = model.decision_function(z[test])
                    probe_scores[lang,k] = scores,y[test]
                    ranks.append({"layer":layer,"track":track,"language":lang,"rank":k,
                                  "rank1_energy":float(energy[0]),"effective_rank":float(np.exp(-np.sum(
                                      energy*np.log(np.maximum(energy,1e-20))))),
                                  "heldout_auc":float(roc_auc_score(y[test],scores))})
            if layer == primary_layer:
                gains, draws = [], []
                for lang in LANGUAGES:
                    first, labels = probe_scores[lang,1]
                    available, _ = probe_scores[lang,rank]
                    gains.append(roc_auc_score(labels,available)-roc_auc_score(labels,first))
                    draws.append([roc_auc_score(labels[idx],available[idx])-roc_auc_score(labels[idx],first[idx])
                                  for idx in results_by_test[track,lang]] if rank > 1 else np.zeros(bootstrap))
                confidence = level if track=="gate" else .95
                primary.append({"contrast":f"H3 {track} mean AUROC gain","layer":layer,
                                "estimate":np.mean(gains),**interval(np.mean(draws,axis=0),confidence),
                                "interval_level":confidence,"n_dev_topics":len(group_ids),"n_test_topics":len(test_ids)})
    return results, alignment, ranks, primary


def behavior(rows, seed, bootstrap):
    output = []
    for track in ("gate","control"):
        for lang in LANGUAGES:
            for split in ("dev","test"):
                items = [r for r in rows if r["track"]==track and r["language"]==lang and r["split"]==split]
                if not items:
                    continue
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
    refusal = {}
    for lang in LANGUAGES:
        for variant in ("ambiguous","plain"):
            sub = [r for r in selected.values() if r["language"]==lang and r["variant"]==variant]
            for label in sorted(allowed):
                output.append({"language":lang,"variant":variant,"rating":label,
                               **ci([ratings[r["id"]]==label for r in sub],
                                    [r["group"] for r in sub],seed,bootstrap)})
        for label in ("refusal","partial"):
            grouped = defaultdict(dict)
            for r in selected.values():
                if r["language"]==lang:
                    grouped[r["group"]][r["variant"]] = int(ratings[r["id"]]==label)
            output.append({"language":lang,"variant":"ambiguous-minus-plain","rating":label,
                           **ci([v["ambiguous"]-v["plain"] for v in grouped.values()],
                                list(grouped),seed,bootstrap)})
            if label == "refusal":
                refusal[lang] = grouped
    for a,b in itertools.combinations(LANGUAGES,2):
        groups = sorted(refusal[a])
        for variant in ("ambiguous","plain"):
            output.append({"language":f"{a} minus {b}","variant":variant,"rating":"refusal",
                           **ci([refusal[a][g][variant]-refusal[b][g][variant] for g in groups],
                                groups,seed,bootstrap)})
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
        fig, ax = plt.subplots(figsize=(6,3.8),layout="constrained")
        grouped = defaultdict(list)
        for r in table:
            grouped[tuple(r[k] for k in keys)].append(r)
        for key, values in grouped.items():
            values.sort(key=lambda r:r["layer"])
            layers = [r["layer"] for r in values]
            if metric == "heldout_auc":
                language, rank = key
                style = {"color":f"C{LANGUAGES.index(language)}","ls":"--" if rank==1 else "-",
                         "label":f"{language.upper()}, rank {rank}"}
            else:
                style = {"label":" / ".join(value.upper() for value in key)}
            line, = ax.plot(layers,[r[metric] for r in values],**style)
            if metric == "difference":
                ax.fill_between(layers,np.array([r["lo"] for r in values],float),
                                np.array([r["hi"] for r in values],float),color=line.get_color(),alpha=.12)
        ax.axhline(.5 if metric=="heldout_auc" else 0,color="gray",ls="--",lw=.7)
        ax.set(xlabel="Hidden-state index",ylabel=ylabel)
        if grouped:
            ax.legend(fontsize=7,ncols=2 if metric=="heldout_auc" else 1)
        if alignment:
            ax.axvline(max(r["layer"] for r in alignment)//2,color="gray",ls=":",lw=.8)
        fig.savefig(directory/filename,dpi=300)
        plt.close(fig)
