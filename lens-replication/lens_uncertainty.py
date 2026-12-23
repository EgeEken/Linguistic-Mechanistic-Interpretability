"""Article-cluster bootstrap and token-length sensitivity for cached LENS pairs.

Place beside lens_multilingual.py and run from lens-replication.
No model forward passes; missing activation caches cause an error.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import lens_multilingual as base

OUT = base.OUT / "validation"


def article_weights(urls, n_boot, seed=base.SEED):
    _, group = np.unique(urls, return_inverse=True)
    n_groups = int(group.max()) + 1
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=n_boot
    )
    # First row = observed sample; following rows = cluster bootstrap samples.
    return np.vstack([np.ones(len(urls), dtype=np.int32), counts[:, group]]).astype(np.int32)


def weighted_ks(en, target, weights):
    """KS of the two empirical CDFs in each bootstrap sample, including ties."""
    scores = np.vstack([en, target])
    signed = np.concatenate([weights, -weights], axis=1)
    sizes = weights.sum(axis=1)
    result = np.empty((len(weights), scores.shape[1]))
    for j in range(scores.shape[1]):
        order = np.argsort(scores[:, j], kind="stable")
        values = scores[order, j]
        cdf_diff = np.cumsum(np.take(signed, order, axis=1), axis=1, dtype=np.int32)
        # Compare CDFs only after all observations with equal values are included.
        ends = np.r_[values[:-1] != values[1:], True]
        if not ends.all():
            cdf_diff = cdf_diff[:, ends]
        result[:, j] = np.maximum(cdf_diff.max(axis=1), -cdf_diff.min(axis=1)) / sizes
    return result


def weighted_auc(en, target, weights):
    order = np.argsort(en)
    lo = np.searchsorted(en[order], target, side="left")
    hi = np.searchsorted(en[order], target, side="right")
    prefix = np.column_stack([
        np.zeros(len(weights), dtype=np.int64),
        np.cumsum(weights[:, order], axis=1, dtype=np.int64)
    ])
    sizes = weights.sum(axis=1).astype(np.float64)
    return (((prefix[:, lo] + prefix[:, hi]) / 2) * weights).sum(axis=1) / sizes**2


def weighted_semantic(en, target, weights):
    """Same matched/mismatched score, computed from weighted moments."""
    # A common offset does not change distances, and improves numerical stability.
    origin = (en.mean(axis=0) + target.mean(axis=0)) / 2
    en = (en - origin).astype(np.float32)
    target = (target - origin).astype(np.float32)
    sizes = weights.sum(axis=1)
    w = weights.astype(np.float32) / sizes[:, None].astype(np.float32)
    moments = w @ np.hstack([
        en, target, en**2, target**2, (en - target)**2
    ])
    mx, my, ex2, ey2, matched = np.split(moments, 5, axis=1)
    all_pairs = ex2 + ey2 - 2 * mx * my
    mismatched = (sizes[:, None] * all_pairs - matched) / (sizes[:, None] - 1)
    if np.any(mismatched <= 0):
        raise ValueError("Degenerate projection in a bootstrap sample.")
    return 1 - matched / mismatched


def remove_length_component(projections, lengths):
    """Remove linear/quadratic log-length effects without changing language means."""
    z = np.log1p(lengths.astype(np.float64))
    design = np.column_stack([z, z**2])
    design -= design.mean(axis=0)
    beta = np.linalg.lstsq(
        design, projections - projections.mean(axis=0), rcond=None
    )[0]
    return projections - design @ beta


def token_lengths(tokenizer, texts):
    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": text},
            ],
            tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for text in texts
    ]
    return np.array([len(ids) for ids in tokenizer(
        prompts, add_special_tokens=False
    ).input_ids])


def no_inference(*args):
    raise RuntimeError("Missing cached activations. Run lens_multilingual.py for this pair first.")


def load_cached_pair_data(aya, metadata, lang, pair_ids, load_dataset):
    rows = metadata["aya_source_rows"][lang]
    aya_texts = [row["inputs"].strip() + "\n\n" + row["targets"].strip()
                 for row in aya.select(rows)]
    ds = load_dataset(
        base.FLORES_ID, base.LANGUAGES[lang][1], split="dev", revision=base.FLORES_REVISION
    )
    by_id = {row["id"]: row for row in ds}
    if len(by_id) != len(ds) or by_id.keys() != set(pair_ids):
        raise ValueError(f"{lang}: unexpected FLORES+ IDs.")
    texts = [by_id[i]["text"].strip() for i in pair_ids]
    urls = [by_id[i]["url"] for i in pair_ids]

    reuse = metadata["legacy_cache_allowed"]
    legacy_aya = (Path("runs/aya_activations_clean.npz")
                  if reuse and (lang == "en" or (lang == "tr" and not metadata["replacements"].get(lang)))
                  else None)
    legacy_flores = (Path(f"runs/flores_dev_{base.FLORES_REVISION[:8]}_activations.npz")
                     if reuse and lang in ("en", "tr") else None)
    aya_h = base.activations("aya", lang, aya_texts, rows, no_inference, legacy_aya)
    flores_h = base.activations("flores", lang, texts, pair_ids, no_inference, legacy_flores)
    return aya_h, flores_h, texts, urls


def projected_layer(aya_en, aya_target, flores_en, flores_target, random_axes, l):
    a = aya_en[:, l, :].astype(np.float64)
    b = aya_target[:, l, :].astype(np.float64)
    wc, ws = base.build_aligner(1, {"en": a, "target": b})
    u_a = wc / np.linalg.norm(wc)
    u_s = ws[:, 0]
    if u_s @ (b.mean(axis=0) - a.mean(axis=0)) < 0:
        u_s = -u_s
    if not (np.isfinite(u_a).all() and np.isfinite(u_s).all()
            and np.isclose(u_a @ u_s, 0, atol=1e-8)):
        raise ValueError(f"Invalid decomposition at layer {l+1}")
    r = random_axes[l]
    u = u_s.astype(np.float32)
    orth = r - u[:, None] * (u @ r)[None, :]
    orth /= np.linalg.norm(orth, axis=0, keepdims=True)

    en, target = flores_en[:, l, :], flores_target[:, l, :]
    # Columns: shared axis, 256 unrestricted directions, 256 orthogonal directions.
    def project(h):
        return np.column_stack([h @ u_a, h @ r, h @ orth])
    return project(en), project(target), en @ u_s, target @ u_s


def advantage(scores, higher_is_better):
    out = {}
    for control, start, end in [
        ("random", 1, 1 + base.N_RANDOM),
        ("orthogonal", 1 + base.N_RANDOM, 1 + 2 * base.N_RANDOM)
    ]:
        median = np.median(scores[:, start:end], axis=1)
        out[control] = scores[:, 0] - median if higher_is_better else median - scores[:, 0]
    return out


def evaluate(aya_en, aya_target, flores_en, flores_target,
             random_axes, weights, en_lengths, target_lengths, lang):
    n_boot = len(weights)
    effects = {k: np.empty((n_boot, base.N_LAYERS)) for k in [
        "h1_random", "h1_orthogonal", "h2_auc", "h3_random", "h3_orthogonal"
    ]}
    length_rows = []
    observed = {"h1": [], "h3": [], "h2": []}

    for l in range(base.N_LAYERS):
        print(f"{lang}: validation layer {l+1}/{base.N_LAYERS}", flush=True)
        en, target, en_specific, target_specific = projected_layer(
            aya_en, aya_target, flores_en, flores_target, random_axes, l
        )
        ks = weighted_ks(en, target, weights)
        semantic = weighted_semantic(en, target, weights)
        auc = weighted_auc(en_specific, target_specific, weights)
        effects["h2_auc"][:, l] = auc
        for h, data, higher in [("h1", ks, False), ("h3", semantic, True)]:
            for c, diff in advantage(data, higher).items():
                effects[f"{h}_{c}"][:, l] = diff
            observed[h].append(data[0])
        observed["h2"].append(auc[0])

        en_adj = remove_length_component(en, en_lengths)
        target_adj = remove_length_component(target, target_lengths)
        adjusted = base.semantic_score(en_adj, target_adj)
        raw = base.semantic_score(en, target)
        row = {"pair": f"en-{lang}", "layer": l + 1}
        for label, scores in [("raw", raw), ("adjusted", adjusted)]:
            row[f"{label}_lens"] = float(scores[0])
            for c, start, end in [
                ("random", 1, 1 + base.N_RANDOM),
                ("orthogonal", 1 + base.N_RANDOM, 1 + 2 * base.N_RANDOM)
            ]:
                median = float(np.median(scores[start:end]))
                row[f"{label}_{c}_median"] = median
                row[f"{label}_{c}_advantage"] = float(scores[0] - median)
        length_rows.append(row)

    # Sanity-check the original point estimates against the batch script outputs.
    original = base.OUT / f"en_{lang}_metrics.npz"
    if original.exists():
        with np.load(original) as f:
            for h in ("h1", "h3"):
                obs = np.array(observed[h])
                expected = np.column_stack([
                    f[f"{h}_shared"], f[f"{h}_random"], f[f"{h}_orthogonal"]
                ])
                error = float(np.max(np.abs(obs - expected)))
                print(f"{lang}: max {h} deviation from cached point estimates = {error:.6f}")
                if error > 0.003:
                    raise ValueError("Point estimates no longer match batch results; check caches.")
            np.testing.assert_allclose(observed["h2"], f["h2_auc"], atol=1e-6)
    return effects, length_rows


def interval(samples):
    return float(samples[0]), *np.percentile(samples[1:], [2.5, 97.5]).tolist()


def save_outputs(results, length_rows):
    summary, layer_rows = [], []
    for lang, effects in results.items():
        for metric, data in effects.items():
            est, lo, hi = interval(data.mean(axis=1))
            summary.append({"pair": f"en-{lang}", "metric": metric,
                            "estimate": est, "ci_low": lo, "ci_high": hi})
            for l in range(base.N_LAYERS):
                est, lo, hi = interval(data[:, l])
                layer_rows.append({"pair": f"en-{lang}", "metric": metric, "layer": l+1,
                                   "estimate": est, "ci_low": lo, "ci_high": hi})
    base.write_csv(OUT / "bootstrap_summary.csv", summary)
    base.write_csv(OUT / "bootstrap_layers.csv", layer_rows)
    base.write_csv(OUT / "length_control.csv", length_rows)

    layers = np.arange(1, base.N_LAYERS + 1)
    fig, axs = plt.subplots(len(results), 2, figsize=(13, 3.8 * len(results)),
                            sharex=True, squeeze=False)
    for i, (lang, effects) in enumerate(results.items()):
        for j, h in enumerate(("h1", "h3")):
            ax = axs[i, j]
            for c, color in [("random", "gray"), ("orthogonal", "darkorange")]:
                data = effects[f"{h}_{c}"]
                lo, hi = np.percentile(data[1:], [2.5, 97.5], axis=0)
                ax.fill_between(layers, lo, hi, color=color, alpha=0.15)
                ax.plot(layers, data[0], marker=".", color=color, label=c)
            ax.axhline(0, color="black", linewidth=1)
            ax.set_title(f"English–{base.LANGUAGES[lang][2]} — {h.upper()}")
            ax.set_ylabel("LENS advantage")
            ax.set_xticks([1, 6, 12, 18, 24])
            ax.legend()
            ax.grid(alpha=0.15)
    fig.supxlabel("Layer")
    fig.suptitle("Pointwise 95% article-bootstrap intervals")
    fig.tight_layout()
    fig.savefig(OUT / "bootstrap_advantages.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, len(results), figsize=(6.5 * len(results), 4.5),
                            squeeze=False, sharey=True)
    for ax, lang in zip(axs.flat, results):
        rows = [r for r in length_rows if r["pair"] == f"en-{lang}"]
        for condition, style in [("raw", "--"), ("adjusted", "-")]:
            for method, color, name in [
                ("lens", "royalblue", "LENS"),
                ("orthogonal_median", "darkorange", "Orthogonal median"),
                ("random_median", "gray", "Random median")
            ]:
                ax.plot(layers, [r[f"{condition}_{method}"] for r in rows],
                        linestyle=style, color=color, label=f"{name} ({condition})")
        ax.set_title(f"English–{base.LANGUAGES[lang][2]}")
        ax.axhline(0, color="black", alpha=0.3)
        ax.set_xlabel("Layer")
        ax.set_xticks([1, 6, 12, 18, 24])
        ax.grid(alpha=0.15)
    axs.flat[0].set_ylabel("Translation correspondence")
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94),
               fontsize=8, frameon=False)
    fig.suptitle("H3 — Token-length sensitivity")
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.savefig(OUT / "length_control.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", default=["tr", "fr"],
                        choices=list(base.LANGUAGES)[1:])
    parser.add_argument("--bootstrap", type=int, default=500,
                        help="Number of article-cluster bootstrap replicates.")
    args = parser.parse_args()
    if args.bootstrap < 10:
        raise ValueError("Use at least 10 resamples (500 recommended).")

    from datasets import load_dataset
    from transformers import AutoTokenizer

    metadata = json.loads((base.OUT / "run_metadata.json").read_text(encoding="utf-8"))
    for name, value in [
        ("model_revision", base.MODEL_REVISION), ("aya_revision", base.AYA_REVISION),
        ("flores_revision", base.FLORES_REVISION), ("seed", base.SEED),
        ("n_random", base.N_RANDOM), ("n_aya", base.N_SAMPLES)
    ]:
        if metadata[name] != value:
            raise ValueError(f"Metadata does not match script: {name}")
    targets = list(dict.fromkeys(args.languages))
    if not set(targets).issubset(metadata["aya_source_rows"]):
        raise ValueError("Run lens_multilingual.py for all requested languages first.")
    OUT.mkdir(parents=True, exist_ok=True)

    aya = load_dataset(base.AYA_ID, split="train", revision=base.AYA_REVISION)
    pair_ids = metadata["flores_ids"]
    aya_en, flores_en, en_texts, urls = load_cached_pair_data(
        aya, metadata, "en", pair_ids, load_dataset
    )
    if any(not url for url in urls):
        raise ValueError("Missing source article URL; cannot form article clusters.")
    weights = article_weights(urls, args.bootstrap)
    print(f"Bootstrap: {args.bootstrap} resamples, {len(set(urls))} article clusters")

    tokenizer = AutoTokenizer.from_pretrained(base.MODEL_ID, revision=base.MODEL_REVISION)
    en_lengths = token_lengths(tokenizer, en_texts)
    rng = np.random.default_rng(base.SEED)
    random_axes = rng.standard_normal(
        (base.N_LAYERS, base.D, base.N_RANDOM), dtype=np.float32
    )
    random_axes /= np.linalg.norm(random_axes, axis=1, keepdims=True)

    results, length_rows = {}, []
    for lang in targets:
        aya_target, flores_target, target_texts, target_urls = load_cached_pair_data(
            aya, metadata, lang, pair_ids, load_dataset
        )
        if target_urls != urls:
            raise ValueError(f"{lang}: source articles do not align with English.")
        target_lengths = token_lengths(tokenizer, target_texts)
        effects, rows = evaluate(
            aya_en, aya_target, flores_en, flores_target,
            random_axes, weights, en_lengths, target_lengths, lang
        )
        np.savez(OUT / f"en_{lang}_bootstrap.npz", **effects)
        results[lang] = effects
        length_rows.extend(rows)
        save_outputs(results, length_rows)
        del aya_target, flores_target

    info = {
        "n_bootstrap": args.bootstrap, "seed": base.SEED,
        "article_clusters": len(set(urls)), "targets": targets,
        "note": "Percentile CIs conditional on fixed Aya-derived axes and 256 controls per family. "
                "Layer intervals are pointwise; layer-average contrasts are descriptive. "
                "Token-length adjustment is an exploratory in-sample sensitivity analysis, not a causal semantic test."
    }
    (OUT / "validation_metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Finished. Results: {OUT.resolve()}")


if __name__ == "__main__":
    main()
