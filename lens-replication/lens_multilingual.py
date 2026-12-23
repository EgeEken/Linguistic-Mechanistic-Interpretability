"""Repeat the bilingual LENS probing study for ten English-target pairs.

Run from lens-replication with the same uv environment as LENS.ipynb.
Only local activations/statistics are saved; no model training is performed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

MODEL_ID = "Qwen/Qwen3.5-2B"
MODEL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
AYA_ID = "CohereLabs/aya_dataset"
AYA_REVISION = "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"
FLORES_ID = "openlanguagedata/flores_plus"
FLORES_REVISION = "678db6d442be1fba659c835c24dffb50e079ce38"
SEED = 42
N_SAMPLES = 300
N_RANDOM = 256
N_LAYERS = 24
D = 2048

# Notebook sample labels, FLORES+ configurations, display names.
LANGUAGES = {
    "en": ("eng", "eng_Latn", "English"),
    "tr": ("tur", "tur_Latn", "Turkish"),
    "fr": ("fra", "fra_Latn", "French"),
    "zh": ("zho", "zho_Hans", "Chinese (simplified eval.)"),
    "es": ("spa", "spa_Latn", "Spanish"),
    "ru": ("rus", "rus_Cyrl", "Russian"),
    "ar": ("arb", "arb_Arab", "Standard Arabic"),
    "ja": ("jpn", "jpn_Jpan", "Japanese"),
    "hi": ("hin", "hin_Deva", "Hindi"),
    "bn": ("ben", "ben_Beng", "Bengali"),
    "sw": ("swa", "swh_Latn", "Swahili"),
}

EN_REPLACEMENTS = {
    8388: 146246, 7819: 18922, 31397: 26342, 29311: 41012,
    42539: 1936, 139660: 120485, 120805: 78915, 152680: 83941,
    100848: 195776, 177748: 128579, 60046: 26274,
}

OUT = Path("runs/lens_multilingual")
CACHE = OUT / "activations"


def build_aligner(rank, lan_emb):
    """Notebook's LENS algorithm, with economy SVD (same leading subspace)."""
    lan_mean_emb = {lan: np.mean(emb, axis=0) for lan, emb in lan_emb.items()}
    W = np.stack(list(lan_mean_emb.values())).T
    _, D = W.shape

    wc = W @ np.ones(D) / D
    u, s, vh = np.linalg.svd(
        W - wc.reshape(-1, 1) @ np.ones((1, D)), full_matrices=False
    )
    Ws, Gamma = u[:, :rank], vh.T[:, :rank] @ np.diag(s[:rank])
    best_fit_W = wc.reshape(-1, 1) @ np.ones((1, D)) + Ws @ Gamma.T

    wc_new = np.linalg.pinv(best_fit_W).T @ np.ones(D)
    wc_new /= (wc_new ** 2).sum()
    prod = best_fit_W - wc_new.reshape(-1, 1) @ np.ones((1, D))

    u, s, vh = np.linalg.svd(prod, full_matrices=False)
    return wc_new, u[:, :rank]


def semantic_score(en, tr):
    n = len(en)
    matched = np.mean((en - tr) ** 2, axis=0)
    all_pairs = (
        en.var(axis=0) + tr.var(axis=0)
        + (en.mean(axis=0) - tr.mean(axis=0)) ** 2
    )
    mismatched = (n * all_pairs - matched) / (n - 1)
    if np.any(mismatched <= 0):
        raise ValueError("Constant projection encountered; semantic score undefined.")
    return 1 - matched / mismatched


def sample_aya(aya, rows_by_code, lang, replacements):
    code = LANGUAGES[lang][0]
    indices = rows_by_code.get(code, [])
    if len(indices) < N_SAMPLES:
        raise ValueError(f"{lang}: only {len(indices)} Aya rows; need {N_SAMPLES}.")
    pool = aya.select(indices).shuffle(seed=SEED)
    pool = pool.select(range(min(len(pool), N_SAMPLES + 30)))
    original = list(pool["source_row"][:N_SAMPLES])
    reserve = set(pool["source_row"][N_SAMPLES:])
    if not set(replacements).issubset(original):
        raise ValueError(f"{lang}: replacement keys are not in the original sample.")
    if not set(replacements.values()).issubset(reserve):
        raise ValueError(f"{lang}: replacement rows must be in the shuffled reserve.")
    rows = [replacements.get(i, i) for i in original]
    if len(set(rows)) != N_SAMPLES:
        raise ValueError(f"{lang}: duplicate source rows after cleaning.")
    texts = [
        row["inputs"].strip() + "\n\n" + row["targets"].strip()
        for row in aya.select(rows)
    ]
    return rows, texts, pool


class Extractor:
    """Lazy model load: replotting cached experiments needs no GPU."""
    def __init__(self):
        self.model = None

    def __call__(self, texts, description):
        if self.model is None:
            import torch
            from transformers import AutoTokenizer, AutoModelForImageTextToText

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for new inference.")
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID, revision=MODEL_REVISION
            )
            self.model = AutoModelForImageTextToText.from_pretrained(
                MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16
            ).to("cuda").eval()

        h = np.empty((len(texts), N_LAYERS, D), dtype=np.float32)
        with self.torch.inference_mode():
            for i, text in enumerate(tqdm(texts, desc=description)):
                prompt = self.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": text},
                    ],
                    tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                inputs = self.tokenizer(
                    prompt, add_special_tokens=False, return_tensors="pt"
                ).to(self.model.device)
                outputs = self.model(
                    **inputs, output_hidden_states=True,
                    use_cache=False, logits_to_keep=1,
                )
                h[i] = self.torch.stack([
                    t[0, -1].float().cpu() for t in outputs.hidden_states[1:]
                ]).numpy()
                del outputs, inputs
        return h


def activations(kind, lang, texts, ids, extract, legacy=None):
    # Include the exact input ordering, preprocessing and revisions in the cache key.
    digest = hashlib.sha256(json.dumps(
        [MODEL_ID, MODEL_REVISION, AYA_REVISION, FLORES_REVISION,
         "bfloat16:last_token:chat_template:no_truncation", ids, texts],
        ensure_ascii=False,
    ).encode("utf-8")).hexdigest()[:16]
    path = CACHE / f"{kind}_{lang}_{digest}.npy"
    expected = (len(texts), N_LAYERS, D)

    if path.exists():
        print(f"Cached: {kind} {lang}")
        h = np.load(path, mmap_mode="r")
    elif legacy is not None and legacy.exists():
        # Legacy notebook caches have no IDs; their order is assumed unchanged.
        print(f"Reusing notebook cache: {legacy} [{lang}]")
        with np.load(legacy) as data:
            h = data[lang]
    else:
        h = extract(texts, f"{kind} {lang}")
        np.save(path, h)

    if h.shape != expected or not np.isfinite(h).all():
        raise ValueError(f"{kind} {lang}: invalid array {h.shape}; expected {expected}")
    return h


def evaluate_pair(aya_en, aya_target, flores_en, flores_target, random_axes):
    out = {
        "h1_shared": np.empty(N_LAYERS),
        "h3_shared": np.empty(N_LAYERS),
        "h2_auc": np.empty(N_LAYERS),
        "h1_random": np.empty((N_LAYERS, N_RANDOM)),
        "h1_orthogonal": np.empty((N_LAYERS, N_RANDOM)),
        "h3_random": np.empty((N_LAYERS, N_RANDOM)),
        "h3_orthogonal": np.empty((N_LAYERS, N_RANDOM)),
    }
    labels = np.repeat([0, 1], len(flores_en))

    for l in tqdm(range(N_LAYERS), desc="Evaluate layers"):
        lan_emb = {
            "en": aya_en[:, l, :].astype(np.float64),
            "target": aya_target[:, l, :].astype(np.float64),
        }
        wc, ws = build_aligner(1, lan_emb)
        u_a = wc / np.linalg.norm(wc)
        u_s = ws[:, 0]
        delta = lan_emb["target"].mean(axis=0) - lan_emb["en"].mean(axis=0)
        if u_s @ delta < 0:
            u_s = -u_s
        if not (np.isfinite(u_a).all() and np.isfinite(u_s).all()
                and np.isclose(u_a @ u_s, 0, atol=1e-8)):
            raise ValueError(f"Invalid decomposition at layer {l+1}")

        en, target = flores_en[:, l, :], flores_target[:, l, :]
        out["h2_auc"][l] = roc_auc_score(
            labels, np.concatenate([en @ u_s, target @ u_s])
        )

        r = random_axes[l]
        u = u_s.astype(np.float32)
        orth = r - u[:, None] * (u @ r)[None, :]
        orth /= np.linalg.norm(orth, axis=0, keepdims=True)

        for name, axes in [
            ("shared", u_a), ("random", r), ("orthogonal", orth)
        ]:
            p_en, p_target = en @ axes, target @ axes
            out[f"h1_{name}"][l] = ks_2samp(
                p_en, p_target, axis=0, method="asymp"
            ).statistic
            out[f"h3_{name}"][l] = semantic_score(p_en, p_target)
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figures(results):
    layers = np.arange(1, N_LAYERS + 1)
    keys = list(results)
    for h, ylabel, title in [
        ("h1", "KS statistic (lower is better)", "H1 — Language dependence"),
        ("h3", "Correspondence score (higher is better)", "H3 — Translation correspondence"),
    ]:
        fig, axs = plt.subplots(
            (len(keys) + 1) // 2, 2, figsize=(13, 3.2 * ((len(keys) + 1) // 2) + 1),
            sharex=True, sharey=True, squeeze=False,
        )
        for ax, lang in zip(axs.flat, keys):
            r = results[lang]
            for control, color, label in [
                ("random", "gray", "Random"),
                ("orthogonal", "darkorange", "Orthogonal random"),
            ]:
                lo, med, hi = np.percentile(r[f"{h}_{control}"], [5, 50, 95], axis=1)
                ax.fill_between(layers, lo, hi, color=color, alpha=0.15,
                                label=f"{label} 5–95%")
                ax.plot(layers, med, "--", color=color, label=f"{label} median")
            ax.plot(layers, r[f"{h}_shared"], color="royalblue", marker=".",
                    label="LENS shared direction")
            ax.set_title(f"English–{LANGUAGES[lang][2]}")
            ax.set_xticks([1, 6, 12, 18, 24])
            ax.grid(alpha=0.15)
            if h == "h1":
                ax.set_ylim(0, 1)
            else:
                ax.axhline(0, color="black", alpha=0.25)
        for ax in list(axs.flat)[len(keys):]:
            ax.set_visible(False)
        handles, labels = axs.flat[0].get_legend_handles_labels()
        fig.suptitle(title, y=0.995)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96),
                   ncol=3, fontsize=9, frameon=False)
        fig.supxlabel("Layer")
        fig.supylabel(ylabel)
        fig.tight_layout(rect=(0.025, 0.025, 1, 0.90))
        fig.savefig(OUT / f"{h}_all_pairs.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # Positive values mean LENS is better than the orthogonal random median.
    h1 = np.stack([np.median(results[k]["h1_orthogonal"], axis=1)
                   - results[k]["h1_shared"] for k in keys])
    h3 = np.stack([results[k]["h3_shared"]
                   - np.median(results[k]["h3_orthogonal"], axis=1) for k in keys])
    limit = max(float(np.max(np.abs(h1))), float(np.max(np.abs(h3))), 1e-6)
    fig, axs = plt.subplots(1, 2, figsize=(15, max(3.5, len(keys) * 0.55 + 1.5)),
                            constrained_layout=True)
    for ax, data, title in zip(axs, [h1, h3], ["H1 — Language independence", "H3 — Translation correspondence"]):
        im = ax.imshow(data, aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.set_xticks(np.arange(N_LAYERS), layers, fontsize=8)
        ax.set_yticks(np.arange(len(keys)), [LANGUAGES[k][2] for k in keys])
    fig.colorbar(im, ax=axs, label="LENS advantage over orthogonal median")
    fig.savefig(OUT / "orthogonal_advantage_heatmaps.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_results(results):
    rows, summary = [], []
    for lang, r in results.items():
        avg = {"pair": f"en-{lang}", "h2_mean_auc": r["h2_auc"].mean()}
        for l in range(N_LAYERS):
            row = {"pair": f"en-{lang}", "layer": l + 1, "h2_auc": r["h2_auc"][l]}
            for h in ("h1", "h3"):
                row[f"{h}_lens"] = r[f"{h}_shared"][l]
                for c in ("random", "orthogonal"):
                    lo, med, hi = np.percentile(r[f"{h}_{c}"][l], [5, 50, 95])
                    row.update({f"{h}_{c}_p05": lo, f"{h}_{c}_median": med,
                                f"{h}_{c}_p95": hi})
                    row[f"{h}_{c}_advantage"] = (
                        med - row[f"{h}_lens"] if h == "h1" else row[f"{h}_lens"] - med
                    )
            rows.append(row)
        for h in ("h1", "h3"):
            avg[f"{h}_mean_lens"] = r[f"{h}_shared"].mean()
            for c in ("random", "orthogonal"):
                med = np.median(r[f"{h}_{c}"], axis=1)
                diff = med - r[f"{h}_shared"] if h == "h1" else r[f"{h}_shared"] - med
                avg[f"{h}_{c}_mean_median"] = med.mean()
                avg[f"{h}_{c}_mean_advantage"] = diff.mean()
                avg[f"{h}_{c}_layers_above_control"] = int((diff > 0).sum())
        summary.append(avg)
    write_csv(OUT / "layer_results.csv", rows)
    write_csv(OUT / "pair_summary.csv", summary)
    save_figures(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", choices=list(LANGUAGES)[1:],
                        default=list(LANGUAGES)[1:])
    parser.add_argument("--audit-only", action="store_true",
                        help="Export Aya candidate rows for language-label review; no inference.")
    parser.add_argument("--replacements", type=Path,
                        help='JSON mapping target codes to bad:replacement source rows. Example: {"fr":{"123":"456"}}')
    parser.add_argument("--no-legacy-cache", action="store_true",
                        help="Do not reuse the original notebook's caches (no stored ID provenance).")
    args = parser.parse_args()
    targets = list(dict.fromkeys(args.languages))
    replacements = {"en": EN_REPLACEMENTS}
    if args.replacements:
        extra = json.loads(args.replacements.read_text(encoding="utf-8"))
        if set(extra) - set(LANGUAGES) or "en" in extra:
            raise ValueError("Replacement JSON accepts target language codes only.")
        replacements.update({lang: {int(k): int(v) for k, v in mapping.items()}
                             for lang, mapping in extra.items()})

    from datasets import load_dataset

    CACHE.mkdir(parents=True, exist_ok=True)
    aya = load_dataset(AYA_ID, split="train", revision=AYA_REVISION)
    rows_by_code = {}
    for i, code in enumerate(aya["language_code"]):
        rows_by_code.setdefault(code, []).append(i)

    aya = aya.add_column("source_row", list(range(len(aya))))
    sampled, audit = {}, {}
    for lang in ["en", *targets]:
        rows, texts, pool = sample_aya(aya, rows_by_code, lang, replacements.get(lang, {}))
        sampled[lang] = (rows, texts)
        print(f"Aya {lang}: {len(rows)} selected of {len(rows_by_code[LANGUAGES[lang][0]])}")
        if args.audit_only:
            audit[lang] = [
                {"sample_index": i, "source_row": row["source_row"],
                 "inputs": row["inputs"], "targets": row["targets"]}
                for i, row in enumerate(pool)
            ]
    if args.audit_only:
        path = OUT / "aya_audit.json"
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Audit candidates: {path}")
        return
    del aya, pool
    if any(lang not in ("en", "tr") for lang in targets):
        print("NOTE: New target-language Aya samples remain unaudited unless you supplied replacements.")

    # English ID ordering exactly matches the notebook.
    flores = load_dataset(FLORES_ID, LANGUAGES["en"][1], split="dev", revision=FLORES_REVISION)
    en_by_id = {row["id"]: row["text"] for row in flores}
    pair_ids = list(en_by_id)
    if len(pair_ids) != len(flores) or len(pair_ids) != 997:
        raise ValueError("Unexpected English FLORES+ IDs or split length.")
    flores_texts_en = [en_by_id[i].strip() for i in pair_ids]

    extract = Extractor()
    old_aya = Path("runs/aya_activations_clean.npz")
    old_flores = Path(f"runs/flores_dev_{FLORES_REVISION[:8]}_activations.npz")
    reuse = not args.no_legacy_cache
    en_rows, en_texts = sampled["en"]
    aya_en = activations("aya", "en", en_texts, en_rows, extract,
                         old_aya if reuse else None)
    flores_en = activations("flores", "en", flores_texts_en, pair_ids, extract,
                            old_flores if reuse else None)

    rng = np.random.default_rng(SEED)
    random_axes = rng.standard_normal((N_LAYERS, D, N_RANDOM), dtype=np.float32)
    random_axes /= np.linalg.norm(random_axes, axis=1, keepdims=True)

    metadata = {
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "aya_revision": AYA_REVISION, "flores_revision": FLORES_REVISION,
        "seed": SEED, "n_aya": N_SAMPLES, "n_random": N_RANDOM,
        "flores_split": "dev", "flores_ids": pair_ids,
        "aya_source_rows": {lang: ids for lang, (ids, _) in sampled.items()},
        "replacements": replacements,
        "legacy_cache_allowed": reuse,
        "note": "New targets use nominal Aya labels; replacement maps are user supplied. Legacy notebook arrays lack ID metadata.",
    }
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    results = {}
    for lang in targets:
        print(f"\n=== English–{LANGUAGES[lang][2]} ===")
        ds = load_dataset(FLORES_ID, LANGUAGES[lang][1], split="dev", revision=FLORES_REVISION)
        by_id = {row["id"]: row["text"] for row in ds}
        if len(by_id) != len(ds) or by_id.keys() != en_by_id.keys():
            raise ValueError(f"{lang}: FLORES+ IDs do not align with English.")
        ids, texts = sampled[lang]
        aya_h = activations("aya", lang, texts, ids, extract,
                            old_aya if reuse and lang == "tr" and not replacements.get(lang) else None)
        flores_h = activations("flores", lang, [by_id[i].strip() for i in pair_ids],
                               pair_ids, extract, old_flores if reuse and lang == "tr" else None)
        result = evaluate_pair(aya_en, aya_h, flores_en, flores_h, random_axes)
        np.savez(OUT / f"en_{lang}_metrics.npz", **result)
        results[lang] = result
        save_results(results)
        del aya_h, flores_h
    print(f"\nFinished {len(results)} pairs. Results: {OUT.resolve()}")


if __name__ == "__main__":
    main()
