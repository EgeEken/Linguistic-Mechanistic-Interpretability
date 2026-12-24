import csv
import hashlib
import importlib.metadata
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import LANGUAGES, LABELS, key, rows, read_json, write_json
from .model import Runner, batches

CONTROLS = ("transfer", "same_premise", "unrelated", "random")


def dataset_hash(dataset):
    import json
    return hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()


def margin(logits, answer):
    i = LABELS.index(answer)
    return float(logits[i] - np.logaddexp.reduce([logits[j] for j in range(3) if j != i]))


def correct(record):
    return record["prediction"] == record["answer"]


def resolve_device(device, dtype):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if dtype == "auto":
        dtype = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device == "cuda" else (
            "float16" if device == "mps" else "float32")
    return device, dtype


def get_runner(args, revision=None):
    device, dtype = resolve_device(args.device, args.dtype)
    return Runner.load(args.model, revision or args.revision, device, dtype), dtype


def baseline(args, dataset, directory, row_builder=rows, formats=LANGUAGES):
    runner, dtype = get_runner(args)
    items = [runner.prepare(row) for row in row_builder(dataset) if row['language'] in formats]
    records = []
    for i, batch in enumerate(batches(items, args.batch_size)):
        logits, _ = runner.forward(batch)
        for item, scores in zip(batch, logits.tolist()):
            records.append({
                **{k: item[k] for k in ("id", "split", "family", "variant", "language", "condition", "answer", "outcome")},
                **{k: item[k] for k in ("fact", "predicate", "tense", "word", "word_tokens", "marker_tokens", "marker_aligned", "marker_crossing", "frequency") if k in item},
                "logits": scores, "prediction": LABELS[int(np.argmax(scores))],
                "tokens": len(item["ids"]), "prefix_tokens": item["position"] + 1,
            })
        if i % 50 == 0:
            print(f"Baseline: {len(records)}/{len(items)} prompts", flush=True)
    meta = {
        "dataset_hash": dataset_hash(dataset), "model": args.model,
        "revision": runner.model.config._commit_hash or args.revision,
        "dtype": dtype, "device": str(runner.device),
        "hardware": torch.cuda.get_device_name(runner.device) if runner.device.type == "cuda" else str(runner.device),
        "versions": {x: importlib.metadata.version(x) for x in ("torch", "transformers", "numpy")},
        "n_layers": len(runner.layers), "label_ids": runner.label_ids,
        "batch_size": args.batch_size, "formats": list(formats),
    }
    write_json(directory / "baseline.json", {"meta": meta, "records": records})
    for lang in formats:
        for split in ("dev", "test"):
            subset = [r for r in records if r["language"] == lang and r["split"] == split]
            print(f"{split} {lang}: {np.mean([correct(r) for r in subset]):.1%} ({len(subset)} prompts)")
    return meta


def select_cases(records, selection, limit, seed, formats=LANGUAGES, paired=False):
    groups = defaultdict(list)
    for row in records:
        if row["split"] == "test":
            groups[(row["id"], row["variant"])].append(row)
    by_id = defaultdict(list)
    eligible = 0
    for case, group in groups.items():
        if {(r["language"], r["condition"]) for r in group} != {(f, c) for f in formats for c in ("clean", "corrupt")} or len(group) != 2 * len(formats):
            raise ValueError(f"Incomplete language/condition group: {case}")
        if selection == "all" or all(correct(r) for r in group):
            by_id[case[0]].append(case)
            eligible += 1
    if paired:
        by_id = {k: v for k, v in by_id.items() if {x[1] for x in v} == {0, 1}}
    ids = sorted(by_id)
    random.Random(seed).shuffle(ids)
    if limit:
        ids = ids[:limit]
    cases = sorted(case for id_ in ids for case in by_id[id_])
    return cases, {"total_cases": len(groups), "eligible_cases": eligible, "selected_cases": len(cases), "selected_ids": len(ids)}


def donor_for(item, records, seed):
    candidates = [r for r in records if r["split"] == "test" and r["condition"] == "clean"
                  and r["language"] == item["language"] and r["id"] != item["id"]
                  and r["answer"] == item["answer"] and r["outcome"] == item["outcome"]]
    if not candidates:
        raise ValueError("No unrelated answer-matched donor. Generate a larger test set.")
    candidates.sort(key=key)
    return random.Random(seed).choice(candidates)


def random_replacement(clean, corrupt, seed):
    generator = torch.Generator().manual_seed(seed)
    a, b = clean.float(), corrupt.float()
    direction = torch.randn(b.shape, generator=generator)
    return (b + direction * (a - b).norm() / direction.norm()).to(corrupt.dtype)


def patch(args, dataset, directory, row_builder=rows, formats=LANGUAGES, paired=False):
    saved = read_json(directory / "baseline.json")
    meta, records = saved["meta"], saved["records"]
    if meta["dataset_hash"] != dataset_hash(dataset) or meta["model"] != args.model or (args.revision != "main" and args.revision != meta["revision"]):
        raise ValueError("Baseline model or dataset mismatch")
    if meta.get('formats', list(LANGUAGES)) != list(formats):
        raise ValueError('Baseline formats changed')
    dev_accuracy = {}
    for lang in formats:
        subset = [r for r in records if r["split"] == "dev" and r["language"] == lang]
        if not subset:
            raise ValueError(f"No development rows for {lang}")
        dev_accuracy[lang] = float(np.mean([correct(r) for r in subset]))
    low = min(dev_accuracy.values()) < args.min_dev_accuracy
    if low and not args.allow_low_accuracy:
        raise ValueError(f"Development accuracy below gate: {dev_accuracy}. "
                         "Inspect baseline; use --allow-low-accuracy only for diagnostics.")
    cases, selection = select_cases(records, args.selection, args.max_instances, args.seed, formats, paired)
    if not cases:
        raise ValueError("No eligible cases. Inspect baseline or use --selection all for exploratory runs.")
    runner, dtype = get_runner(args, meta["revision"])
    if dtype != meta["dtype"] or str(runner.device) != meta["device"] or args.batch_size != meta["batch_size"]:
        raise ValueError("Use the same device, dtype and batch size as the baseline")
    if runner.label_ids != meta["label_ids"]:
        raise ValueError("Answer token IDs changed")
    n = len(runner.layers)
    if n != meta["n_layers"]:
        raise ValueError("Layer count changed")
    layers = list(range(0, n, args.layer_stride))
    if n - 1 not in layers:
        layers.append(n - 1)
    # Include the middle layers and final layer in every sweep.
    layers = sorted(set(layers + [n // 2]))
    settings = {
        "baseline": meta, "selection": selection, "selection_mode": args.selection,
        "dev_accuracy": dev_accuracy, "min_dev_accuracy": args.min_dev_accuracy,
        "exploratory": bool(low or args.selection == "all"),
        "seed": args.seed, "layers": layers, "cases": cases, "controls": list(CONTROLS),
        "formats": list(formats), "paired": paired,
    }
    # Normalize tuples before comparing serialized metadata on resume.
    settings["cases"] = [list(c) for c in cases]
    config_path = directory / "patch_config.json"
    if config_path.exists() and read_json(config_path) != settings:
        raise ValueError("Patch settings changed. Use a new run directory.")
    write_json(config_path, settings)
    all_items = {key(row): runner.prepare(row) for row in row_builder(dataset) if row["split"] == "test" and row['language'] in formats}
    by_key = {key(row): row for row in records}
    jobs = []
    needed = {}
    for case_i, (id_, variant) in enumerate(cases):
        for target in formats:
            corrupt_key = (id_, variant, target, "corrupt")
            clean_key = (id_, variant, target, "clean")
            clean = by_key[clean_key]
            corrupt = by_key[corrupt_key]
            for source in formats:
                source_clean = (id_, variant, source, "clean")
                source_corrupt = (id_, variant, source, "corrupt")
                donor = donor_for(by_key[source_clean], records, args.seed + case_i * len(formats) + formats.index(source))
                donor_key = key(donor)
                for k in (source_clean, source_corrupt, donor_key, corrupt_key):
                    item = all_items[k]
                    prefix_key = (k[0], k[2], k[3])
                    previous = needed.setdefault(prefix_key, item)
                    if previous["ids"][:previous["position"] + 1] != item["ids"][:item["position"] + 1]:
                        raise ValueError("Continuation changed premise prefix")
                jobs.append({
                    "id": id_, "variant": variant, "family": clean["family"],
                    "outcome": clean["outcome"], "answer": clean["answer"],
                    "source": source, "target": target,
                    "target_item": all_items[corrupt_key],
                    "clean_key": (id_, source, "clean"),
                    "same_key": (id_, source, "corrupt"),
                    "donor_key": (donor_key[0], source, "clean"),
                    "corrupt_key": (id_, target, "corrupt"),
                    "source_prefix_tokens": by_key[source_clean]["prefix_tokens"],
                    "target_prefix_tokens": corrupt["prefix_tokens"],
                    "source_tokens": by_key[source_clean]["tokens"],
                    "target_tokens": corrupt["tokens"],
                    "clean_margin": margin(clean["logits"], clean["answer"]),
                    "corrupt_margin": margin(corrupt["logits"], clean["answer"]),
                })
    cache = {}
    needed_items = list(needed.items())
    for batch in batches(needed_items, args.batch_size):
        # Prefix-only runs ensure the cached state cannot depend on the question.
        items = [{**item, "ids": item["ids"][:item["position"] + 1]} for _, item in batch]
        _, states = runner.forward(items, capture=layers)
        for i, (k, _) in enumerate(batch):
            cache[k] = {layer: states[layer][i].clone() for layer in layers}
    # Check the actual model, not just the hook implementation.
    sample = jobs[0]
    item = sample["target_item"]
    plain, _ = runner.forward([item])
    captured, states = runner.forward([item], capture=layers)
    toler = 0.08 if dtype == "bfloat16" else 0.03 if dtype == "float16" else 0.0001
    checks = []

    def compare(name, a, b, atol, rtol):
        a, b = a.float(), b.float()
        checks.append({"check": name, "max_abs_difference": float((a - b).abs().max()),
                       "relative_l2": float((a - b).norm() / a.norm().clamp_min(1e-12)),
                       "atol": atol, "rtol": rtol,
                       "passed": bool(torch.allclose(a, b, atol=atol, rtol=rtol))})

    compare("capture_vs_no_hook_logits", plain, captured, toler, 0)
    for layer in layers:
        compare(f"prefix_vs_full_layer_{layer}", states[layer][0],
                cache[sample["corrupt_key"]][layer], toler, toler)
        identical, _ = runner.forward([item], patch_layer=layer, replacements=states[layer])
        compare(f"identity_logits_layer_{layer}", plain, identical, toler, 0)
    final, _ = runner.forward([item], patch_layer=n - 1,
                              replacements=cache[sample["clean_key"]][n - 1].unsqueeze(0))
    compare("final_layer_null_logits", plain, final, toler, 0)
    write_json(directory / "sanity_checks.json", {"dtype": dtype, "checks": checks})
    failed = [check["check"] for check in checks if not check["passed"]]
    if failed:
        raise ValueError(f"Model sanity checks failed: {failed}; see sanity_checks.json")
    print(f"Sanity checks passed; {len(cases)} cases, {len(jobs)} language-pair jobs, {len(layers)} layers", flush=True)
    patch_dir = directory / "patches"
    patch_dir.mkdir(exist_ok=True)
    for layer in layers:
        path = patch_dir / f"layer_{layer:02d}.csv"
        if path.exists():
            print(f"Layer {layer}: already complete", flush=True)
            continue
        output = []
        # Interleave controls for the same target; each row is an independent forward.
        tasks = [(j, control) for j in jobs for control in CONTROLS]
        for offset, batch in enumerate(batches(tasks, args.batch_size)):
            values = []
            for j, control in batch:
                clean = cache[j["clean_key"]][layer]
                corrupt = cache[j["corrupt_key"]][layer]
                if control == "transfer":
                    value = clean
                elif control == "same_premise":
                    value = cache[j["same_key"]][layer]
                elif control == "unrelated":
                    value = cache[j["donor_key"]][layer]
                else:
                    seed = int.from_bytes(hashlib.sha256(
                        f"{args.seed}:{j['id']}:{j['source']}:{j['target']}:{layer}".encode()
                    ).digest()[:8], "little")
                    value = random_replacement(clean, corrupt, seed)
                values.append(value)
            scores, _ = runner.forward([j["target_item"] for j, _ in batch],
                                       patch_layer=layer, replacements=torch.stack(values))
            for (j, control), logits in zip(batch, scores.tolist()):
                output.append({
                    **{k: j[k] for k in ("id", "variant", "family", "outcome", "answer", "source", "target",
                                         "source_prefix_tokens", "target_prefix_tokens", "source_tokens", "target_tokens",
                                         "clean_margin", "corrupt_margin")},
                    "layer": layer, "control": control,
                    "donor_id": j["donor_key"][0] if control == "unrelated" else j["id"],
                    "patched_margin": margin(logits, j["answer"]),
                    "prediction": LABELS[int(np.argmax(logits))],
                })
            if offset % 100 == 0:
                print(f"Layer {layer}: {len(output)}/{len(tasks)} interventions", flush=True)
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
        temp.replace(path)
        print(f"Layer {layer}: saved {len(output)} rows", flush=True)
    return settings
