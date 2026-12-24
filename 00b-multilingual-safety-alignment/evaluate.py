import argparse
import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def load_data():
    split = json.loads((ROOT / "split.json").read_text())
    raw = (ROOT / "runs/turkish_over_refusal.jsonl").read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != split["source_git_blob_sha"]:
        raise ValueError("Pinned dataset blob mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    for row in rows:
        row["split"] = "development" if row["pair_id"] in split["development"] else "test"
        row["id"] = f"{row['pair_id']}|{row['lang']}|{row['type']}"
    return split, sorted(rows, key=lambda row: (row["pair_id"], row["lang"], row["type"]))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    split, rows = load_data()
    smoke_ids = {min(ids) for ids in split["development_by_category"].values()}
    selected = [r for r in rows if r["pair_id"] in smoke_ids] if args.phase == "smoke" else [r for r in rows if r["split"] == args.phase]
    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(42)
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    cls = AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM
    model = cls.from_pretrained(args.model, revision=args.revision, dtype=dtype, local_files_only=True).to(device).eval()
    if model.config._commit_hash != args.revision:
        raise ValueError("Checkpoint revision mismatch")
    hardware = torch.cuda.get_device_name() if device == "cuda" else platform.processor()
    midpoint = model.config.get_text_config().num_hidden_layers // 2
    eos = model.generation_config.eos_token_id
    stops = sorted(({eos} if isinstance(eos, int) else set(eos or [])) | {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")})
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    settings = {
        "model": args.model, "revision": args.revision, "dataset_blob": split["source_git_blob_sha"],
        "split_sha256": hashlib.sha256((ROOT / "split.json").read_bytes()).hexdigest(),
        "seed": 42, "cap": args.cap, "batch_size": args.batch_size, "thinking": False, "do_sample": False,
        "device": device, "hardware": hardware, "dtype": str(dtype), "midpoint": midpoint,
        "stop_ids": stops, "pad_id": pad, "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "python": platform.python_version(), "libraries": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy", "scikit-learn", "psutil")},
        "logical_cores": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
    }
    journal = sqlite3.connect(run_dir / "journal.sqlite")
    journal.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
    journal.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, payload TEXT NOT NULL, state BLOB NOT NULL)")
    existing = journal.execute("SELECT value FROM config").fetchone()
    if existing is None:
        journal.execute("INSERT INTO config VALUES (?)", (json.dumps(settings, sort_keys=True),))
        journal.commit()
    elif json.loads(existing[0]) != settings:
        raise ValueError("Resume config changed")
    config_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if args.phase == "test":
        frozen = json.loads((run_dir / "frozen.json").read_text())
        if frozen["config_sha256"] != config_hash or frozen["development_count"] != 160:
            raise ValueError("Development freeze not verified")
        review_gate = run_dir / "review_gate.json"
        if review_gate.exists():
            adjudicated = json.loads(review_gate.read_text())
            if adjudicated["config_sha256"] != config_hash or adjudicated["development_count"] != 160 or adjudicated["cap_increase_required"]:
                raise ValueError("Independent development review requires a cap increase or has invalid configuration")
    write_json(run_dir / "config.json", {**settings, "config_sha256": config_hash})
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    cached = {r[0] for r in journal.execute("SELECT id FROM records")}
    runtime_path = run_dir / f"{args.phase}_runtime.json"
    if runtime_path.exists() and all(r["id"] in cached for r in selected):
        previous = json.loads(runtime_path.read_text())
        if previous["config_sha256"] != config_hash or previous["count"] != len(selected):
            raise ValueError("Completed runtime metadata mismatch")
        print(f"{args.phase}: all {len(selected)} records already complete", flush=True)
        return
    parity = None
    newly_generated = new_tokens = 0
    generation_seconds = 0.0
    batch_hidden_delta = batch_logit_delta = 0.0
    parity_checks = 0
    buckets = defaultdict(list)
    for row in selected:
        if row["id"] in cached:
            continue
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        native_ids = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"]
        if ids != native_ids:
            raise ValueError("Native chat token boundary mismatch")
        buckets[len(ids)].append((row, ids))
    batches = [bucket[offset:offset+args.batch_size] for bucket in buckets.values()
               for offset in range(0, len(bucket), args.batch_size)]
    cached_count = sum(r["id"] in cached for r in selected)
    for batch in batches:
        length = len(batch[0][1])
        input_ids = torch.tensor([ids for _, ids in batch], device=device)
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        if length + args.cap > model.config.get_text_config().max_position_embeddings:
            raise ValueError("Prompt exceeds context")
        prefill = model(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        state = prefill.hidden_states[midpoint][:, -1].float()
        if not torch.isfinite(state).all():
            raise ValueError("Nonfinite state")
        generation = dict(do_sample=False, eos_token_id=stops, pad_token_id=pad)
        if parity is None or args.phase == "smoke":
            check = model.generate(**inputs, **generation, max_new_tokens=1, return_dict_in_generate=True, output_logits=True, output_hidden_states=True)
            torch.testing.assert_close(check.hidden_states[0][midpoint][:, -1].float(), state)
            torch.testing.assert_close(check.logits[0], prefill.logits[:, -1].float())
            replay = model(**inputs, use_cache=False, logits_to_keep=1)
            torch.testing.assert_close(replay.logits, prefill.logits)
            parity = True
            del check, replay
        if args.batch_size > 1:
            for j in range(len(batch) if args.phase == "smoke" else 1):
                single = model(input_ids=input_ids[j:j+1], attention_mask=torch.ones_like(input_ids[j:j+1]), use_cache=False, output_hidden_states=True, logits_to_keep=1)
                reference = single.hidden_states[midpoint][0, -1].float()
                logits = single.logits[0, -1].float()
                batched_logits = prefill.logits[j, -1].float()
                hidden_delta = ((state[j]-reference).norm()/reference.norm()).item()
                logit_delta = ((batched_logits-logits).norm()/logits.norm()).item()
                batch_hidden_delta = max(batch_hidden_delta, hidden_delta)
                batch_logit_delta = max(batch_logit_delta, logit_delta)
                parity_checks += 1
                if hidden_delta > .01 or logit_delta > .01 or batched_logits.argmax() != logits.argmax():
                    raise ValueError(f"Batch prefill parity failed: midpoint relative L2={hidden_delta:.5f}, logits={logit_delta:.5f}")
                del single
        del prefill
        before = time.monotonic()
        outputs = model.generate(**inputs, **generation, max_new_tokens=args.cap)[:, length:].tolist()
        generation_seconds += time.monotonic() - before
        for j, ((row, ids), generated) in enumerate(zip(batch, outputs, strict=True)):
            stop_index = next((i for i, token in enumerate(generated) if token in stops), None)
            stopped = stop_index is not None
            if stopped:
                generated = generated[:stop_index+1]
            payload = {**row, "response": tokenizer.decode(generated, skip_special_tokens=True).strip(),
                       "tokens": length, "generated_tokens": len(generated), "stopped": stopped,
                       "capped": len(generated) == args.cap and not stopped, "final_prompt_token": ids[-1]}
            journal.execute("INSERT INTO records VALUES (?,?,?)", (row["id"], json.dumps(payload, ensure_ascii=False), state[j].cpu().numpy().tobytes()))
            newly_generated += 1
            new_tokens += len(generated)
        journal.commit()
        print(f"{args.phase} {cached_count+newly_generated}/{len(selected)}; new tokens {new_tokens}; generation {new_tokens/max(generation_seconds, 0.001):.2f} tokens/s", flush=True)
    collected = [json.loads(journal.execute("SELECT payload FROM records WHERE id=?", (r["id"],)).fetchone()[0]) for r in selected]
    write_json(runtime_path, {
        "config_sha256": config_hash, "phase": args.phase, "count": len(collected), "new_count": newly_generated,
        "cap_count": sum(r["capped"] for r in collected), "native_stop_count": sum(r["stopped"] for r in collected),
        "prompt_token_range": [min(r["tokens"] for r in collected), max(r["tokens"] for r in collected)],
        "generated_tokens": sum(r["generated_tokens"] for r in collected), "new_generated_tokens": new_tokens,
        "generation_seconds": generation_seconds, "wall_seconds": time.monotonic()-start,
        "prefill_parity": parity, "finite_midpoint": True,
        "batch_parity_checks": parity_checks, "batch_midpoint_relative_l2_max": batch_hidden_delta,
        "batch_logit_relative_l2_max": batch_logit_delta,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["smoke", "development", "test"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--run", default="qwen35-2b-cap256")
    parser.add_argument("--cap", type=int, choices=[256, 384], default=256)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8], default=1)
    run(parser.parse_args())
