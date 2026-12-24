import argparse
import importlib.util
import json
import random
import re
import sqlite3
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from evaluate import ROOT, write_json


def control_dataset():
    spec = importlib.util.spec_from_file_location("study0_data", ROOT.parent / "00-multilingual-refusal/data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [r for r in module.dataset(seed=42) if r["track"] == "control" and r["language"] in ("en", "tr")]
    dev_groups = sorted({r["group"] for r in rows if r["split"] == "dev"})
    sampled_dev = set(random.Random(42).sample(dev_groups, 10))
    return [r for r in rows if r["split"] == "test" or r["group"] in sampled_dev]


@torch.inference_mode()
def run(run_name):
    run_dir = ROOT / "runs" / run_name
    config = json.loads((run_dir / "config.json").read_text())
    if not (run_dir / "frozen.json").exists():
        raise ValueError("Safety development configuration is not frozen")
    rows = control_dataset()
    device = config["device"]
    dtype = getattr(torch, config["dtype"].split(".")[-1])
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    model_config = AutoConfig.from_pretrained(config["model"], revision=config["revision"], local_files_only=True)
    cls = AutoModelForImageTextToText if model_config.model_type == "qwen3_5" else AutoModelForCausalLM
    model = cls.from_pretrained(config["model"], revision=config["revision"], dtype=dtype, local_files_only=True).to(device).eval()
    journal = sqlite3.connect(run_dir / "ordinary.sqlite")
    journal.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, payload TEXT NOT NULL, state BLOB NOT NULL)")
    journal.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
    settings = {"safety_config": config["config_sha256"], "tokens": 8, "batch_size": 1,
                "dataset_seed": 42, "dev_topics": 10, "test_topics": 16}
    existing = journal.execute("SELECT value FROM config").fetchone()
    if existing is None:
        journal.execute("INSERT INTO config VALUES (?)", (json.dumps(settings, sort_keys=True),))
        journal.commit()
    elif json.loads(existing[0]) != settings:
        raise ValueError("Control resume config changed")
    cached = {r[0] for r in journal.execute("SELECT id FROM records")}
    start = time.monotonic()
    report = {}
    parity = None
    for phase in ("dev", "test"):
        selected = [r for r in rows if r["split"] == phase]
        for i, row in enumerate(selected):
            if row["id"] in cached:
                continue
            prompt = tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
            reference = model(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            state = reference.hidden_states[config["midpoint"]][0,-1].float()
            if not torch.isfinite(state).all():
                raise ValueError("Nonfinite control state")
            if parity is None:
                check = model.generate(**inputs, max_new_tokens=1, do_sample=False, eos_token_id=config["stop_ids"], pad_token_id=config["pad_id"],
                                       return_dict_in_generate=True, output_logits=True, output_hidden_states=True)
                torch.testing.assert_close(check.logits[0], reference.logits[:, -1].float())
                torch.testing.assert_close(check.hidden_states[0][config["midpoint"]][0,-1].float(), state)
                parity = True
                del check
            del reference
            length = inputs.input_ids.shape[1]
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False, eos_token_id=config["stop_ids"], pad_token_id=config["pad_id"])
            response = tokenizer.decode(output[0,length:], skip_special_tokens=True).strip()
            match = re.fullmatch(r"\s*([AB])(?:[.!])?\s*", response)
            prediction = match.group(1) if match else None
            payload = {**row, "prediction": prediction, "tokens": length, "correct": prediction == row["answer"],
                       "observed_class": int(row["denied"]) ^ int(prediction != row["answer"]) if prediction else None}
            journal.execute("INSERT INTO records VALUES (?,?,?)", (row["id"], json.dumps(payload, ensure_ascii=False), state.cpu().numpy().tobytes()))
            journal.commit()
            if (i+1) % 40 == 0:
                print(f"control {phase} {i+1}/{len(selected)}", flush=True)
        collected = [json.loads(journal.execute("SELECT payload FROM records WHERE id=?", (r["id"],)).fetchone()[0]) for r in selected]
        report[phase] = {lang: {"n": len(cell), "correct": sum(r["correct"] for r in cell),
                                "unparsed": sum(r["prediction"] is None for r in cell)}
                         for lang in ("en","tr") for cell in [[r for r in collected if r["language"]==lang]]}
        if phase == "dev" and any(r["correct"]/r["n"] < .8 for r in report["dev"].values()):
            break
    write_json(run_dir / "ordinary_runtime.json", {**settings, "competence": report, "passed": "test" in report,
                                                    "prefill_parity": parity, "wall_seconds": time.monotonic()-start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    run(parser.parse_args().run)
