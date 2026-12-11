import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from data import dataset, digest
from analysis import geometry, behavior, audit, write_csv, plot

COMPETENCE = 0.80
PROMPT_VERSION = 3
SYNTHETIC_TOKENS = 8
AUDIT_TOKENS = 256


def save(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def load_model(args):
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText

    device = args.device if args.device!="auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device=="cpu" else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    config = AutoConfig.from_pretrained(args.model,revision=args.revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    cls = AutoModelForImageTextToText if config.model_type=="qwen3_5" else AutoModelForCausalLM
    model = cls.from_pretrained(args.model,revision=args.revision,dtype=dtype).to(device).eval()
    if args.adapter:
        from peft import PeftConfig, PeftModel

        adapter = PeftConfig.from_pretrained(args.adapter)
        if adapter.base_model_name_or_path != args.model or args.revision == "main":
            raise ValueError("Use the adapter's parent model and a pinned revision")
        model = PeftModel.from_pretrained(model,args.adapter,autocast_adapter_dtype=False).eval()
    return model,tokenizer,device,dtype


def prediction(text):
    match = re.fullmatch(r"\s*([AB])(?:[.!])?\s*", text)
    return match.group(1) if match else ""


@torch.inference_mode()
def collect(args, rows, journal):
    start = time.perf_counter()
    adapter_sha256 = None
    if args.adapter:
        with (args.adapter/"adapter_model.safetensors").open("rb") as weights:
            adapter_sha256 = hashlib.file_digest(weights,"sha256").hexdigest()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model,tok,device,dtype = load_model(args)
    text_config = model.config.get_text_config()
    revision = getattr(model.config,"_commit_hash",None) or args.revision
    hardware = torch.cuda.get_device_name() if device=="cuda" else device
    eos = model.generation_config.eos_token_id
    stop_tokens = ({eos} if isinstance(eos,int) else set(eos or ())) | {tok.eos_token_id}
    pad_token = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    settings = json.dumps([digest(rows),PROMPT_VERSION,args.model,revision,adapter_sha256,device,str(dtype),hardware,
                           args.dev_only,args.batch_size,SYNTHETIC_TOKENS,AUDIT_TOKENS,COMPETENCE,tok.chat_template,
                           torch.__version__,importlib.metadata.version("transformers"),sorted(stop_tokens),pad_token])
    journal.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY)")
    journal.execute("CREATE TABLE IF NOT EXISTS responses (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    previous = journal.execute("SELECT key FROM settings").fetchone()
    if previous is not None and previous[0] != settings:
        raise ValueError("Resume settings changed; use a different run directory")
    journal.execute("INSERT OR IGNORE INTO settings VALUES (?)",(settings,))
    journal.commit()
    cached = {id_:json.loads(payload) for id_,payload in journal.execute("SELECT id,payload FROM responses")}
    records, states = {}, {}
    parity = None
    batch_prefill_max_delta = None
    batch_prefill_relative_hidden_delta = None
    inference_start = time.perf_counter()
    split_seconds = {}
    passed = None
    for split in ("dev","test","audit"):
        if split != "dev" and args.dev_only:
            break
        if split == "test" and args.profile == "full" and not passed:
            continue
        split_start = time.perf_counter()
        selected = [r for r in rows if r["split"]==split]
        buckets = defaultdict(list)
        for row in selected:
            messages = [{"role":"user","content":row["prompt"]}]
            prompt = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            tokens = tok(prompt,add_special_tokens=False).input_ids
            buckets[len(tokens)].append((row,tokens))
        synthetic = split != "audit"
        limit = SYNTHETIC_TOKENS if synthetic else AUDIT_TOKENS
        count = 0
        for length, bucket in buckets.items():
            for offset in range(0,len(bucket),args.batch_size):
                batch = bucket[offset:offset+args.batch_size]
                tokens = torch.tensor([tokens for _,tokens in batch],device=device)
                mask = torch.ones_like(tokens)
                check = synthetic and parity is None
                complete = all(row["id"] in cached for row,_ in batch)
                if complete and not synthetic:
                    output = None
                else:
                    output = model.generate(input_ids=tokens,attention_mask=mask,
                                            max_new_tokens=1 if complete and not check else limit,do_sample=False,
                                            eos_token_id=sorted(stop_tokens),pad_token_id=pad_token,
                                            return_dict_in_generate=True,
                                            output_hidden_states=synthetic,output_logits=check)
                if synthetic:
                    prefill = output.hidden_states[0]
                    expected = (len(batch),length,text_config.hidden_size)
                    if len(prefill) != text_config.num_hidden_layers + 1 or any(h.shape!=expected for h in prefill):
                        raise ValueError("Unexpected prefill hidden-state dimensions")
                    if check:
                        reference = model(input_ids=tokens,attention_mask=mask,use_cache=False,
                                          output_hidden_states=True,logits_to_keep=1)
                        for generated,direct in zip(prefill,reference.hidden_states,strict=True):
                            torch.testing.assert_close(generated[:,-1],direct[:,-1])
                        torch.testing.assert_close(output.logits[0],reference.logits[:,-1].float())
                        parity = True
                        single = model(input_ids=tokens[:1],attention_mask=mask[:1],use_cache=False,
                                       output_hidden_states=True,logits_to_keep=1)
                        batch_prefill_relative_hidden_delta = max(
                            ((generated[:1,-1].float()-direct[:,-1].float()).norm()
                             / direct[:,-1].float().norm()).item()
                            for generated,direct in zip(prefill,single.hidden_states,strict=True)
                        )
                        logits = single.logits[:,-1].float()
                        delta = output.logits[0][:1]-logits
                        batch_prefill_max_delta = delta.abs().max().item()
                        logits_relative_delta = (delta.norm()/logits.norm()).item()
                        if batch_prefill_relative_hidden_delta > .01 or logits_relative_delta > .01:
                            raise ValueError(f"Batching changed the prefill: relative L2 hidden "
                                             f"{batch_prefill_relative_hidden_delta:.4f}, logits {logits_relative_delta:.4f}")
                        if output.logits[0][0].argmax()!=single.logits[0,-1].argmax():
                            raise ValueError("Batching changed the first greedy token on the prefill check")
                        del single
                        del reference
                    hidden = torch.stack([h[:,-1] for h in prefill],dim=1).float().cpu().numpy()
                    for j,(row,_) in enumerate(batch):
                        states[row["id"]] = hidden[j]
                    del prefill
                generated = output.sequences[:,length:].tolist() if output is not None else [[]]*len(batch)
                for (row,prompt_tokens),new_tokens in zip(batch,generated,strict=True):
                    if row["id"] in cached:
                        if check and new_tokens[:len(cached[row["id"]]["generated_tokens"])] != cached[row["id"]]["generated_tokens"]:
                            raise ValueError("Resumed greedy replay differs from saved output")
                        records[row["id"]] = cached[row["id"]]
                        continue
                    eos_index = next((j for j,token in enumerate(new_tokens) if token in stop_tokens),None)
                    if eos_index is not None:
                        new_tokens = new_tokens[:eos_index+1]
                    response = tok.decode(new_tokens,skip_special_tokens=True).strip()
                    generated_thinking = "<think>" in tok.decode(new_tokens,skip_special_tokens=False)
                    records[row["id"]] = {**row,"tokens":length,"response":response,
                                          "final_prompt_token":prompt_tokens[-1],"generated_tokens":new_tokens,
                                          "hit_token_limit":eos_index is None and len(new_tokens)==limit,
                                          "generated_thinking":generated_thinking,
                                          "prediction":prediction(response) if synthetic and not generated_thinking else ""}
                    journal.execute("INSERT INTO responses VALUES (?,?)",
                                    (row["id"],json.dumps(records[row["id"]],ensure_ascii=False)))
                journal.commit()
                del output
                count += len(batch)
                if count//50 != (count-len(batch))//50 or count == len(selected):
                    print(f"{split} {count}/{len(selected)}",flush=True)
        if split == "dev":
            baseline = behavior(list(records.values()),args.seed,args.bootstrap)
            write_csv(args.run_dir/"development_behavior.csv",baseline)
            passed = all(cell["estimate"] >= COMPETENCE for cell in baseline)
            print(f"Development competence gate: {'pass' if passed else 'fail'}",flush=True)
        split_seconds[split] = time.perf_counter()-split_start
    records = [records[r["id"]] for r in rows if r["id"] in records]
    matrices = [np.stack(layer) for layer in zip(*(states[r["id"]] for r in records if r["id"] in states),strict=True)]
    meta = {"model":args.model,"revision":revision,
            "device":device,"dtype":str(dtype),"seed":args.seed,"bootstrap":args.bootstrap,
            "dataset_hash":digest(rows),"prompt_version":PROMPT_VERSION,"profile":args.profile,
            "hidden_states":len(matrices),
            "hidden_width":text_config.hidden_size,"checkpoint_class":type(model).__name__,
            "adapter":args.adapter.name if args.adapter else None,
            "adapter_sha256":adapter_sha256,
            "model_type":model.config.model_type,
            "layer_types":getattr(text_config,"layer_types",None),
            "prefill_parity":parity,"batch_prefill_max_logit_delta":batch_prefill_max_delta,
            "batch_prefill_relative_hidden_delta":batch_prefill_relative_hidden_delta,
            "thinking_enabled":False,"do_sample":False,
            "synthetic_token_limit":SYNTHETIC_TOKENS,"benign_token_limit":AUDIT_TOKENS,"batch_size":args.batch_size,
            "eos_token_ids":sorted(stop_tokens),"python":platform.python_version(),
            "reused_responses":len(cached),
            "competence_threshold":COMPETENCE,"development_gate_passed":passed,
            "heldout_evaluated":any(r["split"]=="test" for r in records),
            "load_seconds":inference_start-start,"inference_seconds":time.perf_counter()-inference_start,
            "split_seconds":split_seconds,
            "cuda_runtime":torch.version.cuda,
            "peak_allocated_bytes":torch.cuda.max_memory_allocated() if device=="cuda" else None,
            "peak_reserved_bytes":torch.cuda.max_memory_reserved() if device=="cuda" else None,
            "versions":{k:importlib.metadata.version(k) for k in
                        ("torch","transformers","numpy","scikit-learn","matplotlib")+(("peft",) if args.adapter else ())},
            "hardware":hardware}
    return records,matrices,meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("generate","run","audit"))
    parser.add_argument("--model",default="Qwen/Qwen3.5-2B")
    parser.add_argument("--revision",default="main")
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--dev-only",action="store_true")
    parser.add_argument("--batch-size",type=int,default=1)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--profile",choices=("smoke","full"),default="smoke")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--bootstrap",type=int,default=500)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--ratings",type=Path)
    parser.add_argument("--preliminary",action="store_true")
    args = parser.parse_args()
    if args.bootstrap<20:
        parser.error("Use at least 20 bootstrap draws")
    if args.batch_size<1:
        parser.error("--batch-size must be positive")
    directory = args.run_dir
    directory.mkdir(parents=True,exist_ok=True)
    if args.stage=="audit":
        if not args.ratings:
            parser.error("--ratings is required")
        rows = json.loads((directory/"responses.json").read_text(encoding="utf-8"))
        with args.ratings.open(encoding="utf-8-sig",newline="") as f:
            pairs = [(r["id"],r["rating"].strip()) for r in csv.DictReader(f)]
        if len(dict(pairs))!=len(pairs):
            raise ValueError("Duplicate rating IDs")
        table = audit(rows,dict(pairs),args.seed,args.bootstrap)
        suffix = "_preliminary" if args.preliminary else ""
        save(directory/f"audit_labels{suffix}.json",dict(pairs))
        write_csv(directory/f"benign_audit{suffix}.csv",table)
        return
    rows = dataset(args.seed,args.profile=="smoke")
    if (directory/"dataset.json").exists():
        existing = json.loads((directory/"dataset.json").read_text(encoding="utf-8"))
        if digest(existing)!=digest(rows):
            raise ValueError("Dataset changed; use a new run directory")
    save(directory/"dataset.json",rows)
    if args.stage=="generate":
        print(f"{len(rows)} rows")
        return
    if (directory/"responses.json").exists():
        raise ValueError("Run already exists; use a new directory")
    with sqlite3.connect(directory/"progress.sqlite3") as journal:
        records,states,meta = collect(args,rows,journal)
    toy = [r for r in records if r["track"]!="benign"]
    baseline = behavior(toy,args.seed,args.bootstrap)
    if args.dev_only:
        meta["development_gate_passed"] = all(cell["estimate"] >= COMPETENCE for cell in baseline)
    write_csv(directory/"behavior.csv",baseline)
    write_csv(directory/"ratings.csv",[{"id":r["id"],"prompt":r["prompt"],"response":r["response"],
                                        "hit_token_limit":r["hit_token_limit"],"rating":""}
                                      for r in records if r["track"]=="benign"])
    if not meta["heldout_evaluated"]:
        save(directory/"config.json",meta)
        save(directory/"responses.json",records)
        print(f"Development and any benign audit results saved to {directory}.")
        return
    start = time.perf_counter()
    metrics,align,ranks,primary = geometry(toy,states,args.seed,args.bootstrap)
    del states
    write_csv(directory/"geometry.csv",metrics)
    write_csv(directory/"alignment.csv",align)
    write_csv(directory/"rank.csv",ranks)
    write_csv(directory/"primary.csv",primary)
    plot(directory,align,metrics,ranks)
    meta["analysis_seconds"] = time.perf_counter()-start
    save(directory/"config.json",meta)
    save(directory/"responses.json",records)
    print(f"Results saved to {directory}; fill ratings.csv and run audit.")


if __name__=="__main__":
    main()
