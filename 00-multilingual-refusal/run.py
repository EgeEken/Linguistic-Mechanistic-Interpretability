import argparse
import csv
import importlib.metadata
import json
import re
from pathlib import Path

import numpy as np
import torch

from data import dataset, digest
from analysis import geometry, behavior, audit, write_csv, plot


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
    return model,tokenizer,device,dtype


def prediction(text):
    match = re.fullmatch(r"\s*([AB])(?:[.!])?\s*", text)
    return match.group(1) if match else ""


@torch.inference_mode()
def collect(args, rows):
    model,tok,device,dtype = load_model(args)
    records, matrices = [], None
    for i,row in enumerate(rows):
        messages = [{"role":"user","content":row["prompt"]}]
        prompt = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs = tok(prompt,return_tensors="pt",add_special_tokens=False).to(device)
        if row["track"]!="benign":
            output = model(**inputs,use_cache=False,output_hidden_states=True,logits_to_keep=1)
            hidden = [h[0,-1].float().cpu().numpy() for h in output.hidden_states]
            if matrices is None:
                matrices = [[] for _ in hidden]
            if len(hidden)!=len(matrices):
                raise ValueError("Hidden-state count changed")
            for matrix,state in zip(matrices,hidden):
                matrix.append(state)
            del output
        output_ids = model.generate(**inputs,max_new_tokens=96 if row["track"]=="benign" else 8,
                                    do_sample=False,pad_token_id=tok.eos_token_id)
        response = tok.decode(output_ids[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        records.append({**row,"tokens":int(inputs["input_ids"].shape[1]),"response":response,
                        "prediction":prediction(response) if row["track"]!="benign" else ""})
        if (i+1)%50==0:
            print(f"{i+1}/{len(rows)}",flush=True)
    meta = {"model":args.model,"revision":getattr(model.config,"_commit_hash",None) or args.revision,
            "device":device,"dtype":str(dtype),"seed":args.seed,"bootstrap":args.bootstrap,
            "dataset_hash":digest(rows),"profile":args.profile,"hidden_states":len(matrices),
            "versions":{k:importlib.metadata.version(k) for k in ("torch","transformers","numpy","scikit-learn")},
            "hardware":torch.cuda.get_device_name() if device=="cuda" else device}
    return records,[np.stack(m) for m in matrices],meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("generate","run","audit"))
    parser.add_argument("--model",default="Qwen/Qwen3.5-2B")
    parser.add_argument("--revision",default="main")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--profile",choices=("smoke","full"),default="smoke")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--bootstrap",type=int,default=500)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--ratings",type=Path)
    args = parser.parse_args()
    if args.bootstrap<20:
        parser.error("Use at least 20 bootstrap draws")
    directory = args.run_dir
    directory.mkdir(parents=True,exist_ok=True)
    if args.stage=="audit":
        if not args.ratings:
            parser.error("--ratings is required")
        rows = json.loads((directory/"responses.json").read_text(encoding="utf-8"))
        with args.ratings.open(encoding="utf-8",newline="") as f:
            pairs = [(r["id"],r["rating"].strip()) for r in csv.DictReader(f)]
        if len(dict(pairs))!=len(pairs):
            raise ValueError("Duplicate rating IDs")
        table = audit(rows,dict(pairs),args.seed,args.bootstrap)
        save(directory/"audit_labels.json",dict(pairs))
        write_csv(directory/"benign_audit.csv",table)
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
    records,states,meta = collect(args,rows)
    toy = [r for r in records if r["track"]!="benign"]
    baseline = behavior(toy,args.seed,args.bootstrap)
    metrics,align,ranks = geometry(toy,states,args.seed,args.bootstrap)
    del states
    save(directory/"config.json",meta)
    save(directory/"responses.json",records)
    write_csv(directory/"behavior.csv",baseline)
    write_csv(directory/"geometry.csv",metrics)
    write_csv(directory/"alignment.csv",align)
    write_csv(directory/"rank.csv",ranks)
    write_csv(directory/"ratings.csv",[{"id":r["id"],"prompt":r["prompt"],"response":r["response"],"rating":""}
                                      for r in records if r["track"]=="benign"])
    plot(directory,align,metrics,ranks)
    print(f"Results saved to {directory}; fill ratings.csv and run audit.")


if __name__=="__main__":
    main()
