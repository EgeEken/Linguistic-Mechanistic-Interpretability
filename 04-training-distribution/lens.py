import csv
import hashlib
import importlib.metadata
import itertools
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from logic_study.analysis import cluster_bootstrap, group_by, write_csv
from logic_study.data import read_json, write_json
from logic_study.experiment import resolve_device
from logic_study.model import batches
from research_shared.representation import fit_probe, score_probe, cosine

LANG_NAMES = {"en": {"en": "English", "fr": "French", "tr": "Turkish"},
              "fr": {"en": "anglais", "fr": "français", "tr": "turc"},
              "tr": {"en": "İngilizce", "fr": "Fransızca", "tr": "Türkçe"}}
PAIRS = ("en-tr", "en-fr")


def lexical_data(seed, path=None):
    path = path or Path(__file__).with_name("lexicon.tsv")
    with path.open(encoding="utf-8", newline="") as f:
        concepts = list(csv.DictReader(f, delimiter="\t"))
    ids = list(range(len(concepts)))
    random.Random(seed).shuffle(ids)
    dev = set(ids[:len(ids)//3])
    return {"version": 1, "seed": seed, "lexicon_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "concepts": [{"id": f"lex-{i:03d}", "split": "dev" if i in dev else "test", **c}
                         for i, c in enumerate(concepts)]}


def prompt(source, target, word, split):
    target_name = LANG_NAMES[source][target]
    if source == "en":
        return (f"Translate '{word}' into {target_name}:" if split == "dev" else
                f"The {target_name} word for '{word}' is:")
    if source == "fr":
        return (f"Traduis « {word} » en {target_name} :" if split == "dev" else
                f"Le mot en {target_name} pour « {word} » est :")
    return (f"'{word}' kelimesini {target_name} diline çevir:" if split == "dev" else
            f"'{word}' kelimesinin {target_name} karşılığı:")


def prepare_examples(tokenizer, data, pairs):
    records, exclusions = [], []
    for c in data["concepts"]:
        for pair in pairs:
            other = pair.split("-")[1]
            for source, target in (("en", other), (other, "en")):
                row = {"id": c["id"], "split": c["split"], "pair": pair,
                       "source": source, "target": target, "en": c["en"], "other": c[other]}
                reason = None
                if c["en"] == c[other]:
                    reason = "identical_surface"
                content = prompt(source,target,c[source],c["split"])
                prior = prompt(source,target,"...",c["split"])
                ids = tokenizer.encode(content, add_special_tokens=False)
                prior_ids = tokenizer.encode(prior, add_special_tokens=False)
                tokens = []
                for word in (c["en"],c[other]):
                    a = tokenizer.encode(content+" "+word, add_special_tokens=False)
                    b = tokenizer.encode(prior+" "+word, add_special_tokens=False)
                    if a[:len(ids)] != ids or b[:len(prior_ids)] != prior_ids or len(a)!=len(ids)+1 or len(b)!=len(prior_ids)+1 or a[-1]!=b[-1]:
                        reason = reason or "not_single_token_in_context"
                        break
                    tokens.append(a[-1])
                if len(tokens)==2 and tokens[0]==tokens[1]:
                    reason = "identical_token"
                if reason:
                    exclusions.append({**row, "reason": reason})
                else:
                    records.append({**row, "ids": ids, "prior_ids": prior_ids, "candidate_ids": tokens})
    return records, exclusions


@torch.inference_mode()
def lens_batch(model, items, layers, device, pad, prior=False):
    sequences = [r["prior_ids" if prior else "ids"] for r in items]
    lengths = [len(s) for s in sequences]
    ids = torch.full((len(items),max(lengths)),pad,dtype=torch.long,device=device)
    mask = torch.zeros_like(ids)
    for i,s in enumerate(sequences):
        ids[i,:len(s)] = torch.tensor(s,device=device)
        mask[i,:len(s)] = 1
    batch_idx = torch.arange(len(items),device=device)
    positions = torch.tensor(lengths,device=device)-1
    candidate_ids = torch.tensor([r["candidate_ids"] for r in items],device=device)
    head = model.get_output_embeddings()
    cache, hidden = {}, {}
    handles = []

    def hook(layer):
        def collect(_module,_inputs,output):
            state = output[0] if isinstance(output,tuple) else output
            state = state[batch_idx,positions]
            normed = model.model.norm(state)
            weights = head.weight[candidate_ids]
            logits = torch.einsum("bd,bkd->bk",normed,weights)
            if head.bias is not None:
                logits += head.bias[candidate_ids]
            cache[layer] = logits.float().cpu().numpy()
            if not prior:
                hidden[layer] = state.float().cpu().numpy()
        return collect

    try:
        for layer in layers:
            handles.append(model.model.layers[layer].register_forward_hook(hook(layer)))
        final = model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[batch_idx,positions]
        if not prior:
            full = head(final)
            final_candidates = full.gather(1,candidate_ids).float().cpu().numpy()
            top = full.argmax(dim=1).cpu().numpy()
            # Compare unembedding math at the last layer to the actual model readout.
            np.testing.assert_allclose(cache[len(model.model.layers)-1], final_candidates,
                                       atol=.12 if final.dtype in (torch.float16,torch.bfloat16) else 1e-4,rtol=.01)
        else:
            top = None
    finally:
        for h in handles:
            h.remove()
    return cache, hidden, top


def lens_run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from wordfreq import zipf_frequency

    directory = args.run_dir
    data = lexical_data(args.seed)
    device,dtype = resolve_device(args.device,args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model,revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,dtype=getattr(torch,dtype),
                                                 attn_implementation="sdpa").to(device).eval()
    if model.config.model_type not in ("qwen3","mistral","llama"):
        raise ValueError("Unsupported lens architecture")
    revision = model.config._commit_hash or args.revision
    n = len(model.model.layers)
    layers = sorted(set(range(0,n,args.layer_stride))|{n//2,n-1})
    meta = {"model":args.model,"revision":revision,"device":device,"dtype":dtype,"n_layers":n,
            "layers":layers,"pairs":list(args.pairs),"seed":args.seed,"lexicon_sha256":data["lexicon_sha256"],
            "versions":{p:importlib.metadata.version(p) for p in ("torch","transformers","numpy","wordfreq")},
            "hardware":torch.cuda.get_device_name(device) if device=="cuda" else device}
    if (directory/"lens_config.json").exists() and read_json(directory/"lens_config.json") != meta:
        raise ValueError("Lens settings changed; use a new directory")
    write_json(directory/"lexical_dataset.json",data)
    write_json(directory/"lens_config.json",meta)
    records, exclusions = prepare_examples(tokenizer,data,args.pairs)
    write_csv(directory/"lexical_exclusions.csv",exclusions)
    if not records:
        raise ValueError("No lexical pairs survive tokenization; inspect exclusions")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("No pad/EOS token")
    output, vectors = [], {layer:[] for layer in layers}
    for batch in batches(records,args.batch_size):
        logits,hidden,top = lens_batch(model,batch,layers,device,pad)
        priors,_,_ = lens_batch(model,batch,layers,device,pad,prior=True)
        for layer in layers:
            vectors[layer].append(hidden[layer])
            for i,r in enumerate(batch):
                score = float(logits[layer][i,0]-logits[layer][i,1])
                prior = float(priors[layer][i,0]-priors[layer][i,1])
                other = r["pair"].split("-")[1]
                target_idx = int(r["target"] != "en")
                output.append({**{k:r[k] for k in ("id","split","pair","source","target","en","other")},
                               "layer":layer,"depth":(layer+1)/n,"tokens":len(r["ids"]),
                               "en_logit":float(logits[layer][i,0]),"other_logit":float(logits[layer][i,1]),
                               "en_minus_other":score,"prior":prior,"adjusted":score-prior,
                               "choice_correct":int(np.argmax(logits[layer][i])==target_idx),
                               "final_top1_correct":int(top[i]==r["candidate_ids"][target_idx]),
                               "frequency_gap":float(zipf_frequency(r["en"],"en")-zipf_frequency(r["other"],other))})
    write_csv(directory/"lens_rows.csv",output)
    representation_analysis(directory,records,{layer:np.concatenate(parts) for layer,parts in vectors.items()},args.seed,args.bootstrap)
    analyze_lens(directory,args.seed,args.bootstrap)


def representation_analysis(directory, records, states, seed, n_boot):
    dev = np.array([r["split"]=="dev" for r in records])
    probes, similarities = [], []
    for layer,matrix in states.items():
        for pair in PAIRS:
            mask = np.array([r["pair"]==pair for r in records])
            src = np.array([r["source"] for r in records])
            train, test = dev&mask, (~dev)&mask
            if len(set(src[train]))<2 or len(set(src[test]))<2:
                continue
            pred = score_probe(fit_probe(matrix[train],src[train]),matrix[test])
            for i,p in zip(np.flatnonzero(test),pred):
                probes.append({"id":records[i]["id"],"pair":pair,"layer":layer,"source":str(src[i]),"correct":int(p==src[i])})
            centered = matrix.copy()
            for lang in set(src[train]):
                centered[src==lang] -= matrix[train&(src==lang)].mean(axis=0)
            candidates = np.flatnonzero(test)
            lookup = {(records[i]["id"],records[i]["source"]):i for i in candidates}
            for i in candidates:
                r = records[i]
                other = r["target"]
                j = lookup.get((r["id"],other))
                if j is None:
                    continue
                controls = [k for k in candidates if src[k]==other and records[k]["id"]!=r["id"]]
                if not controls:
                    continue
                k = min(controls,key=lambda k:(abs(len(records[k]["ids"])-len(records[j]["ids"])),records[k]["id"]))
                similarities.append({"id":r["id"],"pair":pair,"layer":layer,"source":r["source"],
                                     "matched":cosine(centered[i],centered[j]),"control":cosine(centered[i],centered[k])})
    write_csv(directory/"language_probe_rows.csv",probes)
    write_csv(directory/"lexical_similarity_rows.csv",similarities)
    for rows,name,fn in [(probes,"language_probe_summary",lambda r:[r["correct"]]),
                         (similarities,"lexical_similarity_summary",lambda r:[r["matched"]-r["control"]])]:
        table=[]
        for (pair,layer),group in group_by(rows,("pair","layer")).items():
            table.append({"pair":pair,"layer":layer,**cluster_bootstrap(group,fn,lambda s:float(s[0]/s[-1]),seed,n_boot)})
        write_csv(directory/f"{name}.csv",table)


def load_lens(directory):
    with (directory/"lens_rows.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k in ("layer","choice_correct","final_top1_correct","tokens"):
            r[k]=int(r[k])
        for k in ("depth","en_minus_other","prior","adjusted","frequency_gap"):
            r[k]=float(r[k])
    return read_json(directory/"lens_config.json"),rows


def complete_concepts(rows, final, competent):
    result=set()
    for (id_,pair),group in group_by([r for r in rows if r["split"]=="test" and r["layer"]==final],("id","pair")).items():
        if len(group)==2 and (not competent or all(r["choice_correct"] for r in group)):
            result.add((id_,pair))
    return result


def analyze_lens(directory, seed=42, n_boot=1000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta,rows=load_lens(directory)
    final=meta["n_layers"]-1
    table=[]
    for mode in ("eligible","competent"):
        included=complete_concepts(rows,final,mode=="competent")
        for (pair,layer),group in sorted(group_by([r for r in rows if (r["id"],r["pair"]) in included],("pair","layer")).items()):
            ci=cluster_bootstrap(group,lambda r:[r["adjusted"]],lambda s:float(s[0]/s[-1]),seed,n_boot)
            table.append({"mode":mode,"pair":pair,"layer":layer,"depth":group[0]["depth"],
                          "raw_mean":float(np.mean([r["en_minus_other"] for r in group])),
                          "prior_mean":float(np.mean([r["prior"] for r in group])),
                          "choice_accuracy":float(np.mean([r["choice_correct"] for r in group])),
                          "top1_accuracy":float(np.mean([r["final_top1_correct"] for r in group])),**ci})
    write_csv(directory/"lens_summary.csv",table)
    coverage={}
    for pair in meta["pairs"]:
        eligible=complete_concepts(rows,final,False)
        competent=complete_concepts(rows,final,True)
        coverage[pair]={"eligible_test_concepts":sum(p==pair for _,p in eligible),
                        "competent_test_concepts":sum(p==pair for _,p in competent)}
    write_json(directory/"coverage.json",coverage)
    if table:
        fig,ax=plt.subplots()
        for (pair,mode),group in group_by(table,("pair","mode")).items():
            group.sort(key=lambda r:r["depth"])
            ax.plot([r["depth"] for r in group],[r["estimate"] for r in group],label=f"{pair} {mode}")
        ax.axhline(0,color="gray",ls="--")
        ax.set(xlabel="Relative depth",ylabel="Prior-adjusted English minus other log odds")
        ax.legend()
        fig.savefig(directory/"latent_language.png",dpi=150,bbox_inches="tight")
        plt.close(fig)


def compare_runs(left_dir,right_dir,output,seed=42,n_boot=1000):
    a,x=load_lens(left_dir)
    b,y=load_lens(right_dir)
    if a["lexicon_sha256"]!=b["lexicon_sha256"] or a["seed"]!=b["seed"]:
        raise ValueError("Use same lexical data and split")
    if a["model"]==b["model"] and a["revision"]==b["revision"]:
        raise ValueError("Use distinct checkpoints")
    results={"left":a,"right":b,"contrasts":[]}
    for pair in sorted(set(a["pairs"])&set(b["pairs"])):
        for competent in (False,True):
            included=complete_concepts(x,a["n_layers"]-1,competent)&complete_concepts(y,b["n_layers"]-1,competent)
            left={(r["id"],r["source"]):r for r in x if r["layer"]==a["n_layers"]//2 and r["pair"]==pair and (r["id"],pair) in included}
            right={(r["id"],r["source"]):r for r in y if r["layer"]==b["n_layers"]//2 and r["pair"]==pair and (r["id"],pair) in included}
            for freq_match in (False,True):
                records=[{"id":k[0],"left":left[k]["adjusted"],"right":right[k]["adjusted"]}
                         for k in sorted(left.keys()&right.keys()) if not freq_match or abs(left[k]["frequency_gap"])<=1.0]
                signed=cluster_bootstrap(records,lambda r:[r["left"]-r["right"]],lambda s:float(s[0]/s[-1]),seed,n_boot)
                absolute=cluster_bootstrap(records,lambda r:[r["left"],r["right"]],
                                           lambda s:float(abs(s[0]/s[-1])-abs(s[1]/s[-1])),seed,n_boot)
                left_bias=cluster_bootstrap(records,lambda r:[r["left"]],lambda s:float(s[0]/s[-1]),seed,n_boot)
                right_bias=cluster_bootstrap(records,lambda r:[r["right"]],lambda s:float(s[0]/s[-1]),seed,n_boot)
                results["contrasts"].append({"pair":pair,"competent_only":competent,"frequency_matched":freq_match,
                                             "left_bias":left_bias,"right_bias":right_bias,
                                             "signed_bias_left_minus_right":signed,"absolute_bias_left_minus_right":absolute})
    write_json(output,results)
    return results
