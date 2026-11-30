import csv
import itertools
import random
from pathlib import Path

import numpy as np
import torch

from logic_study.data import entailment, LABELS, OUTCOMES, write_json, read_json
from logic_study.experiment import resolve_device, margin
from logic_study.analysis import write_csv, group_by, ratio
from logic_study.model import Runner, batches

# Controlled word-level grammar. This is not natural-language pretraining.
N_CONCEPTS = 24
WORDS = {
    "en": "cat dog bird fish horse cow sheep goat bear wolf fox mouse water fire sky sun moon rain snow wind tree stone bread milk".split(),
    "tr": "kedi köpek kuş balık at inek koyun keçi ayı kurt tilki fare su ateş gökyüzü güneş ay yağmur kar rüzgar ağaç taş ekmek süt".split(),
}
GRAMMAR = {"en": ("fact", "yes", "not", "if", "then", "query", "Answer:", "word"),
           "tr": ("olgu", "evet", "değil", "eğer", "ise", "soru", "Cevap:", "kelime")}
LANGUAGES = ("en", "tr")


class ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self):
        tokens = ["<pad>", "<eos>", *LABELS, "en", "tr", "v0", "v1", "v2", "null"]
        tokens += [f"K{i}" for i in range(N_CONCEPTS)]
        tokens += list(itertools.chain.from_iterable(WORDS.values()))
        tokens += list(itertools.chain.from_iterable(GRAMMAR.values()))
        self.vocab = {token:i for i,token in enumerate(tokens)}
        if len(self.vocab) != len(tokens):
            raise ValueError("Duplicate token in controlled vocabulary")

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[t] for t in text.split()]


def split_pair(a,b):
    return (a+3*b)%5


def logic_tokens(lang, concepts, fact, rule, query):
    f, yes, no, if_, then, q, answer, _ = GRAMMAR[lang]
    def literal(x):
        return [WORDS[lang][concepts[abs(x)-1]], yes if x>0 else no]
    prefix = [f,*literal(fact)]
    suffix = [if_,*literal(rule[0]),then,*literal(rule[1]),q,*literal(query),answer]
    return prefix,suffix


def logic_example(tok, lang, concepts, fact, rule, query):
    prefix,suffix = logic_tokens(lang,concepts,fact,rule,query)
    outcome = entailment(fact,[rule],query)
    label = LABELS[OUTCOMES.index(outcome)]
    return {"ids":tok.encode(" ".join(prefix+suffix)), "position":len(prefix)-1, "answer":label}


def lexical_tokens(lang, concept, style):
    return [GRAMMAR[lang][-1],lang,f"v{style}",f"K{concept}" if concept is not None else "null","Answer:"]


def lexical_example(tok,lang,concept,style,prior=False):
    ids=tok.encode(" ".join(lexical_tokens(lang,None if prior else concept,style)))
    return {"ids":ids,"position":len(ids)-1,"answer":WORDS[lang][concept]}


def sample_logic(rng, pool):
    concepts = rng.choice(pool)
    p,q = rng.choice((-1,1)),2*rng.choice((-1,1))
    fact,query = rng.choice(((p,q),(-q,p),(q,p),(-p,q)))
    return concepts, fact, (p,q), query*rng.choice((-1,1))


def schedule(seed, steps, batch_size, tr_share):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    n = steps*batch_size
    # Same semantic schedule and exact number of tokens in every mixture.
    order = np_rng.permutation(n)
    turkish = set(order[:round(n*tr_share)].tolist())
    pool = [(a,b) for a in range(N_CONCEPTS) for b in range(N_CONCEPTS) if a!=b and split_pair(a,b)>=2]
    lex_pool = [(c,s) for c in range(N_CONCEPTS) for s in range(3) if (c+s)%4!=0]
    tok = ToyTokenizer()
    for step in range(steps):
        examples = []
        for i in range(batch_size):
            lang = "tr" if step*batch_size+i in turkish else "en"
            if step%2==0:
                concepts,fact,rule,query = sample_logic(rng,pool)
                row = logic_example(tok,lang,concepts,fact,rule,query)
                ids = row["ids"]+tok.encode(row["answer"])
            else:
                concept,style = rng.choice(lex_pool)
                null = rng.random()<.1
                row = lexical_example(tok,lang,concept,style,prior=null)
                ids = row["ids"]+tok.encode(row["answer"])
            examples.append(ids)
        yield examples


def train(args, seed, share, device):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    tok=ToyTokenizer()
    config=Qwen3Config(vocab_size=len(tok.vocab),hidden_size=96,intermediate_size=192,
                       num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=24,
                       max_position_embeddings=64,pad_token_id=0,eos_token_id=1)
    model=Qwen3ForCausalLM(config).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    history=[]
    tokens=0
    for step,examples in enumerate(schedule(seed,args.steps,args.train_batch_size,share)):
        x=torch.tensor(examples,dtype=torch.long,device=device)
        optimizer.zero_grad(set_to_none=True)
        loss=model(input_ids=x,labels=x,use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        tokens+=x.numel()
        if step%100==0 or step==args.steps-1:
            history.append({"step":step+1,"loss":float(loss.detach().cpu()),"tokens":tokens})
    return Runner(model,tok,device),history,tokens


def evaluation_cases(seed, partition, cap):
    rng=random.Random(seed+901+partition)
    pairs=[(a,b) for a in range(N_CONCEPTS) for b in range(N_CONCEPTS) if a!=b and split_pair(a,b)==partition]
    rng.shuffle(pairs)
    for i,concepts in enumerate(pairs[:cap]):
        p,q=rng.choice((-1,1)),2*rng.choice((-1,1))
        fact,query=rng.choice(((p,q),(-q,p),(q,p),(-p,q)))
        yield f"{partition}-{i:03d}",concepts,fact,(p,q),query


@torch.inference_mode()
def evaluate(runner, args):
    tok=runner.tokenizer
    n=len(runner.layers)
    mid=n//2
    records=[]
    baseline=[]
    for partition in (1,0):
        for id_,concepts,fact,rule,query in evaluation_cases(args.seed,partition,args.eval_cases):
            variants=[]
            for v,q in enumerate((query,-query)):
                items=[logic_example(tok,lang,concepts,sign*fact,rule,q)
                       for lang in LANGUAGES for sign in (1,-1)]
                logits,states=runner.forward(items,capture=(mid,))
                labels=[r["answer"] for r in items]
                pred=[LABELS[int(x)] for x in logits.argmax(dim=1)]
                ok=all(x==y for x,y in zip(labels,pred))
                variants.append(ok)
                for lang in LANGUAGES:
                    k=LANGUAGES.index(lang)*2
                    for i in (k,k+1):
                        baseline.append({"id":id_,"variant":v,"language":lang,"split":"dev" if partition==1 else "test",
                                         "correct":int(pred[i]==labels[i])})
                if partition==1:
                    continue
                for target in LANGUAGES:
                    t=LANGUAGES.index(target)*2
                    answer=labels[t]
                    denominator=margin(logits[t].tolist(),answer)-margin(logits[t+1].tolist(),answer)
                    for source in LANGUAGES:
                        s=LANGUAGES.index(source)*2
                        out,_=runner.forward([items[t+1]],patch_layer=mid,replacements=states[mid][s:s+1])
                        records.append({"id":id_,"variant":v,"source":source,"target":target,
                                        "eligible_variant":ok,"effect":margin(out[0].tolist(),answer)-margin(logits[t+1].tolist(),answer),
                                        "denominator":denominator})
            if partition==0:
                for row in records[-8:]:
                    row["eligible_pair"]=all(variants)
    dev={lang:float(np.mean([r["correct"] for r in baseline if r["split"]=="dev" and r["language"]==lang]))
         for lang in LANGUAGES}
    # Lexical readout on unseen concept-template combinations.
    lexical=[]
    model=runner.model
    head=model.get_output_embeddings()
    for concept in range(N_CONCEPTS):
        for style in range(3):
            if (concept+style)%4!=0:
                continue
            candidate_ids=tok.encode(WORDS["en"][concept]+" "+WORDS["tr"][concept])
            for lang in LANGUAGES:
                items=[lexical_example(tok,lang,concept,style),lexical_example(tok,lang,concept,style,prior=True)]
                _,cache=runner.forward(items,capture=(mid,n-1))
                for layer,hidden in cache.items():
                    normalized=model.model.norm(hidden.to(runner.device))
                    score=head(normalized)[:,candidate_ids].float().cpu().numpy()
                    diff=score[:,1]-score[:,0]
                    lexical.append({"concept":concept,"style":style,"language":lang,"layer":layer,
                                    "tr_minus_en":float(diff[0]),"adjusted":float(diff[0]-diff[1]),
                                    "correct":int(np.argmax(score[0])==LANGUAGES.index(lang))})
    return baseline,records,lexical,dev


def summarize_controlled(directory, runs):
    def key(r):
        return r["id"],r["variant"],r["source"],r["target"]
    output=[]
    for seed,group in group_by(runs,("seed",)).items():
        group.sort(key=lambda r:r["share"])
        # Same competent held-out logical instances in every mixture for a seed.
        common=set.intersection(*[{r["id"] for r in run["patches"] if r["eligible_pair"]} for run in group])
        qualified=all(min(run["dev"].values())>=.60 for run in group)
        for run in group:
            mid=1
            lex=[r for r in run["lexical"] if r["layer"]==mid]
            final=[r for r in run["lexical"] if r["layer"]==2]
            row={"seed":seed[0],"tr_share":run["share"],"tokens":run["tokens"],"common_ids":len(common),
                 "dev_en":run["dev"]["en"],"dev_tr":run["dev"]["tr"],"competence_gate":qualified,
                 "mid_tr_minus_en":float(np.mean([r["tr_minus_en"] for r in lex])),
                 "mid_prior_adjusted_tr_minus_en":float(np.mean([r["adjusted"] for r in lex])),
                 "lexical_final_accuracy":float(np.mean([r["correct"] for r in final]))}
            for mode in ("all","competent"):
                for target in LANGUAGES:
                    subset=[r for r in run["patches"] if r["target"]==target and (mode=="all" or r["id"] in common)]
                    within=[r for r in subset if r["source"]==target]
                    cross=[r for r in subset if r["source"]!=target]
                    a=ratio(sum(r["effect"] for r in within),sum(r["denominator"] for r in within))
                    b=ratio(sum(r["effect"] for r in cross),sum(r["denominator"] for r in cross))
                    row[f"{mode}_{target}_within"]=a
                    row[f"{mode}_{target}_cross"]=b
                    row[f"{mode}_{target}_gap"]=None if a is None or b is None else a-b
            output.append(row)
    write_csv(directory/"controlled_summary.csv",output)
    contrasts=[]
    for (seed,),group in group_by(output,("seed",)).items():
        group.sort(key=lambda r:r["tr_share"])
        lo,hi=group[0],group[-1]
        contrasts.append({"seed":seed,"share_low":lo["tr_share"],"share_high":hi["tr_share"],
                          "common_ids":hi["common_ids"],"competence_gate":hi["competence_gate"],
                          "lexical_shift":hi["mid_prior_adjusted_tr_minus_en"]-lo["mid_prior_adjusted_tr_minus_en"],
                          "tr_gap_reduction":None if any(r["competent_tr_gap"] is None for r in (lo,hi)) else lo["competent_tr_gap"]-hi["competent_tr_gap"]})
    write_json(directory/"controlled_contrasts.json",{"synthetic":True,"per_seed":contrasts,
               "note":"Report all seeds, common coverage and competence. No large-model pretraining conclusion."})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    for (seed,),group in group_by(output,("seed",)).items():
        ax.plot([r["tr_share"] for r in group],[r["mid_prior_adjusted_tr_minus_en"] for r in group],marker=".",label=f"seed {seed}")
    ax.set(xlabel="Turkish training share",ylabel="Mid-layer prior-adjusted TR − EN log odds")
    ax.legend()
    fig.savefig(directory/"controlled_lexical.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


def controlled_run(args):
    device,_=resolve_device(args.device,"float32")
    directory=args.run_dir
    directory.mkdir(parents=True,exist_ok=True)
    if len(args.shares)<2 or len(set(args.shares))!=len(args.shares) or any(not 0<s<1 for s in args.shares):
        raise ValueError("Use distinct language shares inside (0,1)")
    if min(args.steps,args.train_batch_size,args.eval_cases,args.seeds)<=0:
        raise ValueError("Invalid training settings")
    config={"device":device,"steps":args.steps,"batch_size":args.train_batch_size,"lr":args.lr,
            "seed":args.seed,"seeds":args.seeds,"shares":args.shares,"eval_cases":args.eval_cases,
            "architecture":"Qwen3Config: 3 layers, 96 hidden, 4 heads, 192 FFN","torch":torch.__version__}
    if (directory/"controlled_config.json").exists() and read_json(directory/"controlled_config.json")!=config:
        raise ValueError("Controlled experiment settings changed")
    write_json(directory/"controlled_config.json",config)
    runs=[]
    for seed in range(args.seed,args.seed+args.seeds):
        for share in sorted(args.shares):
            run_dir=directory/f"seed-{seed}-tr-{share:g}"
            run_dir.mkdir(exist_ok=True)
            if (run_dir/"results.json").exists():
                runs.append(read_json(run_dir/"results.json"))
                continue
            print(f"Training seed={seed} Turkish share={share:g}",flush=True)
            runner,history,tokens=train(args,seed,share,device)
            baseline,patches,lexical,dev=evaluate(runner,args)
            write_csv(run_dir/"training.csv",history)
            write_csv(run_dir/"baseline.csv",baseline)
            write_csv(run_dir/"patches.csv",patches)
            write_csv(run_dir/"lexical.csv",lexical)
            result={"seed":seed,"share":share,"tokens":tokens,"dev":dev,"patches":patches,"lexical":lexical}
            write_json(run_dir/"results.json",result)
            runs.append(result)
            del runner
            if device=="cuda":
                torch.cuda.empty_cache()
    if len({r["tokens"] for r in runs})!=1:
        raise ValueError("Unequal training token budgets")
    summarize_controlled(directory,runs)
