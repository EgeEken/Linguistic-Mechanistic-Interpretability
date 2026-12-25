import csv
import sys
import time
from collections import Counter

import torch

from model import ROOT, load


def sequences(tok, items):
    rows = []
    for r in items:
        assert r['ending_a'] != r['ending_b'] and r['context_a'] != r['context_b']
        targets = {}
        for c in 'ab':
            context = r['context_'+c]
            prefix = tok.encode(context)
            for e in 'ab':
                ending = ' '+r['ending_'+e]
                ids = tok.encode(context+ending)
                y = ids[len(prefix):]
                assert ids[:len(prefix)] == prefix and y == targets.setdefault(e, y)
                assert tok.decode(y) == ending
                rows.append((r['id'], c, e, ids, len(prefix)))
    return sorted(rows, key=lambda x: len(x[3]))


def score(m, rows, pad):
    width = max(len(x[3]) for x in rows)-1
    inp = torch.tensor([ids[:-1]+[pad]*(width-len(ids)+1) for _,_,_,ids,_ in rows])
    h = m.model(inp, use_cache=False).last_hidden_state
    states = torch.cat([h[i, p-1:len(ids)-1] for i, (_,_,_,ids,p) in enumerate(rows)])
    y = torch.tensor([t for _,_,_,ids,p in rows for t in ids[p:]])
    values = []
    for x, target in zip(states.split(64), y.split(64)):
        logits = m.lm_head(x.contiguous()).float()
        values.append(logits.log_softmax(-1).gather(1, target[:,None]).flatten())
    sizes = [len(ids)-p for _,_,_,ids,p in rows]
    return torch.cat(values).split(sizes)


@torch.inference_mode()
def run(name, comparison=False):
    start = time.monotonic()
    tok, m = load(name)
    toy = [dict(id='00', context_a='Ben bugün', context_b='Siz dün sabah',
                ending_a='koştum.', ending_b='koştunuz.')]
    test = sequences(tok, toy)
    gaps = []
    for (_,_,_,ids,p), lp in zip(test, score(m,test,tok.pad_token_id)):
        logits = m(torch.tensor([ids])).logits[0,p-1:-1].float()
        direct = -torch.nn.functional.cross_entropy(logits, torch.tensor(ids[p:]), reduction='none')
        gaps.append(float((direct-lp).abs().max()))
    print(name, 'smoke, max logp error', max(gaps), flush=True)
    assert max(gaps)<0.3
    data = 'comparison' if comparison else 'pairs'
    items = list(csv.DictReader((ROOT/(data+'.tsv')).open(), delimiter='\t'))
    assert len(set(r['id'] for r in items)) == 60
    assert list(Counter(r['type'] for r in items).values()) == ([20]*3 if comparison else [10]*6)
    rows = sequences(tok, items)
    out = []
    for i in range(0,len(rows),32):
        batch = rows[i:i+32]
        values = score(m, batch, tok.pad_token_id)
        for (key,c,e,ids,p), v in zip(batch, values, strict=True):
            assert len(v) == len(ids)-p and v.isfinite().all()
            out.append((key,c,e,p,len(v),float(v.sum())))
        print(i, 'elapsed', round(time.monotonic()-start,1), flush=True)
    output = name + ('_comparison' if comparison else '')
    with (ROOT/f'{output}_scores.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['id','context','ending','prompt_tokens','target_tokens','logp'])
        writer.writerows(sorted(out))


if __name__ == '__main__':
    run(sys.argv[1], '--comparison' in sys.argv)
