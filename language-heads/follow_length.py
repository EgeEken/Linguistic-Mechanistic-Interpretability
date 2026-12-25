"""Exploratory paired context-length diagnostic on separate development articles."""
import csv

import numpy as np
import torch

from follow_cache import OUT, load
from follow_data import corpus, sample
from follow_sae import features
from passages import passages
from pilot import dictionary


@torch.no_grad()
def run():
    tok, m = load()
    torch.set_num_threads(2)
    m.model.layers = m.model.layers[:10]
    sae = dictionary()
    urls, text = corpus('dev')
    _, _, seen = passages(tok, 'dev', 44)
    _, smoke, _ = sample(tok, True)
    seen.update(urls[j] for j in smoke)
    triples, ids = [], []
    for i in np.random.default_rng(418).permutation(len(urls)-1):
        if urls[i] in seen or urls[i] != urls[i+1]:
            continue
        start = i
        while start and urls[start-1] == urls[i]:
            start -= 1
        windows = [tok.encode(' '.join(t[start:i+1]), add_special_tokens=False) for t in text]
        if any(len(w)<32 or w[-1]!=13 or any('\ufffd' in tok.decode(w[-k:]) for k in (16,32))
               for w in windows):
            continue
        triples.extend([w[-32:] for w in windows])
        ids.append(i)
        seen.add(urls[i])
        if len(ids) == 24:
            break
    assert len(ids) == 24
    with (OUT/'length.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['dev_id','lang','length','z21818','z59286','z18837'])
        for length in (16,32):
            rows = torch.tensor([[tok.bos_token_id]+w[-length:] for w in triples])
            z = []
            for batch in rows.split(24):
                h = m.model(batch, use_cache=False, output_hidden_states=True)
                z.append(features(h.hidden_states[9][:, -1], sae))
            response = torch.cat(z).view(-1,3,3)
            print(length,(response>0).sum(0), flush=True)
            for i, article in enumerate(ids):
                for j, lang in enumerate(['EN','FR','TR']):
                    writer.writerow([article, lang, length, *response[i,j].tolist()])


if __name__ == '__main__':
    run()
