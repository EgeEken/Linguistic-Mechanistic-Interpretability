import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from passages import passages
from preview import load


def dictionary():
    return load_file(Path(os.getenv('SCOPE', 'runs/sae')) / 'sae_weights.safetensors')


def encode(x, sae):
    pre = (x.float() - sae['b_dec']) @ sae['W_enc'] + sae['b_enc']
    return pre * (pre > sae['threshold'])


def reconstruction(x, sae):
    z = encode(x, sae)
    y = z @ sae['W_dec'] + sae['b_dec']
    x = x.float()
    r2 = 1 - (y-x).square().sum() / (x-x.mean(0)).square().sum()
    return float(r2), float((z > 0).sum(-1).float().mean())


def scores(lp, batch):
    n = len(batch)
    tgt = batch[:, :, 17:]
    first = lp[:, 0].view(n, 3, -1).gather(2, tgt[:, None, :, 0].expand(-1, 3, -1))
    own = first.diagonal(dim1=1, dim2=2)
    margin = 1.5 * (own - first.mean(2))
    nll = -lp.gather(2, tgt.reshape(-1, 6, 1)).reshape(n, 3, 6).mean(2)
    wrong = -lp.gather(2, tgt.roll(1, 0).reshape(-1, 6, 1)).reshape(n, 3, 6)[:, :, 0]
    return margin, nll, wrong + own, own


if __name__ == '__main__':
    tok, model = load()
    batch, ids, _ = passages(tok, 'dev', 12)
    print(ids)
    for row in batch[:2]:
        print([tok.decode(r[1:]) for r in row])
    start = time.perf_counter()
    with torch.no_grad():
        out = model(batch.flatten(0, 1)[:, :-1], output_hidden_states=True, logits_to_keep=6)
        print('tokens/s', 36*22/(time.perf_counter()-start))
        lp = out.logits.float().log_softmax(-1)
        for metric in scores(lp, batch):
            print(metric.mean(0), (metric>0).float().mean(0))
        sae = dictionary()
        x = out.hidden_states[9][:, 1:17].reshape(12, 3, 16, -1)
        for lang in range(3):
            print(lang, reconstruction(x[:, lang].flatten(0, 1), sae),
                  reconstruction(x[:, lang, -1], sae))
