import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import DynamicCache

from passages import passages
from preview import load

SMOKE = os.getenv('SMOKE') == '1'
RUN = Path('runs/smoke' if SMOKE else 'runs/full')


def predict(model, kv, batch, length=6):
    rows = batch.flatten(0, 1)
    h = model.model(rows[:, 16:16+length], past_key_values=DynamicCache(kv),
                    use_cache=True, output_hidden_states=True)
    logits = model.lm_head(h.last_hidden_state.contiguous()).float()
    lp = logits.log_softmax(-1)
    nll = -lp.gather(2, rows[:, 17:17+length, None]).view(len(batch), 3, length)
    p = lp[:, 0].view(len(batch), 3, -1).gather(2, batch[:, None, :, 17].expand(-1, 3, -1))
    return p, nll, h.hidden_states[9][:, 0].clone()


def gain(p):
    return 1.5 * (p.diagonal(dim1=1, dim2=2) - p.mean(1))


@torch.no_grad()
def baseline(tok, model):
    dev, ids, seen = passages(tok, 'dev', 44)
    if SMOKE:
        data, ids = dev[:2], ids[:2]
    else:
        data, ids, _ = passages(tok, 'devtest', 64, seen)
    RUN.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    results = []
    for i, batch in enumerate(data.split(16)):
        rows = batch.flatten(0, 1)
        h = model.model(rows[:, :16], use_cache=True, output_hidden_states=True)
        kv = h.past_key_values.to_legacy_cache()
        p, loss, last = predict(model, kv, batch)
        swap = batch.clone()
        swap[:, :, 17:] = batch[torch.arange(len(batch)) ^ 1, :, 17:]
        _, wrong, _ = predict(model, kv, swap)
        ctx = torch.cat((h.hidden_states[9][:, 1:], last[:, None]), 1)
        torch.save((batch, kv, ctx), RUN / f'{i}.pt')
        results.append((p, loss, wrong))
        print(i, 'elapsed', round(perf_counter()-start), flush=True)
    p, loss, wrong = [torch.cat(a) for a in zip(*results)]
    g = gain(p)
    print('context gain, win fraction, loss, swap penalty', g.mean(0), (g > 0).float().mean(0),
          loss.mean((0, 2)), (wrong-loss).mean((0, 2)))
    np.savez(RUN / 'base.npz', ids=ids, p=p.numpy(), loss=loss.numpy(), wrong=wrong.numpy())
    if not SMOKE:
        assert (g.mean(0) > 0).all() and ((g > 0).float().mean(0) >= .6).all()


if __name__ == '__main__':
    baseline(*load())
