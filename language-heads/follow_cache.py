"""Fresh baseline and prefix replay for the second natural-language experiment."""
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask

from baseline import gain
from follow_data import sample
from preview import load

SMOKE = os.getenv('SMOKE') == '1'
RUN = Path('runs/follow_smoke' if SMOKE else 'runs/follow')
OUT = RUN if SMOKE else Path('followup')
HEADS = [298, 364, 366, 429]
FEATURES = [21818, 59286, 18837]


def signature():
    files = ['follow_data.py', 'follow_cache.py', 'preview.py', 'passages.py', 'uv.lock',
             'results/controls.csv', 'FOLLOW_PROTOCOL.md']
    return hashlib.sha256(b''.join(Path(s).read_bytes() for s in files)).hexdigest()


def replay(model, x, cache, start):
    """Reuse pre-edit K/V entries. Recompute all six states after block 8."""
    net = model.model
    past = DynamicCache([(k[:, :, :start], v[:, :, :start]) for k, v in cache])
    pos = torch.arange(start, start+x.size(1))
    mask = create_causal_mask(config=net.config, input_embeds=x, attention_mask=None,
                              cache_position=pos, past_key_values=past, position_ids=pos[None])
    rot = net.rotary_emb(x, pos[None])
    for layer in net.layers[9:]:
        x = layer(x, attention_mask=mask, position_ids=pos[None], past_key_values=past,
                  use_cache=True, cache_position=pos, position_embeddings=rot)
    return net.norm(x)


def score(model, states, targets):
    logits = model.lm_head(states.contiguous()).float()
    lp = logits.log_softmax(-1)
    actual = targets.reshape(-1, 6, 1)
    first = lp[:, 0].view(len(targets), -1, lp.size(-1))
    p = first.gather(2, targets[:, None, :, 0].expand(-1, first.size(1), -1))
    return (-lp.gather(2, actual).view_as(targets), logits.gather(2, actual).view_as(targets), p)


@torch.no_grad()
def baseline():
    start = perf_counter()
    tok, model = load()
    rows, ids, freq = sample(tok, SMOKE)
    RUN.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    print('sample', len(ids), 'elapsed', round(perf_counter()-start))
    results = []
    for i, batch in enumerate(rows.split(16)):
        flat = batch.flatten(0, 1)
        h = model.model(flat[:, :-1], output_hidden_states=True, use_cache=True)
        cache = h.past_key_values.to_legacy_cache()
        resid = h.hidden_states[9]
        targets = batch[:, :, 33:]
        direct = h.last_hidden_state[:, 32:].contiguous()
        tail = replay(model, resid[:, 32:].contiguous(), cache, 32)
        loss, _, p = score(model, tail, targets)
        direct_loss = score(model, direct, targets)[0]
        print('batch', i, 'max nll discrepancy', float((loss-direct_loss).abs().max()),
              'elapsed', round(perf_counter()-start))
        torch.testing.assert_close(loss, direct_loss, rtol=0, atol=.02)
        results.append((loss, p))
        torch.save((signature(), batch, resid, cache), RUN / f'prefill{i}.pt')
    loss, p = [torch.cat(a) for a in zip(*results)]
    g = gain(p)
    print('G, win fraction, NLL', g.mean(0), (g > 0).float().mean(0), loss.mean((0, 2)))
    if not SMOKE:
        assert (g.mean(0)>0).all() and ((g>0).float().mean(0)>=.60).all()
    np.savez(RUN/'baseline.npz', ids=ids, g=g.numpy(), loss=loss.numpy(), signature=signature())
    print('elapsed', round(perf_counter()-start))


if __name__ == '__main__':
    baseline()
