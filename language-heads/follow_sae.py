"""Natural-language SAE ablations and downstream head restoration."""
from time import perf_counter

import numpy as np
import torch

from follow_cache import FEATURES, HEADS, RUN, load, replay, score, signature
from follow_heads import controls, hooks, read_batch
from pilot import dictionary, encode


def features(x, sae):
    pre = (x.float()-sae['b_dec']) @ sae['W_enc'][:, FEATURES] + sae['b_enc'][FEATURES]
    return pre * (pre > sae['threshold'][FEATURES])


def contributions(x, sae, rng):
    activation = encode(x[:, 0], sae)
    z = features(x, sae)
    torch.testing.assert_close(z[:, 0], activation[:, FEATURES], rtol=1e-4, atol=1e-4)
    d = sae['W_dec']
    delta = z[:, :, 2:3]*d[18837]
    norm = delta[:, 0].norm(dim=1, keepdim=True)
    noise = torch.randn(x[:, 0].shape, generator=rng)
    noise *= norm/noise.norm(dim=1, keepdim=True)
    torch.testing.assert_close(noise.norm(dim=1), norm[:, 0])
    sizes = activation * d.norm(dim=1)
    sizes[:, FEATURES] = 0
    dist = (sizes-norm).abs().masked_fill(sizes <= 0, float('inf'))
    edits = {'f18837': delta[:, 0], 'all18837': delta, 'random': noise}
    for j in (0, 1):
        edits['f'+str(FEATURES[j])] = z[:, 0, j:j+1]*d[FEATURES[j]]
    for j, ids in enumerate(dist.topk(2, largest=False).indices.T):
        size = sizes.gather(1, ids[:, None])
        active = (norm > 0) & (size > 0)
        direction = torch.nn.functional.normalize(d[ids], dim=1)
        edits[f'match{j}'] = direction * active * size
        edits[f'scaled{j}'] = direction * active * norm
    return edits


@torch.no_grad()
def feature_trials(m, sae, n):
    rng = torch.Generator().manual_seed(416)
    tr = []
    start = perf_counter()
    for i in range((n+15)//16):
        batch, resid, kv = read_batch(i)
        x = resid[:, 32:].contiguous()
        zs = features(resid, sae)
        edits = contributions(x, sae, rng)
        output = {'features': zs.reshape(len(batch), 3, 38, 3).numpy()}
        for name, delta in edits.items():
            y = x.clone()
            if delta.ndim == 2:
                y[:, 0] = (x[:, 0].float()-delta).to(x.dtype)
            else:
                y = (x.float()-delta).to(x.dtype)
            loss, raw, p = score(m, replay(m, y, kv, 32), batch[:, :, 33:])
            output[name] = loss.numpy()
            output[name+'_raw'] = raw[:, :, 0].numpy()
            output[name+'_p'] = p.numpy()
            output[name+'_norm'] = (x[:, 0].float()-y[:, 0].float()).norm(dim=1).view(-1, 3).numpy()
        np.testing.assert_array_equal(output['f18837'][:, :, 0], output['all18837'][:, :, 0])
        tr.append((x[2::3, :1].clone(), edits['f18837'][2::3].clone(), batch[:, 2, 33].clone(),
                   [(k[2::3].clone(), v[2::3].clone()) for k, v in kv]))
        np.savez(RUN/f'sae{i}.npz', **output)
        print('features', i, round(perf_counter()-start), flush=True)
    return tr


@torch.no_grad()
def rescue(m, tr):
    x, delta, target = [torch.cat(a) for a in list(zip(*tr))[:3]]
    n = len(x)
    cache = [tuple(torch.cat(tensors) for tensors in zip(*layer)) for layer in zip(*(t[3] for t in tr))]
    selected = torch.tensor(HEADS).expand(n, -1)
    sets = controls(n)
    changed = (x.float()-delta[:, None]).to(x.dtype)
    output = {}

    def measure(name, inputs, heads=None, trace=None, restore=None):
        with hooks(m, heads, trace, restore, 'period', None):
            y = replay(m, inputs, cache, 32)
        logits = m.lm_head(y[:, 0].contiguous()).float()
        rows = torch.arange(n)
        output[name] = logits.log_softmax(1)[rows, target].numpy()
        output[name+'_raw'] = logits[rows, target].numpy()

    clean, edited = {}, {}
    measure('clean', x, trace=clean)
    measure('identity', x, selected, restore=clean)
    np.testing.assert_array_equal(output['identity'], output['clean'])
    measure('edit', changed, trace=edited)
    measure('self', changed, selected, restore=edited)
    np.testing.assert_array_equal(output['self'], output['edit'])
    for k, col in enumerate([selected, *sets.unbind(1)]):
        key = 'chosen' if k == 0 else f'r{k-1}'
        measure(key, changed, col, restore=clean)
        for j in range(4):
            single = col[:, j:j+1]
            layer = int(single[0, 0]//32)
            ix = (torch.arange(n), 0, single[:, 0]%32)
            a, b = clean[layer][ix].float(), edited[layer][ix].float()
            output[key+str(j)+'_shift'] = ((a-b).norm(dim=1)/a.norm(dim=1).clamp_min(1e-8)).numpy()
            measure(key+str(j), changed, single, restore=clean)
        print('restored', key, flush=True)
    np.savez(RUN/'rescue.npz', **output)


if __name__ == '__main__':
    start = perf_counter()
    _, model = load()
    torch.set_num_threads(2)
    base = np.load(RUN/'baseline.npz')
    assert str(base['signature']) == signature()
    tr = feature_trials(model, dictionary(), len(base['ids']))
    rescue(model, tr)
    print('elapsed', round(perf_counter()-start))
