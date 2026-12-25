"""Head sets, timing controls and all-subset Turkish losses."""
from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch

from follow_cache import HEADS, RUN, SMOKE, load, replay, score, signature
from intervene import edit_heads


def controls(n):
    rng = np.random.default_rng(414)
    out = np.zeros((n, 4, 4), dtype=int)
    for layer in (9, 11, 13):
        slots = np.flatnonzero(np.array(HEADS)//32 == layer)
        choices = np.setdiff1d(32*layer + np.arange(32), HEADS)
        for row in out:
            row[:, slots] = rng.choice(choices, (4, len(slots)), replace=False)
    assert (out//32 == np.array(HEADS)//32).all()
    assert not np.isin(out, HEADS).any() and all(len(np.unique(row)) == 16 for row in out)
    return torch.tensor(out)


def read_batch(i):
    key, batch, resid, cache = torch.load(RUN/f'prefill{i}.pt', weights_only=True)
    assert key == signature()
    return batch, resid, cache


def hooks(model, heads, trace, restore, when, noise):
    stack = ExitStack()

    def change(layer, proj):
        def hook(module, args):
            x = args[0]
            if trace is not None:
                trace[layer] = x.detach().clone().view(len(x), x.size(1), 32, 64)
            if noise is not None:
                return
            if heads is None or layer not in (heads[0]//32).tolist():
                return
            if restore is None and when == 'all' and len(x) == 3*len(heads):
                return edit_heads(layer, heads, None, None)(module, args)
            y = x.clone()
            z = y.view(len(x), x.size(1), 32, 64)
            h = heads[:, heads[0]//32 == layer] % 32
            h = h.repeat_interleave(len(x)//len(h), dim=0)
            rows = torch.arange(len(x))[:, None]
            sl = {'period': slice(0, 1), 'later': slice(1, 6), 'all': slice(None)}[when]
            z[rows, sl, h] = 0 if restore is None else restore[layer][rows, sl, h]
            return (y,)
        return hook

    def perturb(delta):
        return lambda module, args, y: (y.float() + delta).to(y.dtype)

    for layer in (9, 11, 13):
        proj = model.model.layers[layer].self_attn.o_proj
        stack.enter_context(proj.register_forward_pre_hook(change(layer, proj)))
        if noise is not None:
            stack.enter_context(proj.register_forward_hook(perturb(noise[layer])))
    return stack


def norm_control(model, clean, rng):
    noise = {}
    for layer, x in clean.items():
        h = [j%32 for j in HEADS if j//32 == layer]
        w = model.model.layers[layer].self_attn.o_proj.weight.view(2048, 32, 64)
        contribution = x[:, :, h].float().flatten(2) @ w[:, h].float().flatten(1).T
        r = torch.randn(contribution.shape, generator=rng)
        noise[layer] = r * (contribution.norm(dim=2, keepdim=True)/r.norm(dim=2, keepdim=True))
        torch.testing.assert_close(noise[layer].norm(dim=2), contribution.norm(dim=2))
    return noise


@torch.no_grad()
def run():
    _, m = load()
    torch.set_num_threads(2)
    base = np.load(RUN/'baseline.npz')
    assert str(base['signature']) == signature()
    sets = controls(len(base['ids']))
    start = perf_counter()
    for i, group in enumerate(sets.split(16)):
        batch, resid, kv = read_batch(i)
        selected = torch.tensor(HEADS).expand(len(group), -1)
        rng = torch.Generator().manual_seed(4150+i)
        result = {'controls': group.numpy()}
        for pos, prefix in [(32, ''), (20, 'inside_')]:
            x = resid[:, pos:pos+6].contiguous()
            targets = batch[:, :, pos+1:pos+7]

            def trial(key, heads=None, when='all', trace=None, noise=None):
                with hooks(m, heads, trace, None, when, noise):
                    y = replay(m, x, kv, pos)
                loss, raw, p = score(m, y, targets)
                result[prefix+key] = loss.numpy()
                if pos == 32:
                    result[key+'_p'] = p.numpy()
                    result[key+'_raw'] = raw[:, :, 0].numpy()

            clean = {}
            trial('clean', trace=clean)
            if pos == 32:
                np.testing.assert_array_equal(result['clean'], base['loss'][16*i:16*(i+1)])
            trial('joint', selected)
            for k, heads in enumerate(group.unbind(1)):
                trial('r'+str(k), heads)
            trial('noise', noise=norm_control(m, clean, rng))
            if pos == 20:
                continue
            trial('period', selected, 'period')
            trial('later', selected, 'later')
            np.testing.assert_array_equal(result['later'][:, :, 0], result['clean'][:, :, 0])
            np.testing.assert_array_equal(result['period'][:, :, 0], result['joint'][:, :, 0])
            for j in range(4):
                trial(f'h{j}', selected[:, j:j+1])
                trial(f'b{j}', selected[:, j:j+1], 'period')
            print('heads', i, 'elapsed', round(perf_counter()-start), flush=True)
        tr_cache = [(k[2::3], v[2::3]) for k, v in kv]
        x = resid[2::3, 32:].contiguous()
        for mask in range(16):
            keep = [j for j in range(4) if mask & (1<<j)]
            heads = selected[:, keep] if keep else None
            with hooks(m, heads, None, None, 'all', None):
                y = replay(m, x, tr_cache, 32)
            loss = score(m, y, batch[:, 2:, 33:])[0][:, 0].numpy()
            result['subset'+str(mask)] = loss
            if mask in (0, 1, 2, 4, 8, 15):
                key = {0:'clean', 15:'joint'}.get(mask, f'h{keep[0]}' if keep else '')
                print(mask, 'TR vs all max gap', np.max(np.abs(loss-result[key][:, 2])))
        np.savez(RUN/f'heads{i}.npz', **result)
        print('complete', i, 'elapsed', round(perf_counter()-start), flush=True)


if __name__ == '__main__':
    run()
