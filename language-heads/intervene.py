from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch

from baseline import RUN, gain, predict
from pilot import dictionary, encode
from preview import load


def matched(selected, n):
    rng = np.random.default_rng(1729)
    controls = np.empty((n, len(selected)), dtype=int)
    for layer in np.unique(selected // 32):
        indices = np.flatnonzero(selected // 32 == layer)
        available = np.setdiff1d(layer*32 + np.arange(32), selected)
        for row in controls:
            row[indices] = rng.choice(available, len(indices), replace=False)
    assert np.all(controls // 32 == selected // 32) and not np.isin(controls, selected).any()
    return torch.tensor(controls)


def edit_heads(layer, heads, means, offset):
    ids = heads[:, heads[0] // 32 == layer] % 32
    articles = torch.arange(len(heads))[:, None]

    def hook(module, args):
        x = args[0].clone()
        y = x.view(len(heads), 3, -1, 32, 64).permute(0, 3, 1, 2, 4)
        if offset is None:
            y[articles, ids] = 0
        elif offset != 'identity':
            donors = means[(torch.arange(3)+offset) % 3, layer].transpose(0, 1)
            y[articles, ids, :, 0] = donors[ids].to(x.dtype)
        return (x,)
    return hook


def edit_residual(delta):
    def hook(module, args, output):
        y = output.clone()
        y[:, 0] = (y[:, 0].float() - delta).to(y.dtype)
        return y
    return hook


@torch.no_grad()
def run():
    _, model = load()
    d = np.load('runs/discovery.npz')
    means, features = torch.tensor(d['means']), torch.tensor(d['features']).unique()
    base = np.load(RUN / 'base.npz')
    n = len(base['ids'])
    g = gain(torch.tensor(base["p"]))
    assert (g.mean(0) > 0).all() and ((g > 0).float().mean(0) >= .6).all()
    controls = matched(d['pooled'], n)
    selected = torch.tensor(d['pooled']).expand(n, -1)
    rng = torch.Generator().manual_seed(19)
    sae = dictionary()
    started = perf_counter()
    for i, ids in enumerate(torch.arange(n).split(16)):
        batch, kv, ctx = torch.load(RUN / f'{i}.pt', weights_only=True)
        a, b = selected[ids], controls[ids]
        output = {'controls': b}

        def forward(heads=None, offset=None, delta=None, length=1):
            with ExitStack() as stack:
                if heads is not None:
                    for layer in (heads[0] // 32).unique().tolist():
                        proj = model.model.layers[layer].self_attn.o_proj
                        stack.enter_context(proj.register_forward_pre_hook(
                            edit_heads(layer, heads, means, offset)))
                if delta is not None:
                    stack.enter_context(model.model.layers[8].register_forward_hook(edit_residual(delta)))
                return predict(model, kv, batch, length)

        ref, _, boundary = forward()
        if i == 0:
            identity = forward(a, 'identity')[0]
            assert torch.equal(identity, ref)
            print('no-op exact, cached vs six-token max logp error',
                  (ref - torch.tensor(base['p'][:len(ids)])).abs().max().item(), flush=True)
        output['ref'] = ref
        for key, heads in [('selected', a), ('matched', b)]:
            output[key] = torch.stack([forward(heads, j)[0] for j in (1, 2)], 1)
            p, loss, last = forward(heads, length=6)
            output[key+'_zero'] = p
            output[key+'_loss'] = loss
            output[key+'_z'] = encode(last, sae)[:, features].view(len(ids), 3, -1)
        output['within'] = forward(a, 0)[0]
        z = encode(boundary, sae)[:, features]
        output['z'] = z.view(len(ids), 3, -1)
        delta = z @ sae['W_dec'][features]
        noise = torch.randn(delta.shape, generator=rng)
        noise *= delta.norm(dim=1, keepdim=True) / noise.norm(dim=1, keepdim=True)
        torch.testing.assert_close(noise.norm(dim=1), delta.norm(dim=1))
        output['remove'] = forward(delta=delta)[0]
        output['noise'] = forward(delta=noise)[0]
        stats = []
        for x in ctx.float().split(8):
            acts = encode(x, sae)
            decoded = acts @ sae['W_dec'] + sae['b_dec']
            stats.append(torch.stack([(decoded-x).square().sum(-1), (acts>0).sum(-1)], -1))
        output['stats'] = torch.cat(stats).reshape(len(ids), 3, 16, 2)
        np.savez(RUN / f'edit{i}.npz', **{k: v.numpy() for k, v in output.items()})
        print(i, 'elapsed', round(perf_counter()-started), flush=True)


if __name__ == '__main__':
    run()
