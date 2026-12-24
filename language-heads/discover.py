from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import DynamicCache

from passages import passages
from pilot import dictionary, encode, reconstruction
from preview import load


def prefix(model, rows):
    return model.model(rows[:, :16], use_cache=True).past_key_values.to_legacy_cache()


def discover(model, batch, sae):
    n = len(batch)
    rows = batch.flatten(0, 1)
    kv = prefix(model, rows)
    saved = []
    hooks = [layer.self_attn.o_proj.register_forward_pre_hook(lambda m, args: saved.append(args[0]))
             for layer in model.model.layers]
    x = model.model.embed_tokens(rows[:, 16:17]).requires_grad_()
    try:
        out = model(inputs_embeds=x, past_key_values=DynamicCache(kv), use_cache=True,
                    output_hidden_states=True)
    finally:
        for hook in hooks:
            hook.remove()
    hidden = out.hidden_states[9].detach()[:, 0].float().view(n, 3, -1)
    lp = out.logits[:, 0].float().log_softmax(-1).view(n, 3, -1)
    p = lp.gather(2, batch[:, None, :, 17].expand(-1, 3, -1))
    own = p.diagonal(dim1=1, dim2=2)
    gain = 1.5 * (own - p.mean(1))
    print('context gain', gain.mean(0).detach().tolist(), 'wins', (gain > 0).sum(0).tolist())
    heads = torch.stack(saved, 1).detach().float().reshape(n, 3, 16, 32, 64)
    means = heads.mean(0)
    effects = []
    for target in range(3):
        others = [j for j in range(3) if j != target]
        grads = torch.autograd.grad(p[:, others, target].sum(), saved, retain_graph=target < 2)
        g = torch.stack(grads, 1).float().reshape_as(heads)
        effects.append(((means[target] - heads[:, others]) * g[:, others]).sum(-1).mean((0, 1)))
    ranks = torch.stack(effects)
    top = ranks.flatten(1).argsort(descending=True, stable=True)[:, :4]
    pooled = ranks.mean(0).flatten().argsort(descending=True, stable=True)[:4]
    print('top per target', top, 'pooled', pooled)
    z = encode(hidden, sae)
    hit = (z > 0).float().mean(0)
    specificity = hit - hit.mean(0)
    features = specificity.argmax(1)
    print('features', features, hit[:, features])
    print('boundary R2 and L0', [reconstruction(hidden[:, j], sae) for j in range(3)])
    return ranks, means, pooled, features


if __name__ == '__main__':
    tok, model = load()
    batch, ids, _ = passages(tok, 'dev', 44)
    start = perf_counter()
    ranks, means, pooled, features = discover(model, batch[12:], dictionary())
    print('seconds', perf_counter()-start)
    Path('runs').mkdir(exist_ok=True)
    np.savez('runs/discovery.npz', means=means.numpy(), ranks=ranks.numpy(),
             pooled=pooled.numpy(), features=features.numpy(), ids=ids[12:])
