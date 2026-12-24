import torch
from transformers import DynamicCache

from baseline import predict
from discover import prefix
from passages import passages
from preview import load

tok, model = load()
batch, _, _ = passages(tok, 'dev', 2)
rows = batch.flatten(0, 1)
with torch.no_grad():
    kv = prefix(model, rows)
    _, nll, _ = predict(model, kv, batch)
    h = model.model(rows[:, :-1], use_cache=False).last_hidden_state
    lp = model.lm_head(h[:, -6:].contiguous()).float().log_softmax(-1)
    direct = -lp.gather(2, rows[:, 17:, None]).view_as(nll)
    print('max absolute cached vs full NLL discrepancy', (direct-nll).abs().max().item())
    print('mean absolute discrepancy', (direct-nll).abs().mean().item())
    states = model.model(rows[:, 16:-1], past_key_values=DynamicCache(kv), use_cache=True)
    cached_lp = model.lm_head(states.last_hidden_state.contiguous()).float().log_softmax(-1)[:, 0]
    modified = batch.clone()
    modified[:, :, 17:] = batch.flip(0)[:, :, 17:]
    swapped, _, _ = predict(model, kv, modified)
    assert torch.equal(swapped.diagonal(dim1=1, dim2=2), cached_lp.gather(
        1, modified[:, :, 17].reshape(-1, 1)).view(len(batch), 3))
    print('first predictions invariant under same-shape continuation swap')
