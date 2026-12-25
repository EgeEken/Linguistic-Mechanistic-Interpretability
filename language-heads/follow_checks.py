"""Small independent checks for masking, identities and matched restoration."""
from types import SimpleNamespace

import torch

from follow_cache import HEADS
from follow_heads import controls, hooks

torch.set_num_threads(1)
layers = [SimpleNamespace(self_attn=SimpleNamespace(o_proj=torch.nn.Identity())) for _ in range(16)]
m = SimpleNamespace(model=SimpleNamespace(layers=layers))
picked = torch.tensor(HEADS).expand(4, -1)
draws = controls(4)
for heads in (picked, draws[:, 2], picked[:, 1:2]):
    for width, nlang in [(6, 3), (6, 1), (1, 1)]:
        x = torch.arange(1, 4*nlang*width*2048+1).float().view(4*nlang, width, -1)
        original = {layer: (-x).view(len(x), width, 32, 64) for layer in [9,11,13]}
        for when, positions in [('period', [0]), ('later', range(1,width)), ('all', range(width))]:
            for reference in (None, original):
                with hooks(m, heads, None, reference, when, None):
                    for layer in (9,11,13):
                        actual = layers[layer].self_attn.o_proj(x)
                        expected = x.clone()
                        for row in range(len(x)):
                            for flat in heads[row//nlang].tolist():
                                if flat//32 == layer:
                                    left = flat%32 * 64
                                    for p in positions:
                                        expected[row,p,left:left+64] *= 0 if reference is None else -1
                        assert torch.equal(actual, expected)
                assert torch.equal(layers[9].self_attn.o_proj(x), x)
print('Independent mask and restoration checks passed.')
