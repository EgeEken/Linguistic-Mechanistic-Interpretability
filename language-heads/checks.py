import torch

from baseline import gain
from intervene import edit_heads, edit_residual, matched
from pilot import encode

heads = torch.tensor([[366, 298, 429, 364], [352, 289, 417, 355]])
controls = matched(heads[0].numpy(), 64)
assert len({tuple(row.tolist()) for row in controls}) > 1
assert all(len(row.unique()) == 4 for row in controls)
x = torch.arange(6*6*2048).float().view(6, 6, 2048)
means = torch.arange(3*16*32*64).float().view(3, 16, 32, 64)
for offset in (0, 1, 2, None, 'identity'):
    # Independent reference with explicit article, language and head indexing.
    for layer in (9, 11, 13):
        want = x.clone()
        for i, row in enumerate(heads.tolist()):
            for j in range(3):
                for h in row:
                    if h//32 != layer:
                        continue
                    sl = slice(h%32*64, (h%32+1)*64)
                    if offset is None:
                        want[3*i+j, :, sl] = 0
                    elif offset != 'identity':
                        want[3*i+j, 0, sl] = means[(j+offset)%3, layer, h%32]
        got, = edit_heads(layer, heads, means, offset)(None, (x,))
        assert torch.equal(want, got)
assert torch.equal(edit_residual(torch.zeros_like(x[:, 0]))(None, (), x), x)
torch.testing.assert_close(gain(torch.eye(3)[None]), torch.ones(1, 3))
assert torch.equal(gain(torch.ones(1, 3, 3)), torch.zeros(1, 3))
sae = dict(W_enc=torch.eye(2), b_dec=torch.ones(2), b_enc=torch.zeros(2), threshold=torch.ones(2))
assert encode(torch.tensor([[2., 3.]]), sae).tolist() == [[0., 2.]]
print('Control matching, head slices, donor directions, residual identity, gain and threshold passed.')
