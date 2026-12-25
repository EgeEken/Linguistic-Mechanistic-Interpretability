"""Diagnostic perturbations of spelling and the period, without fitting a probe."""
import csv
from time import perf_counter

import numpy as np
import torch
from transformers import DynamicCache

from follow_cache import OUT, RUN, SMOKE, load
from follow_data import sample
from follow_heads import read_batch
from follow_sae import features
from pilot import dictionary

LETTERS = 'çğıöşüÇĞİÖŞÜ'
FOLD = str.maketrans(LETTERS, 'cgiosuCGIOSU')


@torch.no_grad()
def run():
    start = perf_counter()
    tok, m = load()
    m.model.layers = m.model.layers[:10]
    sae = dictionary()
    rows, ids, freq = sample(tok, SMOKE)
    smoke, _, _ = sample(tok, True)
    if not SMOKE:
        for sl in (slice(17, 33), slice(33, None)):
            assert not ({tuple(x) for x in rows[:, :, sl].flatten(0, 1).tolist()} &
                        {tuple(x) for x in smoke[:, :, sl].flatten(0, 1).tolist()})
    assert ids == np.load(RUN/'baseline.npz')['ids'].tolist()
    variants, tokens = [], []
    for i, batch in enumerate(rows.split(16)):
        b, resid, kv = read_batch(i)
        assert torch.equal(batch, b)
        base = features(resid, sae)
        flat = batch.flatten(0, 1)

        def finish(suffix, pos):
            cache = DynamicCache([(k[:, :, :pos], v[:, :, :pos]) for k, v in kv])
            h = m.model(suffix, past_key_values=cache, use_cache=True, output_hidden_states=True)
            return features(h.hidden_states[9][:, -1], sae)[:, 2]

        end = flat[:, 32:33]
        exact = finish(end, 32)
        variants_z = {'period':base[:, 32, 2], 'replay':exact, 'before':base[:, 31, 2]}
        for label, char in [('comma', ','), ('question', '?'), ('marked', 'ş'), ('plain', 's')]:
            code, = tok.encode(char, add_special_tokens=False)
            patch = torch.full_like(end, code)
            if label in ('marked', 'plain'):
                variants_z[label] = finish(torch.cat((patch, end), 1), 31)
            else:
                variants_z[label] = finish(patch, 32)
        texts = [tok.decode(r[1:33]) for r in flat]
        folded = [tok.encode(t.translate(FOLD)) for t in texts[2::3]]
        padded = torch.nn.utils.rnn.pad_sequence([torch.tensor(r) for r in folded],
                                                 batch_first=True, padding_value=tok.eos_token_id)
        h = m.model(padded, use_cache=False, output_hidden_states=True)
        last = h.hidden_states[9][torch.arange(len(folded)), [len(r)-1 for r in folded]]
        ascii_z = features(last, sae)[:, 2]
        for j, (row, t) in enumerate(zip(flat, texts)):
            article, lang = ids[16*i+j//3], ['EN', 'FR', 'TR'][j%3]
            variants.append([article, lang, sum(c in LETTERS for c in t),
                             *[float(z[j]) for z in variants_z.values()],
                             float(ascii_z[j//3]) if lang=='TR' else '',
                             len(folded[j//3])-1 if lang=='TR' else ''])
            for pos in [*range(20, 26), *range(32, 38)]:
                target = int(row[pos+1])
                inp, token = tok.decode(row[pos:pos+1]), tok.decode([target])
                tokens.append([article,lang,pos,int(bool(inp.strip()) and not any(c.isalnum() for c in inp)),
                               freq[target],len(token),int(token.startswith(' ')),int(token.isascii())])
        print(i, 'elapsed', round(perf_counter()-start), flush=True)
    for name, headings, data in [
        ('variants', ['id','lang','letters',*variants_z,'folded','folded_length'], variants),
        ('tokens', ['id','lang','pos','punct','frequency','chars','space','ascii'], tokens)
    ]:
        with (OUT/f'{name}.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(headings)
            w.writerows(data)


if __name__ == '__main__':
    run()
