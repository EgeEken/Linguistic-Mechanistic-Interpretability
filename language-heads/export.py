import csv
from pathlib import Path

import numpy as np
import torch

from baseline import RUN, SMOKE
from passages import LANG

DEST = RUN if SMOKE else Path('results')


def write(name, columns, rows):
    with (DEST / name).open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def export():
    d = np.load('runs/discovery.npz')
    scores = d['ranks'].reshape(3, -1).T
    write('screen.csv', ['layer', 'head', *LANG],
          [[i//32, i%32, *row] for i, row in enumerate(scores)])
    write('discovery.csv', ['dev_id'], [[i] for i in d['ids']])
    data = np.load(RUN / 'base.npz')
    n = len(data['ids'])
    edits = [np.load(RUN / f'edit{i}.npz') for i in range((n+15)//16)]
    e = {k: np.concatenate([a[k] for a in edits]) for k in edits[0].files}
    ctx = torch.cat([torch.load(RUN / f'{i}.pt', weights_only=True)[2]
                     for i in range(len(edits))]).float().view(n, 3, 16, -1)
    write('controls.csv', ['id', 'a', 'b', 'c', 'd'],
          [[i, *r] for i, r in zip(data['ids'], e['controls'])])
    recon = []
    for j, lang in enumerate(LANG):
        for label, sl in [('context', slice(None)), ('period', slice(-1, None))]:
            x = ctx[:, j, sl].flatten(0, 1)
            err, active = e['stats'][:, j, sl].reshape(-1, 2).T
            ss = (x - x.mean(0)).square().sum().item()
            recon.append([lang, label, len(x), err.sum(), ss, active.mean(), 1-err.sum()/ss])
    write('reconstruction.csv', ['lang', 'position', 'n', 'sse', 'sst', 'l0', 'r2'], recon)
    assert np.array_equal(e['selected_z'], e['matched_z'])
    print('max log probability difference across sequence lengths',
          np.abs(e['ref'] - data['p']).max())
    direction_rows, article_rows = [], []
    for i, article in enumerate(data['ids']):
        for t, lang in enumerate(LANG):
            idx = np.searchsorted(np.unique(d['features']), d['features'][t])
            for s in range(3):
                off = (t-s) % 3
                if not off:
                    continue
                ps = e['selected'][i, off-1, s]
                pm = e['matched'][i, off-1, s]
                pw = e['within'][i, s]
                direction_rows.append([article, LANG[s], lang, e['ref'][i, s, t],
                                       ps[t], pm[t], pw[t], ps[s], pw[s]])
            row = [article, lang]
            for p in (data['p'], e['selected_zero'], e['matched_zero'], e['ref'], e['remove'], e['noise']):
                row.extend([p[i, t, t], np.delete(p[i, :, t], t).mean()])
            for loss in (data['loss'], data['wrong'], e['selected_loss'], e['matched_loss']):
                row.extend([loss[i, t, 0], loss[i, t, 1:].mean()])
            row.extend([d['features'][t], *e['z'][i, :, idx]])
            article_rows.append(row)
    write('patches.csv', ['id', 'source', 'target', 'base', 'patch', 'control', 'within',
                          'patch_source', 'within_source'], direction_rows)
    fields = ['id', 'lang']
    for key in ['base', 'zero', 'random', 'ref', 'remove', 'noise']:
        fields += [key + '_own', key + '_other']
    for key in ['clean', 'swap', 'ablate', 'matched']:
        fields += [key + '_first', key + '_later']
    write('articles.csv', fields + ['feature', 'z_en', 'z_fr', 'z_tr'], article_rows)


if __name__ == '__main__':
    export()
