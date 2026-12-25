"""Export only article, token and aggregate measurements. Omit text and tensors."""
import csv

import numpy as np

from follow_cache import OUT, RUN, signature
from follow_heads import read_batch


def table(name, cols):
    with (OUT/f'{name}.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(cols)
        for row in zip(*[np.ravel(v) for v in cols.values()], strict=True):
            writer.writerow([f'{v:.7g}' if isinstance(v, np.floating) else v for v in row])


def export():
    baseline = np.load(RUN/'baseline.npz')
    assert str(baseline['signature']) == signature()
    ids = baseline['ids']
    n = len(ids)
    labels = {'id': ids.repeat(3), 'lang': np.tile(['EN', 'FR', 'TR'], n)}

    def batches(prefix):
        files = [np.load(RUN/f'{prefix}{i}.npz') for i in range((n+15)//16)]
        return {k:np.concatenate([a[k] for a in files]) for k in files[0].files}

    heads = batches('heads')
    np.testing.assert_array_equal(heads['clean'], baseline['loss'])
    table('subsets', {'id':ids, **{f's{j}':heads[f'subset{j}'][:, 1:].mean(1)
                                 for j in range(16)}})
    table('draws', {'id':ids.repeat(4), 'draw':np.tile(np.arange(4), n),
                    **{f'h{j}':heads['controls'][:, :, j] for j in range(4)}})
    sites = {}
    for key in ['clean','joint','noise', 'r0','r1','r2','r3']:
        sites[key] = np.concatenate([heads['inside_'+key], heads[key]], axis=2)
    table('loss', {'id':ids.repeat(36), 'lang':labels['lang'].repeat(12),
                   'pos':np.tile([*range(20,26),*range(32,38)], 3*n), **sites})
    for name, result in [('heads',heads),('features',batches('sae'))]:
        cols = labels.copy()
        for k in result:
            if k.endswith('_p'):
                key = k[:-2]
                p = result[k]
                own = p.diagonal(axis1=1,axis2=2)
                np.testing.assert_allclose(-own, result[key][:,:,0], atol=1e-6)
                cols[key+'_first'] = -own
                cols[key+'_later'] = result[key][:,:,1:].mean(2)
                cols[key+'_g'] = 1.5*(own-p.mean(1))
                cols[key+'_raw'] = result[key+'_raw']
                if name == 'features':
                    cols[key+'_norm'] = result[key+'_norm']
        if name == 'features':
            z = result['features']
            for j, f in enumerate([21818,59286,18837]):
                cols[f'z{f}'] = z[:, :, 32, j]
            period = np.concatenate([read_batch(i)[0][:,:,1:32].numpy() == 13
                                     for i in range((n+15)//16)])
            active_tr = z[:,:,1:32,2] > 0
            cols['earlier_periods'] = period.sum(2)
            cols['earlier_hits'] = (active_tr & period).sum(2)
            cols['other_hits'] = (active_tr & ~period).sum(2)
            active = (z > 0).mean(axis=0)
            table('profile', {'lang':np.repeat(['EN','FR','TR'],37), 'pos':np.tile(np.arange(1,38),3),
                              **{f'f{f}':active[:,1:,j] for j,f in enumerate([21818,59286,18837])}})
        table(name, cols)
    rescue = np.load(RUN/'rescue.npz')
    table('rescue', {'id':ids, **{k:rescue[k] for k in rescue.files
                                  if not k.startswith(('identity','self'))}})


if __name__ == '__main__':
    export()
