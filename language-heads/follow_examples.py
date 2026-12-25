"""Small authored illustrations, separate from the article sample."""
import csv

import torch

from follow_cache import OUT, load
from follow_sae import features
from pilot import dictionary

EXAMPLES = [
    'The cat came back home.',
    'Le chat est revenu à la maison.',
    'Kedi eve geri geldi.',
    'Kedi eve geri geldi!',
    'Kedi eve geri geldi mi?',
    'Bugün yağmur yağıyor.',
    'Bugun yagmur yagiyor.',
    'Yağmur yağdı. Sonra güneş açtı.',
    'The next train stops in İzmir.',
    'Le prochain train passe par İzmir.',
    'İzmir.',
    'Ankara.',
    'Tren Ankara istasyonunda durdu.',
    'Tren Ankara istasyonunda durdu. The next station is far away.',
    'The train stopped at the station. Tren Ankara istasyonunda durdu.',
    'The train stopped at the station. The next station is far away.',
]


@torch.no_grad()
def run():
    tok, model = load()
    torch.set_num_threads(2)
    model.model.layers = model.model.layers[:10]
    tok.padding_side = 'right'
    x = tok(EXAMPLES, padding=True, return_tensors='pt')
    h = model.model(x.input_ids, use_cache=False, output_hidden_states=True)
    z = features(h.hidden_states[9], dictionary())
    with (OUT/'examples.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['example','position','token_id','piece','en','fr','tr'])
        for i, ids in enumerate(x.input_ids):
            for j in range(1, int(x.attention_mask[i].sum())):
                writer.writerow([i,j,int(ids[j]),tok.decode([int(ids[j])]),
                                 *(round(float(a),4) for a in z[i,j])])


if __name__ == '__main__':
    run()
