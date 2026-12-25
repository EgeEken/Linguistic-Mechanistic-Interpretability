"""One longer natural passage per article. Keep punctuation and first-token ties."""
import os
import tarfile
from collections import Counter

import numpy as np
import torch

from passages import LANG, passages


def corpus(split):
    with tarfile.open(os.getenv('FLORES', 'runs/flores.tar.gz')) as f:
        def lines(name):
            return f.extractfile('./flores200_dataset/' + name).read().decode().splitlines()
        urls = [s.split('\t')[0] for s in lines('metadata_' + split + '.tsv')[1:]]
        texts = [lines(f'{split}/{l}_Latn.{split}') for l in LANG]
    return urls, texts


def sample(tok, smoke=False):
    _, _, seen = passages(tok, 'dev', 44)
    _, pilot, seen = passages(tok, 'devtest', 64, seen)
    assert set(pilot) == set(np.genfromtxt('results/controls.csv', delimiter=',', skip_header=1)[:, 0])
    dev_urls, dev = corpus('dev')
    freq = Counter(t for col in dev for s in col for t in tok.encode(' '+s, add_special_tokens=False))
    urls, texts = (dev_urls, dev) if smoke else corpus('devtest')
    if not smoke:
        seen.update(dev_urls)
    examples, ids = [], []
    for i in np.random.default_rng(413).permutation(len(urls)-1):
        if urls[i] != urls[i+1] or urls[i] in seen:
            continue
        start = i
        while start and urls[start-1] == urls[i]:
            start -= 1
        triple = []
        for col in texts:
            a = ' '.join(col[start:i+1])
            b = ' ' + col[i+1]
            x = tok.encode(a, add_special_tokens=False)
            y = tok.encode(b, add_special_tokens=False)
            if len(x) < 32 or len(y) < 6 or x[-1] != 13 or '\ufffd' in tok.decode(x[-32:]):
                break
            if tok.encode(a+b, add_special_tokens=False) != x+y:
                break
            triple.append([tok.bos_token_id] + x[-32:] + y[:6])
        if len(triple) != 3:
            continue
        keys = {tuple(r[17:33]) for r in triple} | {tuple(r[33:]) for r in triple}
        if keys & seen:
            continue
        examples.append(triple)
        ids.append(int(i))
        seen.update(keys | {urls[i]})
        if len(ids) == (4 if smoke else 64):
            break
    assert len(ids) == (4 if smoke else 64)
    return torch.tensor(examples), ids, freq
