import hashlib
import os
import tarfile
from pathlib import Path

import numpy as np
import torch

LANG = ('eng', 'fra', 'tur')
SHA = 'b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6'


def passages(tok, split, count, exclude=()):
    path = Path(os.getenv('FLORES', 'runs/flores.tar.gz'))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    with tarfile.open(path) as archive:
        def lines(name):
            return archive.extractfile('./flores200_dataset/' + name).read().decode().splitlines()
        urls = [s.split('\t')[0] for s in lines('metadata_' + split + '.tsv')[1:]]
        texts = [lines(f'{split}/{lang}_Latn.{split}') for lang in LANG]
    assert all(len(t) == len(urls) for t in texts)
    seen = set(exclude)
    rows, ids = [], []
    for i in np.random.default_rng(2026).permutation(len(urls) - 1):
        if urls[i] != urls[i+1] or urls[i] in seen:
            continue
        triple = []
        for t in texts:
            a = tok.encode(t[i], add_special_tokens=False)
            b = tok.encode(' ' + t[i+1], add_special_tokens=False)
            if len(a) < 16 or len(b) < 6 or a[-1] != 13 or '\ufffd' in tok.decode(a[-16:]):
                break
            if tok.encode(t[i] + ' ' + t[i+1], add_special_tokens=False) != a + b:
                break
            triple.append([tok.bos_token_id] + a[-16:] + b[:6])
        if len(triple) != 3 or len({r[17] for r in triple}) != 3:
            continue
        keys = {tuple(r[1:17]) for r in triple} | {tuple(r[17:]) for r in triple}
        if seen & keys:
            continue
        rows.append(triple)
        ids.append(int(i))
        seen.update(keys | {urls[i]})
        if len(rows) == count:
            break
    assert len(rows) == count
    return torch.tensor(rows), ids, seen
