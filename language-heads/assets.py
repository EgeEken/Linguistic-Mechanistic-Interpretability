import hashlib
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import hf_hub_download

from passages import SHA
from preview import MODEL, REV

SAE = 'almanach/Gaperon-Scope-1B-V5_extra'
REVISION = '672597c1f45c4ffd00bcedd8be20c8915478ed8b'
LAYER = ('layer_08/jumprelu/hkresid_post/d_sae_65536/'
         'lr7e-05_b10.9_b20.999_l0_1.0_thr0.1_bw2.0_preact3e-06')


def check(path, expected):
    with open(path, 'rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, path


if __name__ == '__main__':
    dest = Path('runs/sae')
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in [
        ('cfg.json', 'ef59b0bf1a4f991801dabfde00ddc0c37934ef0c2a0bf574f28a22ec0598fe98'),
        ('sae_weights.safetensors', '79dd7db0ed88278cb67eb143ca51948078f58412921bddec0102d30bfef2aff8')
    ]:
        path = hf_hub_download(SAE, f'{LAYER}/{name}', revision=REVISION)
        check(path, digest)
        if not (dest / name).exists():
            (dest / name).symlink_to(Path(path).resolve())
        check(dest / name, digest)
    for name, digest in [
        ('model.safetensors', '16ff2c4646b2bc434dfa4b9fe02dba7b361b427b00e96d31a71963928acc3e6c'),
        ('tokenizer.json', '3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393')
    ]:
        check(hf_hub_download(MODEL, name, revision=REV), digest)
    archive = Path('runs/flores.tar.gz')
    if not archive.exists():
        urlretrieve('https://tinyurl.com/flores200dataset', archive)
    check(archive, SHA)
