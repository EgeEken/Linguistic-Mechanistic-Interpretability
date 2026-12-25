import hashlib
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent
MODELS = {
    'gaperon': ('almanach/Gaperon-1.5B-ckpts', '8b2f9657a669bbf565a3065066d775847ffad1ca',
                '16ff2c4646b2bc434dfa4b9fe02dba7b361b427b00e96d31a71963928acc3e6c',
                '3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'),
    'qwen': ('Qwen/Qwen3-1.7B-Base', 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1',
             '6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841',
             'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539')
}


def load(name):
    torch.set_num_threads(3)
    hub, rev, weights, tokens = MODELS[name]
    if name.upper() in os.environ:
        path = Path(os.environ[name.upper()])
    else:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(hub, revision=rev, allow_patterns=['*.json', 'model.safetensors']))
    for file, digest in [('model.safetensors', weights), ('tokenizer.json', tokens)]:
        with (path/file).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == digest
    tok = AutoTokenizer.from_pretrained(path, padding_side='left')
    tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    return tok, m.eval().requires_grad_(False)
