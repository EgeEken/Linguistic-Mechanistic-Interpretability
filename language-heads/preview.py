import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = '8b2f9657a669bbf565a3065066d775847ffad1ca'
MODEL = os.getenv('GAPERON', 'almanach/Gaperon-1.5B-ckpts')
PROMPTS = [
    'The train arrived at the station just before noon. The passengers',
    'Le train est arrivé à la gare juste avant midi. Les voyageurs',
    'Tren öğleden hemen önce gara ulaştı. Yolcular',
    'After two weeks without rain, the soil in the garden was dry. The gardener',
    'Après deux semaines sans pluie, la terre du jardin était sèche. Le jardinier',
    'İki haftadır yağmur yağmadığı için bahçenin toprağı kuruydu. Bahçıvan',
]


def load():
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side='left')
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16)
    return tok, model.eval().requires_grad_(False)


if __name__ == '__main__':
    tok, model = load()
    batch = tok(PROMPTS, padding=True, return_tensors='pt')
    print(model.num_parameters(), batch.input_ids.shape)
    with torch.no_grad():
        for _ in range(2):
            start = time.perf_counter()
            model(**batch, use_cache=False, logits_to_keep=1)
            print('padded tokens/s', batch.input_ids.numel() / (time.perf_counter() - start))
        out = model.generate(**batch, use_cache=True, do_sample=False, max_new_tokens=24,
                             pad_token_id=tok.eos_token_id)
    for prompt, row in zip(PROMPTS, out):
        print(prompt, '|', tok.decode(row[batch.input_ids.shape[1]:], skip_special_tokens=True))
