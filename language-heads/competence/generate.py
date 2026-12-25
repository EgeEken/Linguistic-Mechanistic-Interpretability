import csv
import json
import sys
import time

import torch

from model import ROOT, load


@torch.inference_mode()
def run(name):
    start = time.monotonic()
    tok, m = load(name)
    prompts = list(csv.DictReader((ROOT/'prompts.tsv').open(), delimiter='\t'))
    rows = [(p['id'], lang, p[lang]) for p in prompts for lang in ('TR','EN','FR') if p[lang]]
    assert len(rows) == len(set(x[2] for x in rows)) == 60
    smoke = tok(['Bir bardak su', 'The little boat crossed the lake'], return_tensors='pt', padding=True)
    test = m.generate(**smoke, max_new_tokens=2, do_sample=False, use_cache=True,
                      pad_token_id=tok.pad_token_id)
    expected = m(**smoke, logits_to_keep=1).logits[:, -1].argmax(1)
    assert torch.equal(test[:, -2], expected)
    print(name, 'smoke passed', time.monotonic()-start, flush=True)
    rows.sort(key=lambda r: len(tok.encode(r[2])))
    outputs = []
    for i in range(0, len(rows), 20):
        batch = rows[i:i+20]
        data = tok([p for _,_,p in batch], padding=True, return_tensors='pt')
        result = m.generate(**data, do_sample=False, use_cache=True, max_new_tokens=48,
                            pad_token_id=tok.pad_token_id)
        width = data.input_ids.size(1)
        assert torch.equal(result[:, :width], data.input_ids)
        for (key, lang, prompt), ids in zip(batch, result[:, width:].tolist()):
            stop = tok.eos_token_id in ids
            if stop:
                ids = ids[:ids.index(tok.eos_token_id)]
            text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            outputs.append(dict(id=key, lang=lang, input_tokens=len(tok.encode(prompt)),
                                tokens=len(ids), end='EOS' if stop else 'limit', text=text))
        print(i, 'elapsed', round(time.monotonic()-start, 1), flush=True)
    outputs.sort(key=lambda r: (r['id'], r['lang']))
    with (ROOT/f'{name}.jsonl').open('w') as f:
        for row in outputs:
            print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == '__main__':
    run(sys.argv[1])
