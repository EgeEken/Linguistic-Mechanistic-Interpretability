"""Build the blind review pages from the original decoded outputs."""
import csv
import json
import random
from pathlib import Path

root = Path(__file__).parent
prompts = list(csv.DictReader((root/'prompts.tsv').open(), delimiter='\t'))
models = ['gaperon','qwen']
original = {}
for m in models:
    rows = [json.loads(line) for line in (root/f'{m}.jsonl').read_text().split('\n') if line]
    assert len(rows) == 60
    original[m] = {(r['id'],r['lang']): r for r in rows}

rng = random.Random(731)
pages, key = [], []
for lang in ['TR','EN','FR']:
    lines = [f'# {lang} · Continuations for blind review', '',
             'Each prompt has two unedited outputs. A and B are randomized separately per prompt.',
             'The marks ⟦ and ⟧ show the exact boundaries of generated text, including spaces. ⟦⟧ means an empty response.',
             'Stop labels distinguish an end token from the 48-token limit. A limit can cut off a word or sentence.', '',
             '[Review instructions](README.md) · [Scoring tool](review.html) · [Key after rating](key.csv)', '']
    for p in prompts:
        if not p[lang]:
            continue
        i = p['id']
        a, b = rng.sample(models,2)
        key.append([lang,i,a,b])
        page = dict(lang=lang, id=i, genre=p['genre'], prompt=p[lang])
        lines.extend([f"## {lang} {i} · {p['genre']}", '', p[lang], ''])
        for letter, name in zip('AB',[a,b]):
            row = original[name][i,lang]
            text, stop = row['text'], row['end']
            assert stop in ('EOS','limit') and (row['tokens'] == 48 if stop=='limit' else row['tokens']<48)
            assert '````' not in text
            lines.extend([f'**{letter}** · {stop}', '', '````text', '⟦'+text+'⟧', '````', ''])
            page[letter] = dict(text=text, end=stop)
        pages.append(page)
    (root/f'{lang}.md').write_text('\n'.join(lines))
assert len(pages)==60
with (root/'key.csv').open('w',newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['language','id','A','B'])
    w.writerows(key)
payload = json.dumps(pages,ensure_ascii=False).replace('<',r'\u003c')
(root/'review.html').write_text((root/'template.html').read_text().replace('/*PAGES*/',payload))
