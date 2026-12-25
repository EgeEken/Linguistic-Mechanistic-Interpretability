"""Check the blind pages against the unedited model outputs."""
import csv
import json
import re
from pathlib import Path

root = Path(__file__).parent
key = list(csv.DictReader((root/'key.csv').open()))
prompts = {r['id']:r for r in csv.DictReader((root/'prompts.tsv').open(), delimiter='\t')}
models = {}
for name in ['gaperon', 'qwen']:
    rows = map(json.loads, (root/f'{name}.jsonl').open())
    models[name] = {(r['lang'],r['id']):r for r in rows}
html = (root/'review.html').read_text()
pages, _ = json.JSONDecoder().raw_decode(html.split('const pages=',1)[1])
assert len(key) == len(pages) == 60
for p, r in zip(pages, key):
    lang, i = r['language'], r['id']
    assert p['prompt'] == prompts[i][lang] and (lang,i) == (p['lang'],p['id'])
    assert {r['A'],r['B']} == set(models)
    for k in 'AB':
        out = models[r[k]][lang,i]
        assert p[k] == dict(text=out['text'], end=out['end'])
for lang in ['TR','EN','FR']:
    md = (root/f'{lang}.md').read_text()
    actual = re.findall(r'^````text\n⟦(.*?)⟧\n````$', md, re.S|re.M)
    assert actual == [p[k]['text'] for p in pages if p['lang']==lang for k in 'AB']
print('All 120 decoded responses match the blind pages and key.')
