"""Freeze a query-spread, grade-balanced sample of unseen CAsT 2020 passages."""
from pathlib import Path
import collections
import hashlib
import json
import unicodedata

here = Path(__file__).resolve().parent
repo = here.parents[1]
stage = repo / 'stage2_data/direct_v1'
cast = here.parent / 'CAsT'
def digest(b):
    return hashlib.sha256(b).hexdigest()
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())
def read(path):
    return [json.loads(line) for line in path.open()]
def freeze(name, value):
    dest = here / name
    payload = (json.dumps(value, ensure_ascii=False) + '\n').encode()
    if dest.exists():
        assert dest.read_bytes() == payload
    else:
        dest.write_bytes(payload)
    return digest(payload)

manifest = json.loads((stage/'manifest.json').read_text())
queries, bodies = set(), set()
for name, expected in manifest['files'].items():
    path = stage/name
    assert digest(path.read_bytes()) == expected
    for row in read(path):
        state = json.loads(row['messages'][1]['content'])
        queries.add(norm(state['query']))
        bodies.add(norm(state['snippet']))
cast_train = repo/'stage2_data/cast4k_v1/examples.jsonl'
assert digest(cast_train.read_bytes()) == manifest['cast_sha256']
used = {r['docid'] for r in read(cast_train)}
gold = {r['id']:r for r in read(cast/'evaluation-only/CAsT-2020-gold.jsonl')}
pool = collections.defaultdict(list)
def order(pair_id):
    return digest(('cast2020-seen-query-new-doc-v1:'+pair_id).encode())
for row in read(cast/'GPT-input/CAsT-2020.jsonl'):
    g = gold[row['id']]
    body = norm(row['passage'])
    if body and norm(row['query']) in queries and body not in bodies and g['docid'] not in used:
        pool[g['grade']].append((order(row['id']), g, row, body))
seen = set()
selected = []
counts = collections.Counter()
for grade in (4,3,2,1,0):
    candidates = sorted(pool[grade], key=lambda x:x[0])
    for _ in range(200):
        _, g, row, body = min((x for x in candidates if x[1]['docid'] not in used and x[3] not in seen), key=lambda x:counts[x[1]['qid']])
        selected.append((g,row))
        used.add(g['docid'])
        seen.add(body)
        counts[g['qid']] += 1
selected.sort(key=lambda x:order(x[0]['id']))
h = freeze('inputs.json',[dict(query=r['query'],url='',title='',snippet=r['passage']) for g,r in selected])
freeze('labels.json',[g['grade'] for g,r in selected])
freeze('ids.json',[{k:g[k] for k in ('id','qid','docid')} for g,r in selected])
freeze('manifest.json',dict(inputs_sha256=h,queries=len(counts),pairs=len(selected),grade_counts=dict(collections.Counter(g['grade'] for g,r in selected)),stage2_files=manifest['files']))
print((here/'manifest.json').read_text())
