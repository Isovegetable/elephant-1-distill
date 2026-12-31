"""Create a fixed grade-balanced CAsT 2019 calibration pilot. Run from workspace root."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, re, unicodedata
out=Path(__file__).resolve().parent
root=Path.cwd()
def norm(s): return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def fingerprint(s): return hashlib.sha256(('head01-v1:'+s).encode()).hexdigest()
def lines(path):
    with path.open() as f:
        for line in f: yield json.loads(line)
def shingles(s):
    words=norm(s).split()
    return set(zip(words,words[1:],words[2:],words[3:],words[4:])) or {tuple(words)}
# Prefix filtering for Jaccard >= 0.85: all matches must share a prefix element.
docs=[]; index=defaultdict(list); seen=set()
def prefix(s):
    import math
    return sorted(s)[:len(s)-math.ceil(0.85*len(s))+1]
def add(s):
    s=norm(s)
    if not s or s in seen: return
    seen.add(s); a=shingles(s); i=len(docs);docs.append(a)
    for k in prefix(a): index[k].append(i)
def duplicate(s):
    if norm(s) in seen: return True
    a=shingles(s)
    for i in {i for k in prefix(a) for i in index[k]}:
        b=docs[i]
        if min(len(a),len(b))>=0.85*max(len(a),len(b)) and len(a&b)>=0.85*len(a|b): return True
    return False
exclude_q=set();used_id=set();source_q=set()
for folder in ['数据集调研/CAsT2020已见查询1000','数据集调研/CAsT2021独立1000','自建1000对蒸馏评测']:
    p=root/folder
    for r in json.loads((p/'inputs.json').read_text()):exclude_q.add(norm(r['query']));add(r['snippet'])
    if (p/'ids.json').exists():used_id.update(r['docid'] for r in json.loads((p/'ids.json').read_text()))
for p in (root/'stage2_data/direct_v1').glob('*.jsonl'):
    for r in lines(p):
        x=json.loads(r['messages'][1]['content']);add(x['snippet']);source_q.add(norm(x['query']))
used_id.update(r['docid'] for r in lines(root/'stage2_data/cast4k_v1/examples.jsonl'))
cast=root/'数据集调研/CAsT'
gold={r['id']:r for r in lines(cast/'evaluation-only/CAsT-2019-gold.jsonl')}
pool=defaultdict(list)
for r in lines(cast/'GPT-input/CAsT-2019.jsonl'):
    g=gold[r['id']];q=norm(r['query'])
    if q not in exclude_q and g['docid'] not in used_id and norm(r['passage']) not in seen:
        pool[q].append((r,g))
queries=sorted(pool,key=fingerprint); held=set(queries[::5])
rows=[]; states=[]
for split,limit in [('fit',192),('valid',48)]:
    candidates=defaultdict(list)
    for q,items in pool.items():
        if (q in held)==(split=='valid'):
            for r,g in items:candidates[g['grade']].append((fingerprint(r['id']),r,g))
    for grade in [4,3,2,1,0]:
        count=0
        for _,r,g in sorted(candidates[grade]):
            if g['docid'] in used_id or duplicate(r['passage']):continue
            rows.append(dict(split=split,id=r['id'],qid=g['qid'],docid=g['docid'],grade=grade))
            states.append(dict(query=r['query'],url='',title='',snippet=r['passage']))
            used_id.add(g['docid']);add(r['passage']);count+=1
            if count==limit:break
        assert count==limit,(split,grade,count)
for name,obj in [('inputs.json',states),('sample.json',rows)]:
    payload=json.dumps(obj,ensure_ascii=False).encode()
    path=out/name
    if path.exists():assert path.read_bytes()==payload
    else:path.write_bytes(payload)
print([(s,len({norm(x['query']) for x,r in zip(states,rows) if r['split']==s}),sum(norm(x['query']) in source_q for x,r in zip(states,rows) if r['split']==s)) for s in ['fit','valid']])
