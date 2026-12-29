"""Build a fixed, grade-balanced, unseen-query/unique-document diagnostic set."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata

root = Path.home()/'elephant-1-distill'
here = Path(__file__).resolve().parent
raw = here/'raw'
data = root/'artifacts/stage2/direct_v1'
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def sha(b):
    return hashlib.sha256(b).hexdigest()
def order(s):
    return sha(('cast21-balanced-v1:'+s).encode())
def dump(name, value):
    dest=here/name
    payload=(json.dumps(value,ensure_ascii=False)+'\n').encode()
    if dest.exists():
        assert dest.read_bytes()==payload
    else:
        temp=dest.with_suffix('.tmp')
        temp.write_bytes(payload)
        temp.replace(dest)
seen_queries, seen_text, seen_urls = set(), set(), set()
manifest=json.loads((data/'manifest.json').read_text())
for file, digest in manifest['files'].items():
    payload=(data/file).read_bytes()
    assert sha(payload)==digest
    for row in payload.splitlines():
        r=json.loads(json.loads(row)['messages'][1]['content'])
        seen_queries.add(norm(r['query']))
        seen_text.add(norm(r['snippet']))
        if r['url']: seen_urls.add(norm(r['url']).rstrip('/'))
topics={}
for t in json.loads((raw/'topics.json').read_text()):
    for turn in t['turn']:
        q=turn['manual_rewritten_utterance']
        if norm(q) not in seen_queries:
            topics[f"{t['number']}_{turn['number']}"]=q
pairs=[]
for line in (raw/'judgments.txt').read_text().splitlines():
    q,_,doc,g=line.split()
    if q in topics and doc.startswith('MARCO_D'):
        pairs.append((q,doc.removeprefix('MARCO_'),int(g)))
wanted={doc for _,doc,_ in pairs}
docs={}
assert (raw/'documents.gz.part').stat().st_size==8446274598
with gzip.open(raw/'documents.gz.part','rt',encoding='utf8') as f:
    for line in f:
        doc,rest=line.rstrip('\n').split('\t',1)
        if doc in wanted:
            url,title,body=rest.split('\t',2)
            if body.strip() and len(body.split())<=1200 and norm(body) not in seen_text and norm(url).rstrip('/') not in seen_urls:
                docs[doc]=(url,title,body)
pool=collections.defaultdict(list)
for q,doc,g in pairs:
    if doc in docs:pool[g].append((q,doc))
states=[]; gold=[]; ids=[]; used=set(); bodies=set(); usage=collections.Counter()
# Allocate scarce grades first; spread each grade across queries.
for grade in (4,3,2,1,0):
    candidates=sorted(pool[grade],key=lambda x:order('|'.join(x)))
    for _ in range(200):
        eligible=(x for x in candidates if x[1] not in used and norm(docs[x[1]][2]) not in bodies)
        q,d=min(eligible,key=lambda x:usage[x[0]])
        url,title,body=docs[d]; used.add(d);bodies.add(norm(body));usage[q]+=1
        states.append(dict(query=topics[q],title=title,url=url,snippet=body))
        gold.append(grade);ids.append(dict(qid=q,docid='MARCO_'+d))
ix=sorted(range(1000),key=lambda i:order(ids[i]['docid']))
for name,rows in [('inputs.json',states),('labels.json',gold),('ids.json',ids)]:
    dump(name,[rows[i] for i in ix])
summary=dict(pairs=len(ids),queries=len(usage),unique_docs=len(used),counts=dict(collections.Counter(gold)),inputs_sha256=sha((here/'inputs.json').read_bytes()),stage2_files=manifest['files'],source_sha256={n:sha((raw/n).read_bytes()) for n in ('topics.json','judgments.txt')})
dump('manifest.json',summary)
print(summary,flush=True)
