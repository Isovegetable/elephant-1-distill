from pathlib import Path
import hashlib, json, math, os, sqlite3
from collections import defaultdict
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
here = Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
weights = here/'weights'
# Use the pinned local Python modules directly, including nested relative imports.
from weights.modeling_xlm_roberta import XLMRobertaForSequenceClassification
from weights.configuration_xlm_roberta import XLMRobertaFlashConfig
cfg = XLMRobertaFlashConfig.from_pretrained(weights)
cfg.use_flash_attn = False
model = XLMRobertaForSequenceClassification.from_pretrained(weights, config=cfg, torch_dtype=torch.float32).to('cuda').eval()
model._tokenizer = AutoTokenizer.from_pretrained(weights)
for name, folder in [('cast20','eval_cast20_newdoc_v1'),('cast21','eval_cast21_v1'),('self','eval_self1000_v1')]:
    data = (here.parent/folder/'inputs.json').read_bytes()
    states = json.loads(data)
    assert len(states)==1000
    out = here/name
    out.mkdir(exist_ok=True)
    db = sqlite3.connect(out/'scores.sqlite3')
    db.execute('create table if not exists config(key text primary key)')
    signature = hashlib.sha256(data + Path(__file__).read_bytes()).hexdigest()
    assert db.execute('select key from config').fetchall() in ([], [(signature,)])
    with db: db.execute('insert or ignore into config values (?)',(signature,))
    db.execute('create table if not exists predictions(idx integer primary key, grade real not null)')
    done = dict(db.execute('select idx,grade from predictions'))
    grouped = defaultdict(list)
    for i,r in enumerate(states):
        if i not in done: grouped[r['query']].append(i)
    for q,ix in grouped.items():
        docs = ['\n'.join(states[i][k] for k in ('url','title','snippet') if states[i].get(k)) for i in ix]
        with torch.inference_mode(): rows=model.rerank(q,docs,batch_size=8)
        assert sorted(int(r['index']) for r in rows)==list(range(len(ix)))
        with db:
            for row in rows:
                s=float(row['relevance_score'])
                assert math.isfinite(s) and 0<=s<=1
                db.execute('insert into predictions values(?,?)',(ix[int(row['index'])],s))
    assert db.execute('select count(*) from predictions').fetchone()==(1000,)
    db.close()
    print(name,'1000 saved',flush=True)
