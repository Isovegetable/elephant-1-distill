import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
root = here.parents[1]
score_script = (here/'score.py').read_bytes()
metric = (root/'数据集调研/CAsT2021独立1000/paper_metrics.py').read_bytes()
results = []
scores = []
for tag, dataset, folder in [('cast20','CAsT 2020',root/'数据集调研/CAsT2020已见查询1000'),('cast21','CAsT 2021',root/'数据集调研/CAsT2021独立1000'),('self','自建集',root/'自建1000对蒸馏评测')]:
    inputs = (folder/'inputs.json').read_bytes()
    states = json.loads(inputs)
    gold = json.loads((folder/'labels.json').read_text())
    ids = json.loads((folder/'ids.json').read_text()) if tag!='self' else [{'qid':s['query']} for s in states]
    jina = here/tag/'scores.sqlite3'
    with sqlite3.connect(jina.as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()==('ok',)
        assert db.execute('select key from config').fetchone()==(hashlib.sha256(inputs+score_script).hexdigest(),)
        pred = dict(db.execute('select idx,grade from predictions'))
        assert set(pred)==set(range(1000))
        scores.extend([dataset,i,ids[i]['qid'],ids[i].get('docid',''),gold[i],pred[i]] for i in range(1000))
    with TemporaryDirectory() as temp:
        t=Path(temp)
        (t/'paper_metrics.py').write_bytes(metric)
        (t/'ids.json').write_text(json.dumps(ids))
        (t/'labels.json').write_text(json.dumps(gold))
        student=folder/('stage2_4b_v1' if tag=='self' else '4b')/'predictions.sqlite3'
        for name,path in [('Jina Reranker v2',jina),('Qwen3.5-4B Stage 2',student),('Elephant-1',folder/'teacher.sqlite3')]:
            raw=subprocess.check_output([sys.executable,t/'paper_metrics.py',path],text=True)
            m=json.loads(raw[raw.index('{'):])
            results.append([dataset,name,1000,m['full_ndcg'],m['pairwise_accuracy'],m['ndcg_queries'],m['pair_queries']])
for filename,header,rows in [('comparison.csv',['dataset','model','rows','full_ndcg','pair_acc_with_ties','ndcg_queries','pair_queries'],results),('scores.csv',['dataset','index','qid','docid','human_grade','jina_raw_score'],scores)]:
    with (here/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
