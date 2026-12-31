"""Compare original Qwen3.5-4B and the BF16 Stage 2 scorer on matched frozen inputs."""
import csv
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
workspace = Path(sys.argv[1]).resolve()
cast = workspace / '数据集调研'
datasets = {'cast20': cast/'CAsT2020已见查询1000', 'cast21':cast/'CAsT2021独立1000', 'self':workspace/'自建1000对蒸馏评测'}
evaluation = datasets['cast21']
seconds = {}
for line in (here/'timing.txt').read_text().splitlines():
    key, start, end = line.split('|')
    seconds[key] = (datetime.fromisoformat(end[:26])-datetime.fromisoformat(start[:26])).total_seconds()
rows, cases = [], []
for key, folder in datasets.items():
    labels = json.loads((folder/'labels.json').read_text())
    states = json.loads((folder/'inputs.json').read_text())
    ids = [{'qid':s['query']} for s in states] if key=='self' else json.loads((folder/'ids.json').read_text())
    stage = folder / ('stage2_4b_bf16_a10' if key=='self' else '4b')
    by_model = {}
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/'paper_metrics.py').write_bytes((evaluation/'paper_metrics.py').read_bytes())
        (work/'labels.json').symlink_to(folder/'labels.json')
        (work/'ids.json').write_text(json.dumps(ids))
        for model, db_path in [('base',here/key/'predictions.sqlite3'),('stage2',stage/'predictions.sqlite3')]:
            with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True) as db:
                assert db.execute('pragma integrity_check').fetchone()==('ok',)
                grades = dict(db.execute('select idx, grade from predictions'))
                assert set(grades)==set(range(1000)) and all(g in range(5) for g in grades.values())
            by_model[model] = grades
            m = json.loads(subprocess.check_output([sys.executable,evaluation/'metrics.py',db_path],cwd=folder))
            raw = subprocess.check_output([sys.executable,work/'paper_metrics.py',db_path],text=True)
            p = json.loads(raw[raw.index('{'):])
            rows.append(dict(dataset=key,model=model,rows=len(grades),exact_acc=m['exact_acc'],within_one_acc=m['within_one_acc'],full_ndcg=p['full_ndcg'],pair_acc_with_ties=p['pairwise_accuracy'],seconds=seconds[key+'/'+model]))
    cases.extend(dict(dataset=key,idx=i,gold=g,base=by_model['base'][i],stage2=by_model['stage2'][i]) for i,g in enumerate(labels))
for name, data in [('comparison.csv',rows),('per_item.csv',cases)]:
    with (here/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
print((here/'comparison.csv').read_text())
