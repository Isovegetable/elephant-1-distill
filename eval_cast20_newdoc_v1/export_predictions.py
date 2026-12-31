"""Join the six complete prediction snapshots to the frozen sample by input index."""
import csv
import json
import sqlite3
from pathlib import Path

root = Path(__file__).resolve().parent
ids = json.loads((root/'ids.json').read_text())
gold = json.loads((root/'labels.json').read_text())
states = json.loads((root/'inputs.json').read_text())
assert len(ids) == len(gold) == len(states) == 1000
models = ['08b', '2b', '4b', 'after_stage1_stage2_08b', 'reranker_4b', 'teacher']
grades = {}
for model in models:
    db = root/'teacher.sqlite3' if model == 'teacher' else root/model/'predictions.sqlite3'
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as conn:
        assert conn.execute('pragma integrity_check').fetchone() == ('ok',)
        scores = dict(conn.execute('select idx, grade from predictions'))
        assert set(scores) == set(range(1000)) and all(type(s) == int and 0 <= s <= 4 for s in scores.values())
        grades[model] = scores
with (root/'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['id','qid','docid','query','gold',*models])
    for i,r in enumerate(ids):
        writer.writerow([r['id'],r['qid'],r['docid'],states[i]['query'],gold[i],*(grades[m][i] for m in models)])
