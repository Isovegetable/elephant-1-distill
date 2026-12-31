"""Compare matched FP32 and BF16 predictions. Run alongside the frozen evaluation sets."""
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
dataset = here.parent
evaluators = Path(sys.argv[1]).resolve()
inputs = json.loads((dataset/'inputs.json').read_text())
labels = json.loads((dataset/'labels.json').read_text())
assert len(inputs) == len(labels) == 1000
predictions = {}
stats = {}
with TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work/'paper_metrics.py').write_bytes((evaluators/'paper_metrics.py').read_bytes())
    (work/'ids.json').write_text(json.dumps([{'qid': r['query']} for r in inputs]))
    (work/'labels.json').symlink_to(dataset/'labels.json')
    for label, path in [('FP32', dataset/'stage2_4b_v1'), ('BF16', here)]:
        db_path = path/'predictions.sqlite3'
        with sqlite3.connect(db_path.as_uri()+'?mode=ro', uri=True) as conn:
            assert conn.execute('pragma integrity_check').fetchone() == ('ok',)
            grades = dict(conn.execute('select idx,grade from predictions'))
            assert set(grades) == set(range(1000)) and all(g in range(5) for g in grades.values())
        predictions[label] = grades
        stats[label] = json.loads(subprocess.check_output([sys.executable,evaluators/'metrics.py',db_path],cwd=dataset))
        line = subprocess.check_output([sys.executable,work/'paper_metrics.py',db_path], text=True)
        stats[label].update(json.loads(line[line.index('{'):]))
diffs = Counter()
changed_correct = Counter()
with (here/'per_item.csv').open('w', newline='',encoding='utf-8-sig') as stream:
    writer = csv.writer(stream)
    writer.writerow(['idx','human','FP32','BF16','BF16_minus_FP32'])
    for i,human in enumerate(labels):
        a,b = (predictions[label][i] for label in ('FP32','BF16'))
        writer.writerow([i,human,a,b,b-a])
        diffs[b-a] += 1
        if a!=b:
            changed_correct[(a==human,b==human)] += 1
stats['grade_delta_counts'] = dict(sorted(diffs.items()))
stats['changed_exact_outcomes'] = {str(k):v for k,v in changed_correct.items()}
(here/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
print(json.dumps(stats,indent=2))
