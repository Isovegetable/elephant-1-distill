from collections import defaultdict
from itertools import combinations, groupby
from statistics import mean
from pathlib import Path
import json
import sys
import math
import sqlite3

states = json.loads(Path('inputs.json').read_text())
gold = json.loads(Path('labels.json').read_text())
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+"?mode=ro",uri=True)
pred = dict(db.execute('select idx, grade from predictions'))
assert len(gold) == len(states) == 1000 and set(pred) == set(range(1000))
groups = defaultdict(list)
for i, state in enumerate(states):
    groups[state['query']].append(i)
def dcg(gains):
    return sum(g / math.log2(k+2) for k,g in enumerate(gains[:10]))
wins = pairs = 0
ndcg = []
for ids in groups.values():
    for i,j in combinations(ids, 2):
        if gold[i] != gold[j]:
            pairs += 1
            wins += (gold[i]-gold[j])*(pred[i]-pred[j]) > 0
    ideal = dcg(sorted((2**gold[i]-1 for i in ids), reverse=True))
    gains = []
    for _, tied in groupby(sorted(ids, key=pred.get, reverse=True), key=pred.get):
        values = [2**gold[i]-1 for i in tied]
        gains.extend([mean(values)] * len(values))
    if ideal:
        ndcg.append(dcg(gains)/ideal)
assert pairs > 0
print(json.dumps(dict(rows=len(pred), exact_acc=mean(pred[i]==g for i,g in enumerate(gold)), within_one_acc=mean(abs(pred[i]-g)<=1 for i,g in enumerate(gold)), pair_correct=wins, pair_total=pairs, pair_acc=wins/pairs, ndcg_at_10=mean(ndcg)), indent=2))
