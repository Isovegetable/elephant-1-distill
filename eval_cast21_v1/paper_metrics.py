"""Full-list NDCG and three-way pair agreement, averaged equally over queries."""
import json
import math
import sqlite3
import sys
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent
ids = json.loads((base / 'ids.json').read_text())
gold = json.loads((base / 'labels.json').read_text())
groups = defaultdict(list)
for idx, row in enumerate(ids):
    groups[row['qid']].append(idx)

def dcg(gains):
    return sum(v / math.log2(rank + 2) for rank, v in enumerate(gains))

def relation(a, b):
    return (a > b) - (a < b)

for source in sys.argv[1:]:
    with sqlite3.connect(Path(source).resolve().as_uri() + '?mode=ro', uri=True) as db:
        pred = dict(db.execute('select idx, grade from predictions'))
    assert set(pred) == set(range(len(ids))) and len(ids) == len(gold) == 1000
    ndcg, accuracy = [], []
    for docs in groups.values():
        pairs = list(combinations(docs, 2))
        if pairs:
            accuracy.append(mean(relation(pred[i],pred[j]) == relation(gold[i],gold[j]) for i,j in pairs))
        ideal = dcg(sorted((2**gold[i]-1 for i in docs),reverse=True))
        if ideal:
            gains = []
            for _, block in groupby(sorted(docs,key=pred.get,reverse=True),key=pred.get):
                values = [2**gold[i]-1 for i in block]
                gains.extend([mean(values)] * len(values))
            ndcg.append(dcg(gains)/ideal)
    print(source, json.dumps(dict(full_ndcg=mean(ndcg), pairwise_accuracy=mean(accuracy),
                                  ndcg_queries=len(ndcg), pair_queries=len(accuracy))))
