"""Evaluate fixed readout rules on a frozen 1,000-pair dataset directory."""
import csv
import json
import math
import random
import sqlite3
import sys
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path
from statistics import mean

data = Path(sys.argv[1]).resolve()
out = Path(__file__).resolve().parent
gold = json.loads((data/'labels.json').read_text())
is_dev = data.name == 'CAsT2020已见查询1000'
is_self = data.name == '自建1000对蒸馏评测'
ids = ([{'qid':row['query']} for row in json.loads((data/'inputs.json').read_text())] if is_self else json.loads((data/'ids.json').read_text()))
groups = defaultdict(list)
for i,r in enumerate(ids):
    groups[r['qid']].append(i)
with sqlite3.connect((data/('stage2_4b_bf16_a10' if is_self else '4b')/'predictions.sqlite3').as_uri()+'?mode=ro', uri=True) as db:
    rows = db.execute('select idx,grade,digit_logits from predictions order by idx').fetchall()
assert len(rows)==len(ids)==len(gold)==1000
probabilities = []
scores = defaultdict(list)
for i,(idx,grade,raw) in enumerate(rows):
    logits=json.loads(raw)
    assert idx==i and len(logits)==5 and all(map(math.isfinite,logits))
    weights=[math.exp(x-max(logits)) for x in logits]
    p=[w/sum(weights) for w in weights]
    probabilities.append(p)
    expectation=sum(k*v for k,v in enumerate(p))
    gain=sum((2**k-1)*v for k,v in enumerate(p))
    assert grade==max(range(5),key=p.__getitem__)
    median=next(k for k in range(5) if sum(p[:k+1])>=0.5)
    for name,s in [('mode',grade),('nearest_mean',math.floor(expectation+0.5)),('median',median),('continuous_gain',gain)]:
        scores[name].append(s)
def relation(a,b):
    return (a>b)-(a<b)
def probability_relation(a, b):
    win = math.fsum(a[i] * b[j] for i in range(5) for j in range(i))
    loss = math.fsum(b[i] * a[j] for i in range(5) for j in range(i))
    tie = math.fsum(x * y for x, y in zip(a, b))
    if win > max(tie, loss):
        return 1
    if loss > max(tie, win):
        return -1
    return 0

def dcg(v):
    return sum(x/math.log2(k+2) for k,x in enumerate(v))
def evaluate(values):
    ndcg=[]; pairs=[]
    for docs in groups.values():
        ideal=dcg(sorted([2**gold[i]-1 for i in docs],reverse=True))
        if ideal:
            ordered=sorted(docs,key=values.__getitem__,reverse=True)
            gains=[]
            for _,block in groupby(ordered,key=values.__getitem__):
                g=[2**gold[i]-1 for i in block]
                gains.extend([mean(g)]*len(g))
            ndcg.append(dcg(gains)/ideal)
        if len(docs)>1:
            pairs.append(mean(relation(values[i],values[j])==relation(gold[i],gold[j]) for i,j in combinations(docs,2)))
    return ndcg,pairs
def ci(d):
    rng=random.Random(20261231)
    vals=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(5000))
    return (vals[124],vals[4874])
base=evaluate(scores['mode'])
if is_dev:
    assert abs(mean(base[0])-0.9123626193244926)<1e-12 and abs(mean(base[1])-0.5310897435897436)<1e-12
with (out/(data.name+'读分实验.csv')).open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['method','full_ndcg','pair_acc','exact','within_one','delta_ndcg_CI95','delta_pair_CI95'])
    for name,v in scores.items():
        if not is_dev and name not in ('mode','nearest_mean','median'):
            continue
        n,a=evaluate(v)
        row=[name,mean(n),mean(a),mean(b==g for b,g in zip(v,gold)) if name!='continuous_gain' else '',mean(abs(b-g)<=1 for b,g in zip(v,gold)) if name!='continuous_gain' else '',ci([x-y for x,y in zip(n,base[0])]),ci([x-y for x,y in zip(a,base[1])])]
        w.writerow(row);print(row)

    per_query = []
    rates = [0.5] * len(rows)  # Neutral rate for queries with no opponent.
    for docs in groups.values():
        if len(docs) < 2:
            continue
        correct = []
        points = dict.fromkeys(docs, 0)
        for i, j in combinations(docs, 2):
            outcome = probability_relation(probabilities[i], probabilities[j])
            points[i] += 1 + outcome  # Twice the points: win 2, draw 1, loss 0.
            points[j] += 1 - outcome
            correct.append(outcome == relation(gold[i], gold[j]))
        denominator = 2 * (len(docs) - 1)
        assert sum(points.values()) == len(docs) * (len(docs) - 1)
        for i in docs:
            rates[i] = points[i] / denominator
        per_query.append(mean(correct))
    grades = [math.floor(4 * r + 0.5) for r in rates]
    ndcg, _ = evaluate(rates)
    paired_delta = [a - b for a, b in zip(per_query, base[1])]
    row = ['probability_pair_fixed_winrate', mean(ndcg), mean(per_query),
           mean(a == b for a, b in zip(grades, gold)),
           mean(abs(a - b) <= 1 for a, b in zip(grades, gold)),
           ci([a - b for a, b in zip(ndcg, base[0])]), ci(paired_delta)]
    w.writerow(row)
    print(row, 'singletons', sum(len(docs) == 1 for docs in groups.values()))
