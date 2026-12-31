import csv
import json
from pathlib import Path
root = Path(__file__).resolve().parent
names = {'08b':'Qwen3.5-0.8B Stage 2', '2b':'Qwen3.5-2B Stage 2', '4b':'Qwen3.5-4B Stage 2', 'after_stage1_stage2_08b':'Qwen3.5-0.8B Stage 1 + 2', 'reranker_4b':'Qwen3-Reranker-4B Stage 2', 'teacher':'Elephant-1'}
rows = []
for model, name in names.items():
    data = json.loads((root/f'{model}.metrics.json').read_text())
    line = (root/f'{model}.paper.txt').read_text()
    paper = json.loads(line[line.index('{'):])
    rows.append([name, data['rows'], data['exact_acc'], data['within_one_acc'], paper['full_ndcg'], paper['pairwise_accuracy']])
out = root/'comparison.csv'
with out.with_suffix('.tmp').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['模型','样本数','精确 ACC','±1 ACC','Full NDCG','含平局 Pairwise Accuracy'])
    writer.writerows(rows)
out.with_suffix('.tmp').replace(out)
