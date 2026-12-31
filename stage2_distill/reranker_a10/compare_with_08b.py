"""Build a two-stage ablation from completed local prediction snapshots."""
import csv
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[2]
cast = root / "数据集调研/CAsT2021独立1000"
selfset = root / "自建1000对蒸馏评测"
rows = []
for folder, name, paths in [
    (cast, "CAsT 2021", ["08b", "2b", "after_stage1_stage2_08b", "reranker_4b", "4b"]),
    (selfset, "自建集", ["stage2_08b_v1", "stage2_2b_v1", "after_stage1_stage2_08b", "reranker_4b", "stage2_4b_v1"]),
]:
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for filename in ["labels.json", "inputs.json"]:
            (work / filename).symlink_to(folder / filename)
        if folder == cast:
            (work / "ids.json").symlink_to(cast / "ids.json")
        else:
            states = json.loads((folder / "inputs.json").read_text())
            (work / "ids.json").write_text(json.dumps([{"qid": row["query"]} for row in states]))
        (work / "paper_metrics.py").write_bytes((cast / "paper_metrics.py").read_bytes())
        files = [folder / p / "predictions.sqlite3" for p in paths] + [folder / "teacher.sqlite3"]
        for model, db in zip(["0.8B Stage 2", "2B Stage 2", "0.8B Stage 1 + Stage 2", "4B reranker Stage 2", "Qwen3.5-4B Stage 2", "Elephant-1"], files):
            with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
                assert conn.execute("pragma integrity_check").fetchone() == ("ok",)
                assert conn.execute("select count(*) from predictions where grade between 0 and 4").fetchone() == (1000,)
            common = json.loads(subprocess.check_output([sys.executable, cast / "metrics.py", db], cwd=work))
            paper = subprocess.check_output([sys.executable, work / "paper_metrics.py", db], text=True)
            metrics = json.loads(paper[paper.index("{"):])
            rows.append(dict(dataset=name, model=model, **common, **metrics))
out = Path(__file__).with_name("comparison_with_reranker.csv")
with out.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(r["dataset"], r["model"], *(round(r[k], 5) for k in ["exact_acc","within_one_acc","pair_acc","ndcg_at_10","full_ndcg","pairwise_accuracy"]))
