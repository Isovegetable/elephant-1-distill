"""Read original Linux filesystem timestamps on the evaluation host."""
import csv
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

root = Path.home() / "elephant-1-distill"
folders = ["eval_cast20_newdoc_v1", "eval_cast21_v1", "eval_self1000_v1"]
writer = csv.writer(sys.stdout)
writer.writerow(["model", "cast20_seconds", "cast21_seconds", "self_seconds", "total_seconds"])
for model, cast, self_name in [
    ("Qwen3.5-0.8B Stage 2", "08b", "direct_08b_fp32_a10"),
    ("Qwen3.5-0.8B Stage 1+2", "after_stage1_stage2_08b", "after_stage1_stage2_08b"),
    ("Qwen3.5-2B Stage 2", "2b", "stage2_2b_v1"),
    ("Qwen3.5-4B Stage 2", "4b", "stage2_4b_v1"),
    ("Qwen3-Reranker-4B Stage 2", "reranker_4b", "reranker_4b"),
    ("Elephant-1", "", ""),
]:
    seconds = []
    for folder, name in zip(folders, [cast, cast, self_name]):
        path = root / folder / name / ("predictions.sqlite3" if name else "teacher.sqlite3")
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            assert db.execute("select count(distinct idx) from predictions where idx between 0 and 999 and grade between 0 and 4").fetchone() == (1000,)
        times = subprocess.check_output(["stat", "-c", "%w|%y", path], text=True).strip().split("|")
        start, end = [datetime.fromisoformat(t[:26]) for t in times]
        seconds.append((end-start).total_seconds())
    writer.writerow([model, *(round(t, 3) for t in [*seconds, sum(seconds)])])
