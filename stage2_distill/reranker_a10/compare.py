"""Compare Kaggle tqdm wall clock and single-GPU measured step times."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser()
parser.add_argument("kaggle_log", type=Path)
parser.add_argument("steps", type=Path)
args = parser.parse_args()
elapsed = {}
for step, clock in re.findall(r"(\d+)/1772 \[([\d:]+)<", args.kaggle_log.read_text(errors="replace")):
    seconds = 0
    for value in clock.split(":"):
        seconds = 60 * seconds + int(value)
    elapsed.setdefault(int(step), seconds)
rows = [json.loads(line) for line in args.steps.read_text().splitlines()]
assert len(rows) >= 6 and all(not r["skipped"] for r in rows)
measured = rows[1:]
kaggle = [elapsed[r["step"]] - elapsed[r["step"]-1] for r in measured]
a10 = [r["seconds"] for r in measured]
print(json.dumps(dict(first_step=measured[0]["step"],last_step=measured[-1]["step"],
                      kaggle_seconds=kaggle,a10_seconds=a10,kaggle_mean=mean(kaggle),a10_mean=mean(a10),
                      speedup=mean(kaggle)/mean(a10),peak_allocated_mib=max(r["peak_allocated_mib"] for r in rows)),
                 indent=2))
