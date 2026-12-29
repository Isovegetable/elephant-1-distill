"""Run the teacher's evaluator verbatim against a student prediction snapshot."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

folder = Path(__file__).resolve().parent
parent = folder.parent
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    for name in ("inputs.json", "labels.json"):
        (work / name).symlink_to(parent / name)
    (work / "teacher.sqlite3").symlink_to(folder / "predictions.sqlite3")
    metrics = json.loads(subprocess.check_output([sys.executable, parent / "metrics.py"], cwd=work))
with sqlite3.connect((folder / "predictions.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
    assert db.execute("pragma integrity_check").fetchone() == ("ok",)
    metrics["predicted_counts"] = dict(db.execute("select grade,count(*) from predictions group by grade"))
(folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, indent=2))
