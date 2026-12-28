"""Score the frozen blind evaluation inputs on two T4s, with FP16 layer sharding."""
import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

def run(bundle):
    import torch
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print("Assigned GPUs:", cards, flush=True)
    assert len(cards) == 2 and all("T4" in name for name in cards)
    # Pin the same Transformers model implementation used in the reference run.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "accelerate>=1.0"], check=True)
    os.environ["HF_HOME"] = "/tmp/elephant-hf"
    from huggingface_hub import snapshot_download
    revision = "2e80345f1e41b2c1eaff8ae2538c0ac657210c44"
    path = Path(snapshot_download("baselabs/elephant-1", revision=revision,
                allow_patterns=["model.safetensors", "*.json", "chat_template.jinja"]))
    with (path / "model.safetensors").open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == "682f02348dfe4617dd21bba2915c12e805de8cf16327a61e895a831ea681d0ba"
    engine_src = bundle / "qev/engine.py"
    source = engine_src.read_text()
    old = 'device_map={"": str(self.device)}'
    assert source.count(old) == 1
    engine_src.write_text(source.replace(old, 'device_map="balanced", max_memory={0:"13GiB", 1:"13GiB"}'))
    sys.path.insert(0, str(bundle))
    from qev.engine import DecisionEngine
    from qev.schema import SystemOneRequest
    engine = DecisionEngine(str(path), device="cuda:0", dtype="float16", head_dtype="float16", fork_mode="sequential")
    assert {str(v) for v in engine.model.hf_device_map.values()} == {"0","1"}
    raw = (bundle / "inputs.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "e45dfb8605eec13311934e3233fe17eaeb53dac142a677875a5b8c5d1a8d6125"
    rows = json.loads(raw)
    assert len(rows) == 1000
    rubric = json.loads((bundle / "rubric.json").read_text())
    db = sqlite3.connect("/kaggle/working/teacher.sqlite3")
    db.execute("create table if not exists predictions(idx integer primary key, grade integer, probabilities text)")
    done = {i for i, in db.execute("select idx from predictions")}
    for i,state in enumerate(rows):
        if i in done:
            continue
        ans, meta = engine.decide(SystemOneRequest(state=state, questions={"relevance":rubric}),debug=True)
        logits = meta["diagnostics"]["relevance"]["slot_logits"][0]
        probs = [ans.answers["relevance"].probabilities[str(k)] for k in range(5)]
        assert len(logits)==5 and all(map(math.isfinite, logits)) and abs(sum(probs)-1)<1e-5
        with db:
            db.execute("insert into predictions values(?,?,?)",(i,max(range(5),key=logits.__getitem__),json.dumps(probs)))
        if i == 0 or (i+1)%50 == 0:
            print(f"Saved {i+1}/1000",flush=True)
