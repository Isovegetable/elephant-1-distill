"""Blind scoring of the fixed CAsT 2021 inputs with original Qwen weights."""
import sys
import time
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3

import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = Path(sys.argv[1]).resolve()
here = Path(__file__).resolve().parent
assert torch.backends.mps.is_available()
output = here / "08b_base_mac"
output.mkdir(exist_ok=True)
lock = (output / "score.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.set_num_threads(4)

assert not (model_path / "adapter_config.json").exists()
data = Path(sys.argv[2]).resolve()
inputs = (here / "inputs.json").read_bytes()
assert hashlib.sha256(inputs).hexdigest() == json.loads((here / "manifest.json").read_text())["inputs_sha256"]
states = json.loads(inputs)
assert len(states) == 1000
with (data / "train.jsonl").open() as f:
    system = json.loads(next(f))["messages"][0]
tok = AutoTokenizer.from_pretrained(model_path)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token
digits = [tok.encode(str(i), add_special_tokens=False) for i in range(5)]
assert all(len(v) == 1 for v in digits)
options = [v[0] for v in digits]
started = time.time()
db = sqlite3.connect(output / "predictions.sqlite3")
db.execute("create table if not exists predictions(idx integer primary key, grade integer not null, digit_logits text not null, raw_token integer not null)")
db.execute("create table if not exists config(fingerprint text primary key)")
fingerprint = hashlib.sha256(inputs + (model_path / "sha256.txt").read_bytes() +
                             system["content"].encode() + Path(__file__).read_bytes()).hexdigest()
assert db.execute("select fingerprint from config").fetchall() in ([], [(fingerprint,)])
with db:
    db.execute("insert or ignore into config values (?)", (fingerprint,))
done = {i for i, in db.execute("select idx from predictions")}
remaining = []
for i, state in enumerate(states):
    if i in done:
        continue
    user = {k:state[k] for k in ("query","url","title","snippet")}
    messages = [system, {"role":"user","content":json.dumps(user, ensure_ascii=False)}]
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True, return_dict=False)
    if len(ids) > 4093:
        # Reserve the training target (one digit, im_end and newline).
        suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        assert ids[-len(suffix):] == suffix
        ids = ids[:4093 - len(suffix)] + suffix
    remaining.append((len(ids), i, ids))
remaining.sort()
if remaining:
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    model = model.eval().to("mps")
    for start in range(len(remaining)):
        batch = remaining[start:start+1]
        x = tok.pad([{"input_ids":r[2]} for r in batch], return_tensors="pt").to("mps")
        with torch.inference_mode():
            logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        for row, values in zip(batch, logits):
            scores = values[options]
            assert torch.isfinite(scores).all()
            db.execute("insert into predictions values (?,?,?,?)",
                       (row[1], int(scores.argmax()), json.dumps(scores.tolist()), int(values.argmax())))
        db.commit()
        if start % 40 == 0:
            print("Saved",len(done)+start+len(batch),flush=True)
(output / "timing.json").write_text(json.dumps({"device":"Mac MPS","seconds":time.time()-started,"prior_rows":len(done)}))
print("Saved total",db.execute("select count(*) from predictions").fetchone()[0], "digit IDs",options,flush=True)
