"""Blind scoring of the sealed self-1000 inputs with the final Stage 2 adapter."""
import sys
import os
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

root = Path.home() / "elephant-1-distill"
dataset = sys.argv[1]
assert dataset in ("cast", "self") and os.environ["CUDA_VISIBLE_DEVICES"] == "1"
here = root / ("eval_cast21_v1" if dataset == "cast" else "eval_self1000_v1")
output = here / ("4b" if dataset == "cast" else "stage2_4b_v1")
output.mkdir(exist_ok=True)
lock = (output / "score.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.set_num_threads(12)
model_path = root / "models" / "Qwen3.5-4B"
adapter = root / "outputs" / "direct-stage2-4b-v1"
data = root / "artifacts/stage2/direct_v1"
manifest = json.loads((data / "manifest.json").read_text())
inputs = (here / "inputs.json").read_bytes()
assert hashlib.sha256(inputs).hexdigest() == (json.loads((here / "manifest.json").read_text())["inputs_sha256"] if dataset == "cast" else manifest["test_sha256"])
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
db = sqlite3.connect(output / "predictions.sqlite3")
db.execute("create table if not exists predictions(idx integer primary key, grade integer not null, digit_logits text not null, raw_token integer not null)")
db.execute("create table if not exists config(fingerprint text primary key)")
fingerprint = hashlib.sha256(inputs + (adapter / "adapter_model.safetensors").read_bytes() +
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
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16 if dataset == "cast" else torch.float32)
    model = PeftModel.from_pretrained(model, adapter).eval().cuda()
    for start in range(len(remaining)):
        batch = remaining[start:start+1]
        x = tok.pad([{"input_ids":r[2]} for r in batch], return_tensors="pt").to("cuda")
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
print("Saved total",db.execute("select count(*) from predictions").fetchone()[0], "digit IDs",options,flush=True)
