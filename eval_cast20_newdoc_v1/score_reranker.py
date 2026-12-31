"""Blind scoring of the frozen CAsT 2021 manifest with the final A10 adapter."""
import hashlib, json, sqlite3, time, os, fcntl
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
root=Path.home()/"elephant-1-distill"
run=root/"reranker_a10"
data=root/"artifacts/stage2/direct_v1"
out=root/"eval_cast20_newdoc_v1/reranker_4b"
out.mkdir(exist_ok=True)
lock=(out/"score.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert os.environ["CUDA_VISIBLE_DEVICES"] in ("0","1")
state=json.loads((run/"production/checkpoint-1772/trainer_state.json").read_text())
assert state["global_step"]==1772 and state["epoch"]==2
final=run/"production/final"
tok=AutoTokenizer.from_pretrained(final)
model=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(run/"base",torch_dtype=torch.float16),final).cuda().eval()
def tokens(text):
    return tok.encode(text, add_special_tokens=False)
suffix = tokens("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
def prompt(messages):
    sysmsg, user = [m["content"] for m in messages[:2]]
    body = tokens(f"<|im_start|>system\n{sysmsg}<|im_end|>\n<|im_start|>user\n{user}")
    return body[:4093-len(suffix)] + suffix
inputs=(root/"eval_cast20_newdoc_v1/inputs.json").read_bytes()
assert hashlib.sha256(inputs).hexdigest()=="b59c71bec1daba7632d1faa265ae65376789d58c20a5f330fc4d3e8a7dc4b654"
system = json.loads((data/"train.jsonl").open().readline())["messages"][0]
cases = json.loads(inputs)
assert len(cases)==1000
model.eval()
options = [tokens(str(i))[0] for i in range(5)]
db = sqlite3.connect(out/"predictions.sqlite3")
db.execute("create table if not exists predictions(idx integer primary key, grade integer, digit_logits text, raw_token integer)")
done={i for i, in db.execute("select idx from predictions")}
db.execute("create table if not exists timing(seconds real)")
start = time.monotonic()
with torch.inference_mode():
    for i,case in enumerate(cases):
        if i in done: continue
        user = json.dumps({k:case[k] for k in ("query","url","title","snippet")},ensure_ascii=False)
        x = torch.tensor([prompt([system,{"content":user}])],device=model.device)
        v = model(input_ids=x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
        scores = v[options]
        assert torch.isfinite(scores).all()
        with db:
            db.execute("insert into predictions values(?,?,?,?)",(i,int(scores.argmax()),json.dumps(scores.tolist()),int(v.argmax())))
with db:
    db.execute("insert into timing values (?)",(time.monotonic()-start,))
assert db.execute("select count(*) from predictions").fetchone()[0]==1000
(out/"timing.json").write_text(json.dumps({"seconds":db.execute("select sum(seconds) from timing").fetchone()[0],"cases":len(cases),"prior_rows":len(done)}))
db.close()
