import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

MODEL = "Qwen/Qwen3-Reranker-4B"
REV = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
root = Path("/kaggle/input")
data = next(p.parent for p in root.rglob("train.jsonl") if (p.parent / "inputs.json").exists())
out = Path("/kaggle/working/run")
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
assert torch.cuda.device_count() == 2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2))
manifest = json.loads((data / "manifest.json").read_text())
for name, sha in {**manifest["files"], "inputs.json":"50668a26d1038358756dd8c8908f92fc3c122124c149f7113c33a3fa05ccd535"}.items():
    assert hashlib.sha256((data / name).read_bytes()).hexdigest() == sha
seed = manifest["seed"]
set_seed(seed)
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
def tokens(text):
    return tok.encode(text, add_special_tokens=False)
suffix = tokens("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
def prompt(messages):
    sysmsg, user = [m["content"] for m in messages[:2]]
    body = tokens(f"<|im_start|>system\n{sysmsg}<|im_end|>\n<|im_start|>user\n{user}")
    return body[:4093-len(suffix)] + suffix
def encode(row):
    prefix = prompt(row["messages"])
    answer = tokens(row["messages"][-1]["content"] + "<|im_end|>\n")
    assert len(answer) == 3
    return {"input_ids":prefix + answer, "labels":[-100]*len(prefix) + answer}
class GradeTrainer(Trainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        # Long examples need extra backward workspace on a 16 GB T4.
        # Keep saved tensors on host at their original dtype.
        if inputs["input_ids"].shape[-1] >= 1024:
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                return super().training_step(model, inputs, num_items_in_batch)
        return super().training_step(model, inputs, num_items_in_batch)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")[0]
        pos = (labels != -100).nonzero().flatten()
        result = model(**inputs, logits_to_keep=pos-1, use_cache=False)
        loss = torch.nn.functional.cross_entropy(result.logits[0].float(), labels[pos])
        return (loss, result) if return_outputs else loss
class Segment(TrainerCallback):
    def on_step_end(self,args,state,control,**kw):
        if time.time() >= float(os.environ["SEGMENT_END"]):
            control.should_save = control.should_training_stop = True
        return control
settings = TrainingArguments(output_dir=str(out), num_train_epochs=2, learning_rate=2e-5,
    per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=16,
    fp16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":True},
    ddp_find_unused_parameters=False, seed=seed, data_seed=seed, weight_decay=.01,
    lr_scheduler_type="cosine", eval_strategy="steps", eval_steps=80, save_steps=20,
    save_total_limit=2, logging_first_step=True, logging_steps=40, report_to="none",
    prediction_loss_only=True)
with settings.main_process_first():
    ds = load_dataset("json",data_files={k:str(data / (k+".jsonl")) for k in ("train","valid")})
    ds = ds.map(encode, remove_columns=ds["train"].column_names)
model = AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float16)
model.config.use_cache=False

# Keep the two frozen vocabulary matrices in host memory on each DDP rank.
# Only token IDs, embeddings and the selected output logits cross devices.
class HostEmbedding(torch.nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.weight = embedding.weight.detach().cpu()
        self.padding_idx = embedding.padding_idx

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.cpu(), self.weight, self.padding_idx).to(ids.device)

class HostHead(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        assert head.bias is None
        self.weight = head.weight.detach().cpu()

    def forward(self, hidden):
        logits = torch.nn.functional.linear(hidden.to("cpu", dtype=self.weight.dtype), self.weight)
        return logits.to(hidden.device)

model.set_input_embeddings(HostEmbedding(model.get_input_embeddings()))
model.set_output_embeddings(HostHead(model.get_output_embeddings()))

model.enable_input_require_grads()
model = get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias="none",task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
trainer = GradeTrainer(model=model,args=settings,train_dataset=ds["train"],eval_dataset=ds["valid"],
    callbacks=[Segment()],processing_class=tok)
trainer.model_accepts_loss_kwargs = False
previous = sorted((p for p in root.rglob("trainer_state.json") if json.loads(p.read_text()).get("global_step",0) >= 120),key=lambda p:json.loads(p.read_text())["global_step"])
if not previous:
    raise RuntimeError("Recovery requires the preceding run's checkpoint")
checkpoint = previous[-1].parent
for filename in ("adapter_model.safetensors","optimizer.pt","scheduler.pt","rng_state_0.pth","rng_state_1.pth"):
    assert (checkpoint/filename).is_file(), filename
print("Resuming from", checkpoint, flush=True)
trainer.train(resume_from_checkpoint=str(checkpoint))
state = trainer.state
if rank == 0:
    (out / "progress.json").write_text(json.dumps({"step":state.global_step,"total":state.max_steps}))
if state.global_step == state.max_steps:
    trainer.save_model(str(out / "final"))
    if rank == 0:
        tok.save_pretrained(out / "final")
        system = json.loads((data/"train.jsonl").open().readline())["messages"][0]
        cases = json.loads((data/"inputs.json").read_text())
        assert len(cases)==1000
        model.eval()
        options = [tokens(str(i))[0] for i in range(5)]
        db = sqlite3.connect(out/"predictions.sqlite3")
        db.execute("create table predictions(idx integer primary key, grade integer, digit_logits text, raw_token integer)")
        start = time.monotonic()
        with torch.inference_mode():
            for i,case in enumerate(cases):
                user = json.dumps({k:case[k] for k in ("query","url","title","snippet")},ensure_ascii=False)
                x = torch.tensor([prompt([system,{"content":user}])],device=model.device)
                v = model(input_ids=x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
                scores = v[options]
                assert torch.isfinite(scores).all()
                with db:
                    db.execute("insert into predictions values(?,?,?,?)",(i,int(scores.argmax()),json.dumps(scores.tolist()),int(v.argmax())))
        (out/"timing.json").write_text(json.dumps({"seconds":time.monotonic()-start,"cases":len(cases)}))
        db.close()
