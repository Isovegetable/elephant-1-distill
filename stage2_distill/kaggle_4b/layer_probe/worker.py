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
out = Path("/kaggle/working/layer_probe")
out.mkdir(exist_ok=True)
torch.cuda.set_device(0)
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
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")[0]
        pos = (labels != -100).nonzero().flatten()
        assert pos.numel() == 3 and pos[0].item() == labels.numel() - 3
        result = model(**inputs, logits_to_keep=4, use_cache=False)
        loss = torch.nn.functional.cross_entropy(result.logits[0, :-1].float(), labels[-3:].to(result.logits.device))
        return (loss, result) if return_outputs else loss

class Probe(TrainerCallback):
    def on_step_begin(self, args, state, control, **kwargs):
        for device in (0, 1):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        self.start = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        for device in (0, 1):
            torch.cuda.synchronize(device)
        row = dict(step=state.global_step, seconds=time.monotonic()-self.start,
                   peak_mib=[torch.cuda.max_memory_allocated(i)/2**20 for i in (0, 1)])
        print("PROBE", row, flush=True)
        with (out/"steps.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        if state.global_step == 131:
            control.should_training_stop = True

settings = TrainingArguments(output_dir=str(out), num_train_epochs=2, learning_rate=2e-5,
    per_device_train_batch_size=1, gradient_accumulation_steps=32,
    fp16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":True},
    seed=seed, data_seed=seed, weight_decay=.01, lr_scheduler_type="cosine",
    eval_strategy="no", save_strategy="no", logging_steps=1, report_to="none")
ds = load_dataset("json",data_files=str(data/"train.jsonl"),split="train")
ds = ds.map(encode, remove_columns=ds.column_names)
# The input and output vocabulary weights are tied, so place both on device 0.
placement = {"model.embed_tokens":0, "model.rotary_emb":0, "lm_head":0, "model.norm":1}
placement.update({f"model.layers.{i}":0 if i < 16 else 1 for i in range(36)})
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float16,
                                             device_map=placement)
model.config.use_cache=False
model.enable_input_require_grads()
model = get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias="none",task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
assert {str(p.device) for p in model.parameters()} == {"cuda:0","cuda:1"}
trainer = GradeTrainer(model=model,args=settings,train_dataset=ds,callbacks=[Probe()],processing_class=tok)
trainer.model_accepts_loss_kwargs=False
assert trainer.is_model_parallel and trainer.args.train_batch_size == 1
checkpoint = next(p.parent for p in root.rglob("trainer_state.json")
                  if json.loads(p.read_text())["global_step"] == 120)
# Single-process Trainer looks for the unnumbered RNG file.
import numpy as np
cp = out/"resume"/"checkpoint-120"
cp.mkdir(parents=True)
for p in checkpoint.iterdir():
    if p.is_file():
        (cp/p.name).symlink_to(p)
rng=torch.load(checkpoint/"rng_state_0.pth", weights_only=False,map_location="cpu")
if isinstance(rng["cuda"],list):
    rng["cuda"]=rng["cuda"][0]
torch.save(rng,cp/"rng_state.pth")
print("PROBE resume", checkpoint, "global batch",32,"devices",placement,flush=True)
trainer.train(resume_from_checkpoint=str(cp))
assert trainer.state.global_step == 131
shutil.rmtree(cp.parent)
