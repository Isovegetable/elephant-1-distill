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

import argparse
import math
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--steps", type=int, default=6)
args = parser.parse_args()
checkpoint = args.checkpoint.resolve()
state0 = json.loads((checkpoint/"trainer_state.json").read_text())
start_step = state0["global_step"]
root = Path(__file__).resolve().parent
data = root.parent / "artifacts/stage2/direct_v1"
MODEL = str(root / "base")
REV = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
assert os.environ["CUDA_VISIBLE_DEVICES"]=="1" and torch.cuda.device_count()==1
assert "A10" in torch.cuda.get_device_name(0)
assert (Path(MODEL)/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]==REV
manifest = json.loads((data / "manifest.json").read_text())
for name, sha in manifest["files"].items():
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
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")[0]
        pos = (labels != -100).nonzero().flatten()
        result = model(**inputs, logits_to_keep=pos-1, use_cache=False)
        loss = torch.nn.functional.cross_entropy(result.logits[0].float(), labels[pos])
        return (loss, result) if return_outputs else loss
class Segment(TrainerCallback):
    def on_train_begin(self, args, state, control, optimizer, lr_scheduler, **kw):
        ref = torch.load(checkpoint/"optimizer.pt",map_location="cpu",weights_only=True)
        actual = optimizer.state_dict()
        assert state.global_step == start_step and state.max_steps==state0["max_steps"]
        assert ref["state"] and actual["state"].keys()==ref["state"].keys()
        for key, value in ref["state"].items():
            for field in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(actual["state"][key][field].cpu(), value[field])
        sched = torch.load(checkpoint/"scheduler.pt",map_location="cpu",weights_only=True)
        assert lr_scheduler.state_dict()["last_epoch"] == sched["last_epoch"]
        assert trainer.accelerator.scaler.state_dict() == torch.load(checkpoint/"scaler.pt",map_location="cpu",weights_only=True)
        from safetensors.torch import load_file
        from peft import get_peft_model_state_dict
        old = load_file(str(checkpoint/"adapter_model.safetensors"))
        weights = get_peft_model_state_dict(trainer.model)
        assert old.keys()==weights.keys() and all(torch.equal(t, weights[k].detach().cpu()) for k,t in old.items())
        print("Verified adapter, optimizer, scheduler, scaler, global step",start_step,flush=True)

    def on_step_begin(self,args,state,control,**kw):
        torch.cuda.synchronize()
        self.started=time.monotonic()
        torch.cuda.reset_peak_memory_stats()

    def on_step_end(self,args,state,control,**kw):
        torch.cuda.synchronize()
        entry=dict(step=state.global_step,seconds=time.monotonic()-self.started,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   skipped=trainer.accelerator.optimizer_step_was_skipped)
        print("STEP",json.dumps(entry),flush=True)
        with (out/"steps.jsonl").open("a") as stream:
            stream.write(json.dumps(entry)+"\n")
        if state.global_step==start_step+stop_after:
            control.should_save = control.should_training_stop = True
        return control
stop_after=args.steps
settings = TrainingArguments(output_dir=str(out), num_train_epochs=2, learning_rate=2e-5,
    per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=32,
    fp16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":True},
    ddp_find_unused_parameters=False, seed=seed, data_seed=seed, weight_decay=.01,
    lr_scheduler_type="cosine", eval_strategy="steps", eval_steps=80, save_steps=20,
    save_total_limit=2, logging_first_step=True, logging_steps=1, report_to="none",
    prediction_loss_only=True)
with settings.main_process_first():
    ds = load_dataset("json",data_files={k:str(data / (k+".jsonl")) for k in ("train","valid")})
    ds = ds.map(encode, remove_columns=ds["train"].column_names)
model = AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float16)
model.config.use_cache=False

model.enable_input_require_grads()
model = get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias="none",task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
trainer = GradeTrainer(model=model,args=settings,train_dataset=ds["train"],eval_dataset=ds["valid"],
    callbacks=[Segment()],processing_class=tok)
trainer.model_accepts_loss_kwargs = False
trainer.train(resume_from_checkpoint=str(checkpoint))
assert trainer.state.global_step==min(start_step+stop_after,trainer.state.max_steps)
if trainer.state.global_step==trainer.state.max_steps:
    trainer.save_model(str(out/"final"))
    tok.save_pretrained(out/"final")
