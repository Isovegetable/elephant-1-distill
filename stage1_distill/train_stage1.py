#!/usr/bin/env python3
"""Stage 1 LoRA SFT. Requires transformers, datasets, peft and accelerate."""
import argparse, json, os
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model",required=True); ap.add_argument("--train-file",required=True); ap.add_argument("--valid-file",required=True); ap.add_argument("--output-dir",required=True)
    ap.add_argument("--max-length",type=int,default=4096); ap.add_argument("--per-device-train-batch-size",type=int,default=8); ap.add_argument("--per-device-eval-batch-size",type=int,default=4); ap.add_argument("--gradient-accumulation-steps",type=int,default=2); ap.add_argument("--learning-rate",type=float,default=2e-5); ap.add_argument("--seed",type=int,default=20261224); ap.add_argument("--epochs",type=float,default=2); ap.add_argument("--lora-r",type=int,default=16); ap.add_argument("--lora-alpha",type=int,default=32); ap.add_argument("--resume-from-checkpoint")
    a=ap.parse_args(); os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
        from peft import LoraConfig, get_peft_model
    except ImportError as e: raise SystemExit(f"Missing training dependency: {e.name}. Install from requirements-stage1.txt")
    ds=load_dataset("json",data_files={"train":a.train_file,"validation":a.valid_file}); tok=AutoTokenizer.from_pretrained(a.model,use_fast=True); tok.pad_token=tok.pad_token or tok.eos_token
    def encode(row):
        prompt=tok.apply_chat_template(row["messages"],tokenize=False,add_generation_prompt=False)
        return tok(prompt,truncation=True,max_length=a.max_length)
    ds=ds.map(encode,remove_columns=ds["train"].column_names); model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype="auto")
    model=get_peft_model(model,LoraConfig(r=a.lora_r,lora_alpha=a.lora_alpha,lora_dropout=.05,bias="none",task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    args=TrainingArguments(output_dir=a.output_dir,num_train_epochs=a.epochs,learning_rate=a.learning_rate,per_device_train_batch_size=a.per_device_train_batch_size,per_device_eval_batch_size=a.per_device_eval_batch_size,gradient_accumulation_steps=a.gradient_accumulation_steps,bf16=True,logging_steps=40,eval_strategy="steps",eval_steps=80,save_steps=80,save_total_limit=2,weight_decay=.01,warmup_ratio=.03,lr_scheduler_type="cosine",gradient_checkpointing=True,ddp_find_unused_parameters=False,seed=a.seed,report_to="none")
    trainer=Trainer(model=model,args=args,train_dataset=ds["train"],eval_dataset=ds["validation"],data_collator=DataCollatorForLanguageModeling(tok,mlm=False),processing_class=tok); trainer.train(resume_from_checkpoint=a.resume_from_checkpoint); trainer.save_model(a.output_dir); tok.save_pretrained(a.output_dir); Path(a.output_dir,"run_config.json").write_text(json.dumps(vars(a),indent=2),encoding="utf-8")
if __name__ == "__main__": main()
