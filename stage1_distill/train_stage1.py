#!/usr/bin/env python3
"""Stage 1 LoRA SFT with loss masked to assistant completion tokens."""
import argparse, json, os
from pathlib import Path

def arguments():
 p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--train-file',required=True); p.add_argument('--valid-file',required=True); p.add_argument('--output-dir',required=True); p.add_argument('--max-length',type=int,default=4096); p.add_argument('--per-device-train-batch-size',type=int,default=8); p.add_argument('--per-device-eval-batch-size',type=int,default=4); p.add_argument('--gradient-accumulation-steps',type=int,default=2); p.add_argument('--learning-rate',type=float,default=2e-5); p.add_argument('--seed',type=int,default=20261224); p.add_argument('--epochs',type=float,default=2); p.add_argument('--lora-r',type=int,default=16); p.add_argument('--lora-alpha',type=int,default=32); p.add_argument('--resume-from-checkpoint'); p.add_argument('--tokenized-cache-dir'); p.add_argument('--validation-manifest'); p.add_argument('--save-before-eval',action='store_true'); p.add_argument('--dry-run',action='store_true'); return p.parse_args()

def validate(path,name):
 n=0
 with Path(path).open(encoding='utf-8') as f:
  for line in f:
   r=json.loads(line); m=r.get('messages')
   if not isinstance(m,list) or len(m)<3 or m[0].get('role')!='system' or m[1].get('role')!='user' or m[-1].get('role')!='assistant' or not m[-1].get('content'): raise ValueError(f'{name} row {n} invalid')
   n+=1
 return n

class CompletionOnlyCollator:
 def __init__(self,tokenizer): self.tokenizer=tokenizer
 def __call__(self,features):
  import torch
  labels=[f.pop('labels') for f in features]; batch=self.tokenizer.pad(features,return_tensors='pt'); padded=torch.full((len(labels),batch['input_ids'].shape[1]),-100,dtype=torch.long)
  for i,v in enumerate(labels): padded[i,:len(v)]=torch.tensor(v,dtype=torch.long)
  batch['labels']=padded; return batch

def main():
 a=arguments(); os.environ.setdefault('TOKENIZERS_PARALLELISM','false'); train_count=validate(a.train_file,'train'); valid_count=validate(a.valid_file,'validation'); effective=a.per_device_train_batch_size*int(os.environ.get('WORLD_SIZE','1'))*a.gradient_accumulation_steps
 if effective!=32: raise ValueError(f'effective batch size is {effective}, expected 32')
 if a.dry_run: print(json.dumps({'dry_run':True,'train_count':train_count,'valid_count':valid_count,'effective_batch_size':effective,'max_length':a.max_length,'loss_mask':'assistant_completion_only'},indent=2)); return
 try:
  from datasets import load_dataset
  from peft import LoraConfig,get_peft_model
  from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments
 except ImportError as e: raise SystemExit(f'Missing training dependency: {e.name}. Install from requirements-stage1.txt')
 from datasets import load_dataset, load_from_disk
 cache_dir=Path(a.tokenized_cache_dir or (Path(a.output_dir)/'tokenized_cache'))
 tok=AutoTokenizer.from_pretrained(a.model,use_fast=True); tok.pad_token=tok.pad_token or tok.eos_token
 if (cache_dir/'train').exists() and (cache_dir/'validation').exists():
  ds=load_from_disk(str(cache_dir))
 else:
  ds=load_dataset('json',data_files={'train':a.train_file,'validation':a.valid_file})
 def encode(row):
  messages=row['messages']; full=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False); prefix=tok.apply_chat_template(messages[:-1],tokenize=False,add_generation_prompt=True); ids=tok(full,truncation=True,max_length=a.max_length)['input_ids']; prefix_ids=tok(prefix,truncation=True,max_length=a.max_length)['input_ids']; cut=min(len(prefix_ids),len(ids)); labels=[-100]*cut+ids[cut:]
  if not any(x!=-100 for x in labels): raise ValueError('example has no assistant tokens after truncation')
  return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':labels}
 if not ((cache_dir/'train').exists() and (cache_dir/'validation').exists()):
  ds=ds.map(encode,remove_columns=ds['train'].column_names)
  cache_dir.parent.mkdir(parents=True,exist_ok=True); ds.save_to_disk(str(cache_dir))
 if a.validation_manifest:
  import hashlib
  manifest=json.loads(Path(a.validation_manifest).read_text())
  indices=manifest['indices']
  if hashlib.sha256(Path(a.valid_file).read_bytes()).hexdigest()!=manifest['source_sha256'] or len(ds['validation'])!=manifest['source_count']:
   raise ValueError('Validation source differs from the frozen split')
  if len(indices)!=923 or indices!=sorted(set(indices)) or min(indices)<0 or max(indices)>=valid_count:
   raise ValueError('Invalid frozen validation indices')
  ds['validation']=ds['validation'].select(indices)
  print(f"Frozen validation: {len(indices)} rows; training: {len(ds['train'])} rows",flush=True)
 model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype='auto'); model.config.use_cache=False; model=get_peft_model(model,LoraConfig(r=a.lora_r,lora_alpha=a.lora_alpha,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
 ta=TrainingArguments(output_dir=a.output_dir,num_train_epochs=a.epochs,learning_rate=a.learning_rate,per_device_train_batch_size=a.per_device_train_batch_size,per_device_eval_batch_size=a.per_device_eval_batch_size,gradient_accumulation_steps=a.gradient_accumulation_steps,bf16=True,logging_steps=40,eval_strategy='steps',eval_steps=80,save_steps=20,save_total_limit=3,weight_decay=.01,warmup_steps=0,lr_scheduler_type='cosine',gradient_checkpointing=True,ddp_find_unused_parameters=False,seed=a.seed,report_to='none')
 class PreEvalTrainer(Trainer):
  def _evaluate(self, trial, *args, **kwargs):
   if self.state.global_step > 0:
    self._save_checkpoint(self.model, trial)
    print(f"Saved pre-validation checkpoint at step {self.state.global_step}", flush=True)
   return super()._evaluate(trial, *args, **kwargs)

 trainer_class = PreEvalTrainer if a.save_before_eval else Trainer
 trainer=trainer_class(model=model,args=ta,train_dataset=ds['train'],eval_dataset=ds['validation'],data_collator=CompletionOnlyCollator(tok),processing_class=tok); trainer.train(resume_from_checkpoint=a.resume_from_checkpoint); trainer.save_model(a.output_dir); tok.save_pretrained(a.output_dir); Path(a.output_dir,'run_config.json').write_text(json.dumps(vars(a),indent=2),encoding='utf-8')
if __name__=='__main__': main()
