"""Single-GPU direct Stage 2 SFT from Qwen base weights."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from datasets import DatasetDict, load_dataset, load_from_disk
from peft import LoraConfig, PeftModel, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from stage1_distill.train_stage1 import CompletionOnlyCollator


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initial-adapter", type=Path)
    args = parser.parse_args()
    if args.resume and args.resume.resolve().parent != args.output.resolve():
        raise ValueError("Checkpoint must belong to this Stage 2 run")
    if (args.output / "adapter_config.json").exists() or (not args.resume and list(args.output.glob("checkpoint-*"))):
        raise ValueError("Run directory already contains trained weights")
    manifest = json.loads((args.data / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        assert hashlib.sha256((args.data / name).read_bytes()).hexdigest() == sha
    seed = manifest["seed"]
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    tok.pad_token = tok.pad_token or tok.eos_token

    def encode(row):
        messages = row["messages"]
        prompt = tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, return_dict=False)
        full = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
        assert full[:len(prompt)] == prompt, row["id"]
        answer = full[len(prompt):]
        assert tok.decode(answer, skip_special_tokens=True).strip() == messages[-1]["content"], row["id"]
        if len(full) > 4096:
            # A long passage can lose its tail. Retain the system rubric and assistant delimiters.
            suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
            assert prompt[-len(suffix):] == suffix
            prompt = prompt[:4096 - len(suffix) - len(answer)] + suffix
        return {"input_ids": prompt + answer, "attention_mask": [1] * (len(prompt) + len(answer)),
                "labels": [-100] * len(prompt) + answer}

    cache = args.output / "tokens"
    args.output.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        ds = load_from_disk(str(cache))
    else:
        files = {s: str(args.data / f"{s}.jsonl") for s in ("train", "valid")}
        raw = load_dataset("json", data_files=files)
        ds = DatasetDict({s: d.map(encode, remove_columns=d.column_names) for s, d in raw.items()})
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            stage = Path(tmp) / "tokens"
            ds.save_to_disk(str(stage))
            stage.rename(cache)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if args.initial_adapter:
        model = PeftModel.from_pretrained(model, args.initial_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    settings = TrainingArguments(output_dir=str(args.output), num_train_epochs=2, learning_rate=2e-5,
                                 per_device_train_batch_size=1, gradient_accumulation_steps=32,
                                 per_device_eval_batch_size=1, bf16=True, gradient_checkpointing=True,
                                 gradient_checkpointing_kwargs={"use_reentrant": False},
                                 seed=seed, data_seed=seed, weight_decay=0.01, lr_scheduler_type="cosine",
                                 eval_strategy="steps", eval_steps=80, save_steps=20, save_total_limit=3,
                                 logging_first_step=True, logging_steps=40, report_to="none")
    trainer = Trainer(model=model, args=settings, train_dataset=ds["train"], eval_dataset=ds["valid"],
                      processing_class=tok, data_collator=CompletionOnlyCollator(tok))
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model()
    tok.save_pretrained(args.output)


if __name__ == "__main__":
    main()
