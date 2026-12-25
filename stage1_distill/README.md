# Stage 1 multi-task SFT for Elephant-1 distillation

This directory contains the reproducible **first stage only**. It converts task records to ChatML JSONL and fine-tunes a Qwen3.5 student on the resulting multi-task examples. It does not call Elephant-1 and does not include the project evaluation sets.

## Prepare data

```bash
python preprocess_inters.py \
  --input /path/to/inters.jsonl \
  --output-dir artifacts/inters-stage1 \
  --seed 20261224 --valid-ratio 0.1
```

The input may be JSONL, a JSON list, or CSV. Use `--task-field`, `--input-field`, and `--target-field` when the source uses different names. The script writes train/valid JSONL, a manifest with SHA256 hashes and task counts, and performs format checks.

## Train (not run by this repository change)

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 train_stage1.py \
  --model Qwen/Qwen3.5-0.8B \
  --train-file artifacts/inters-stage1/train.jsonl \
  --valid-file artifacts/inters-stage1/valid.jsonl \
  --output-dir outputs/qwen35-08b-stage1 \
  --per-device-train-batch-size 8 --gradient-accumulation-steps 2 \
  --learning-rate 2e-5
```

For 2B use per-device batch size 4, accumulation 4, and learning rate `1.5e-5`.
