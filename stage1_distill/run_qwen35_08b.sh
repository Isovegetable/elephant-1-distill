#!/usr/bin/env bash
set -euo pipefail
BASE=/home/chr/elephant-1-distill
PY=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
export PYTHONPATH=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site
export CUDA_VISIBLE_DEVICES=0
MODEL="$BASE/models/Qwen3.5-0.8B"
if [ ! -f "$MODEL/READY" ]; then
  "$PY" - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3.5-0.8B", local_dir=sys.argv[1], resume_download=True)
PY
  touch "$MODEL/READY"
fi
exec "$PY" "$BASE/stage1_distill/train_stage1.py" --model "$MODEL" --train-file "$BASE/artifacts/inters-stage1/processed/train.jsonl" --valid-file "$BASE/artifacts/inters-stage1/processed/valid.jsonl" --output-dir "$BASE/outputs/qwen35-08b-stage1" --per-device-train-batch-size 1 --gradient-accumulation-steps 32 --learning-rate 2e-5 --epochs 2 --max-length 4096 --save-before-eval --per-device-eval-batch-size 1 --validation-manifest "$BASE/stage1_distill/validation_923.json" "$@"
