#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/elephant-1-distill"
exec 9>logs/eval-after-stage1-08b.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/site"
py="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12"
pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)
[[ -z "$pids" ]]
for dataset in cast self; do
  date -u
  "$py" -u eval_after_stage1_08b/score.py "$dataset"
done
date -u
