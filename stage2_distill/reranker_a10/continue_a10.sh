#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/elephant-1-distill/reranker_a10"
exec 9>production.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD/venv/lib/python3.12/site-packages:$HOME/.local/share/chr-qwen4-fp8-smoke-v1/site"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$pids" ]]
checkpoint=${1:-probe295/checkpoint-301}
exec venv/bin/python -u train.py --checkpoint "$checkpoint" --output production --steps 1772
