#!/usr/bin/env bash
set -euo pipefail
base=/home/chr/elephant-1-distill
cd "$base/direct_stage2_v1"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site:$PWD"
py=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
model="$base/models/Qwen3.5-4B"
out="$base/outputs/direct-stage2-4b-v1"
exec 9>"$base/logs/direct-stage2-4b.lock"
flock -n 9
cmp stage2_distill/direct_v1_manifest.json "$base/artifacts/stage2/direct_v1/manifest.json"
"$py" - "$model" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-4B",revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",local_dir=sys.argv[1],
                  allow_patterns=["*.json","*.safetensors","*.txt","*.jinja","LICENSE"],max_workers=4)
PY
pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$pids" ]] || { echo 'GPU 1 occupied'; exit 1; }
exec "$py" -u -m stage2_distill.train_direct --model "$model" --data "$base/artifacts/stage2/direct_v1" --output "$out" "$@"
