#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/home/chr/elephant-1-distill
adapter="$base/outputs/direct-stage2-2b-v1"
exec 9>runner.lock
flock -n 9
while [[ ! -s manifest.json || ! -s "$adapter/adapter_model.safetensors" || ! -s "$adapter/tokenizer_config.json" ]]; do sleep 30; done
python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["global_step"]==s["max_steps"]==1772' "$adapter/checkpoint-1772/trainer_state.json"
while true; do
  if busy=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits) && [[ -z "$busy" ]]; then break; fi
  sleep 20
done
export CUDA_VISIBLE_DEVICES=1
export ELEPHANT_RUN_DIR="$base/stage2_enterprise_a10"
export PYTHONPATH=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site
py=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
for size in 2b 08b; do
  "$py" -u score_student.py "$size"
  python3 metrics.py "$size/predictions.sqlite3" > "$size/metrics.tmp"
  mv "$size/metrics.tmp" "$size/metrics.json"
done
"$py" -u score_teacher.py
python3 metrics.py teacher.sqlite3 > teacher_metrics.tmp
mv teacher_metrics.tmp teacher_metrics.json
