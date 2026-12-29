#!/usr/bin/env bash
set -euo pipefail
cd /home/chr/elephant-1-distill
exec 9>logs/queue-2b.lock
flock -n 9
checkpoint="$PWD/outputs/qwen35-2b-stage1/checkpoint-540"
for file in adapter_model.safetensors optimizer.pt scheduler.pt rng_state.pth trainer_state.json; do
  test -s "$checkpoint/$file"
done
python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["global_step"]==540 and s["max_steps"]==11248' "$checkpoint/trainer_state.json"
final=outputs/direct-stage2-4b-v1
echo "Waiting for final 4B adapter and idle GPU 1. Stage 1 resume checkpoint: $checkpoint"
while true; do
  if [[ -s "$final/adapter_model.safetensors" && -s "$final/tokenizer_config.json" ]] &&
     python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["global_step"]==s["max_steps"]==1772' "$final/checkpoint-1772/trainer_state.json" &&
     pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits) && [[ -z "$pids" ]]; then
    py=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
    export CUDA_VISIBLE_DEVICES=1
    export PYTHONPATH=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site
    "$py" -u eval_self1000_v1/stage2_2b_v1/score_student.py
    python3 eval_self1000_v1/stage2_2b_v1/report.py
    exec bash stage1_distill/run_qwen35_2b.sh --resume-from-checkpoint "$checkpoint"
  fi
  sleep 30
done
