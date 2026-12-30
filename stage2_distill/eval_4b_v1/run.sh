#!/usr/bin/env bash
set -euo pipefail
cd /home/chr/elephant-1-distill
exec 9>logs/4b-eval-resume1440.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site
py=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)
[[ -z "$pids" ]]
for dataset in cast self; do
  date -u
  "$py" -u eval_4b_v1/score.py "$dataset"
done
(cd eval_cast21_v1 && python3 metrics.py 4b/predictions.sqlite3 >4b/metrics.json)
cp eval_self1000_v1/stage2_2b_v1/report.py eval_self1000_v1/stage2_4b_v1/
python3 eval_self1000_v1/stage2_4b_v1/report.py
date -u
exec bash stage1_distill/run_qwen35_2b.sh --resume-from-checkpoint "$PWD/outputs/qwen35-2b-stage1/checkpoint-1440" >>logs/2b-stage1-after-eval4b.log 2>&1
