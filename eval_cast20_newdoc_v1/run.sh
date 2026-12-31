#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>runner.lock
flock -n 9
export CUDA_VISIBLE_DEVICES="${1:?GPU index required}"
[[ $CUDA_VISIBLE_DEVICES == 0 || $CUDA_VISIBLE_DEVICES == 1 ]]
base="$HOME/elephant-1-distill"
site="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/site"
py="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12"
export ELEPHANT_RUN_DIR="$base/stage2_enterprise_a10" PYTHONPATH="$site"
for model in 08b 2b 4b after_stage1_stage2_08b reranker_4b teacher; do
  db="$model/predictions.sqlite3"
  if [[ $model == teacher ]]; then db=teacher.sqlite3; fi
  if [[ -f "$model.metrics.json" ]]; then continue; fi
  while true; do
    busy=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $busy ]] && break
    sleep 20
  done
  echo "$(date -Is) starting $model"
  case "$model" in
    teacher) "$py" -u score_teacher.py ;;
    reranker_4b) PYTHONPATH="$base/reranker_a10/venv/lib/python3.12/site-packages:$site" "$base/reranker_a10/venv/bin/python" -u score_reranker.py ;;
    *) "$py" -u score_student.py "$model" ;;
  esac
  python3 paper_metrics.py "$db" > "$model.paper.txt"
  python3 metrics.py "$db" > "$model.metrics.tmp"
  mv "$model.metrics.tmp" "$model.metrics.json"
done
python3 table.py
