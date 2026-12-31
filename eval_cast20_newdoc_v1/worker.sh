#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="$1"
model="$2"
base="$HOME/elephant-1-distill"
site="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/site"
py="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12"
[[ -z $(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) ]]
case "$1/$model" in
  2/teacher)
    ELEPHANT_RUN_DIR="$base/stage2_enterprise_a10" PYTHONPATH="$site" "$py" -u score_teacher.py
    db=teacher.sqlite3 ;;
  3/reranker_4b)
    PYTHONPATH="$base/reranker_a10/venv/lib/python3.12/site-packages:$site" "$base/reranker_a10/venv/bin/python" -u score_reranker.py
    db=reranker_4b/predictions.sqlite3 ;;
  *) exit 2 ;;
esac
python3 paper_metrics.py "$db" > "$model.paper.txt"
python3 metrics.py "$db" > "$model.worker.tmp"
mv "$model.worker.tmp" "$model.metrics.json"
