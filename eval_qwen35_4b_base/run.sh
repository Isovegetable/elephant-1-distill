#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>runner.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=1
site="$HOME/.local/share/chr-qwen4-fp8-smoke-v1"
export PYTHONPATH="$site/site"
py="$site/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12"
for dataset in cast20 cast21 self; do
  [[ -z $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) ]]
  echo "$(date -u) $dataset"
  "$py" -u score.py "$dataset"
done
