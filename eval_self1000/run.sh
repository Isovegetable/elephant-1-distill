#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export ELEPHANT_RUN_DIR="$(cd ../stage2_enterprise_a10 && pwd)"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site
PY=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
"$PY" -u evaluate_teacher.py
"$PY" metrics.py > metrics.json.tmp
mv metrics.json.tmp metrics.json
