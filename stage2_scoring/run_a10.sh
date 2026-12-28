#!/usr/bin/env bash
set -eu
export ELEPHANT_RUN_DIR="${ELEPHANT_RUN_DIR:-/home/chr/elephant-1-distill/stage2_enterprise_a10}"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site
cd "$ELEPHANT_RUN_DIR"
exec /home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12 -u score_a10.py
