#!/usr/bin/env bash
set -euo pipefail
root="$HOME/elephant-1-distill"
cd "$root/after_stage1_v1"
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/site:$PWD:$root/direct_stage2_v1"
py="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12"
src="$root/outputs/qwen35-08b-stage1"
out="$root/outputs/after-stage1-stage2-08b-v1"
exec 9>"$root/logs/after-stage1-stage2-08b-v1.lock"
flock -n 9
pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$pids" ]]
python3 - "$src" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
s=json.loads((p/'checkpoint-11248/trainer_state.json').read_text())
assert s['global_step']==s['max_steps']==11248 and s['epoch']==2
assert (p/'adapter_model.safetensors').stat().st_size>0
PY
mkdir -p "$out"
if [[ ! -e "$out/tokens" ]]; then ln -s "$root/outputs/direct-stage2-08b-v1/tokens" "$out/tokens"; fi
exec "$py" -u stage2_distill/train_direct.py --model "$root/models/Qwen3.5-0.8B" --initial-adapter "$src" --data "$root/artifacts/stage2/direct_v1" --output "$out" "$@"
