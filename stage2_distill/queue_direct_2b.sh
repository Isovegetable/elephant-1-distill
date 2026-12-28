#!/usr/bin/env bash
# Run on the A10 host after requesting the like-for-like 2B comparison.
set -euo pipefail
base=/home/chr/elephant-1-distill
cd "$base/direct_stage2_v1"
exec 9>"$base/logs/direct-stage2-2b.lock"
flock -n 9
small="$base/outputs/direct-stage2-08b-v1"
state="$small/checkpoint-1772/trainer_state.json"
echo "Waiting for the completed 0.8B run and GPU 1."
while :; do
    if [[ -s "$state" && -s "$small/adapter_model.safetensors" && -s "$small/tokenizer_config.json" ]] &&
       python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(not (s["global_step"] == s["max_steps"] == 1772))' "$state"; then
        if pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits) && [[ -z "$pids" ]]; then
            break
        fi
    fi
    sleep 30
done
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site:$PWD"
py=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
data="$base/artifacts/stage2/direct_v1"
cmp stage2_distill/direct_v1_manifest.json "$data/manifest.json"
echo "Launching direct Stage 2 from Qwen3.5-2B base weights."
exec "$py" -u -m stage2_distill.train_direct --model "$base/models/Qwen3.5-2B" --data "$data" --output "$base/outputs/direct-stage2-2b-v1"
