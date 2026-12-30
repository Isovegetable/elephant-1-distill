#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/elephant-1-distill"
exec 9>logs/queue-4b-stage1-gpu0.lock
flock -n 9
prior=outputs/after-stage1-stage2-08b-v1
model="$PWD/models/Qwen3.5-4B"
out="$PWD/outputs/qwen35-4b-stage1"
data="$PWD/artifacts/inters-stage1/processed"
py="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12"
export PYTHONPATH="$HOME/.local/share/chr-qwen4-fp8-smoke-v1/site"
export CUDA_VISIBLE_DEVICES=0
args=(--model "$model" --train-file "$data/train.jsonl" --valid-file "$data/valid.jsonl"
      --output-dir "$out" --epochs 2 --learning-rate 1.5e-5 --per-device-train-batch-size 1
      --gradient-accumulation-steps 32 --per-device-eval-batch-size 1 --max-length 4096
      --validation-manifest "$PWD/stage1_distill/validation_923.json" --save-before-eval)
"$py" stage1_distill/train_stage1.py "${args[@]}" --dry-run
echo "Waiting for final 0.8B Stage 2 adapter and idle physical GPU 0"
while true; do
  if [[ -s "$prior/adapter_model.safetensors" && -s "$prior/tokenizer_config.json" ]] &&
     python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["global_step"]==s["max_steps"]==1772' "$prior/checkpoint-1772/trainer_state.json" &&
     pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits) && [[ -z "$pids" ]]; then
    break
  fi
  sleep 30
done
if [[ -s "$out/adapter_config.json" ]]; then exit 0; fi
if compgen -G "$out/checkpoint-*" >/dev/null && [[ $# -eq 0 ]]; then
  echo "Existing checkpoints found; specify --resume-from-checkpoint" >&2
  exit 1
fi
exec "$py" -u stage1_distill/train_stage1.py "${args[@]}" "$@"
