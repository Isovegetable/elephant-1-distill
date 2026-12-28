#!/usr/bin/env bash
set -euo pipefail
base=/home/chr/elephant-1-distill
cd "$base/direct_stage2_v1"
export PYTHONPATH="/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site:$PWD"
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false
py=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
data="$base/artifacts/stage2"
exec 9>"$base/logs/direct-stage2-v1.lock"
flock -n 9
# The scorer holds this flock for its entire lifetime, including DB commits.
exec 8<"$base/marco_teacher_5k/eval.lock"
flock -s 8
python3 -m stage2_distill.merge_direct --data "$data" --test "$base/eval_self1000_v1/inputs.json" --output "$data/direct_v1"
if [[ -n "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then
    echo "GPU 1 has another compute process; refusing to share it." >&2
    exit 1
fi
exec "$py" -u -m stage2_distill.train_direct --model "$base/models/Qwen3.5-0.8B" --data "$data/direct_v1" --output "$base/outputs/direct-stage2-08b-v1" "$@"
