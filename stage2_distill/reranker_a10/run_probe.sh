#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/elephant-1-distill/reranker_a10"
exec 9>probe.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD/venv/lib/python3.12/site-packages:$HOME/.local/share/chr-qwen4-fp8-smoke-v1/site"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in $(seq 1 180); do
  if [[ -f checkpoint-295.zip ]] && venv/bin/python -c 'import json,pathlib; p=pathlib.Path("base"); assert all((p/x).is_file() for x in set(json.loads((p/"model.safetensors.index.json").read_text())["weight_map"].values()))'; then break; fi
  sleep 10
done
echo "654e0f93bac8bf3578ed30db71477e3d5988fb1c51eee8050715872e042ca507  checkpoint-295.zip" | sha256sum -c -
mkdir -p source295
unzip -oq checkpoint-295.zip -d source295
venv/bin/python - <<'PY'
import torch
from pathlib import Path
p=Path("source295")
s=torch.load(p/"rng_state_0.pth",map_location="cpu",weights_only=False)
if isinstance(s["cuda"],list): s["cuda"]=s["cuda"][0]
torch.save(s,p/"rng_state.pth")
PY
pids=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$pids" ]]
exec venv/bin/python -u train.py --checkpoint source295 --output probe295 --steps 6
