#!/usr/bin/env bash
set -euo pipefail
cd /home/chr/elephant-1-distill
exec 9>logs/queue-2b.lock
flock -n 9 || exit 0
while true; do
  if processes=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) && [[ -z "$processes" ]]; then
    exec bash stage1_distill/run_qwen35_2b.sh
  fi
  sleep 60
done
