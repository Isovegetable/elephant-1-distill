#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/elephant-1-distill"
for ds in cast20 cast21 self; do
  case "$ds" in
    cast20) stage=eval_cast20_newdoc_v1/4b ;;
    cast21) stage=eval_cast21_v1/4b ;;
    self) stage=eval_self1000_v1/stage2_4b_bf16_a10 ;;
  esac
  stat -c "$ds/base|%w|%y" eval_qwen35_4b_base/"$ds"/predictions.sqlite3
  stat -c "$ds/stage2|%w|%y" "$stage"/predictions.sqlite3
done
