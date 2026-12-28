#!/bin/zsh
set -u
BASE="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$BASE/generate_queries_codex.py"
LOG="$BASE/generate_queries_gpt62astra.log"
PIDFILE="$BASE/generate_queries_gpt62astra.pid"
MONLOG="$BASE/query_generation_monitor.log"
while true; do
  rows=$(wc -l < "$BASE/queries_gpt62astra.jsonl" 2>/dev/null | tr -d ' ')
  if [[ "$rows" -ge 1500 ]]; then
    print -r -- "$(date '+%Y-%m-%d %H:%M:%S') complete rows=$rows" >> "$MONLOG"
    exit 0
  fi
  pid=$(cat "$PIDFILE" 2>/dev/null || true)
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    nohup python3 "$SCRIPT" --workers 4 --timeout 180 >> "$LOG" 2>&1 </dev/null &
    pid=$!
    print -r -- "$pid" > "$PIDFILE"
    print -r -- "$(date '+%Y-%m-%d %H:%M:%S') restarted pid=$pid rows=$rows" >> "$MONLOG"
  fi
  sleep 60
 done
