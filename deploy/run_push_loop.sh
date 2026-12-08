#!/bin/bash
# Repeated real pushes: relaunch run_push.py after every episode (success, time out or B), each with its own log.
# The robot waits lying down (PASSIVE) for START, then A; B still damps at once. Stop the loop with Ctrl-C.
#   ./run_push_loop.sh <out_dir> <run_push.py args without --log>      (PY=... picks the python)
OUT=$1; shift; mkdir -p "$OUT"; cd "$(dirname "$0")"
k=1; while [ -e "$OUT/run$k.npz" ] || [ -e "$OUT/run$k.log" ]; do k=$((k + 1)); done
while true; do
  echo "== attempt $k $(date +%T): waiting for START" | tee -a "$OUT/loop.log"
  echo y | "${PY:-$HOME/unitree/.venv/bin/python}" -u run_push.py "$@" --log "$OUT/run$k.npz" > "$OUT/run$k.log" 2>&1
  echo "   $(grep -E 'RESULT' "$OUT/run$k.log" | cut -c1-200)" | tee -a "$OUT/loop.log"
  k=$((k + 1)); sleep 3
done
