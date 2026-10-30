#!/bin/bash
# Locomotion acceptance test in MuJoCo (Unitree's model as is): demo and backward scripts at foot
# friction 0.4 and 0.8. Usage: sim/sim2sim_suite.sh <policy.onnx> <out_dir> [--video]
set -u
cd "$(dirname "$0")/.."
POLICY=$1; OUT=$2; VIDEO=${3:-}
PY=~/unitree/.venv/bin/python
mkdir -p "$OUT"
for MU in 0.4 0.8; do
  for SCRIPT in demo back; do
    DUR=$([ $SCRIPT = demo ] && echo 58 || echo 22)
    TAG=${SCRIPT}_mu$MU
    V=""; [ -n "$VIDEO" ] && [ $SCRIPT = demo ] && V="--video $OUT/$TAG.mp4"
    MUJOCO_GL=egl $PY sim/mujoco_sim.py --duration $DUR --foot_friction $MU $V --log $OUT/$TAG.truth.npy > $OUT/$TAG.sim.log 2>&1 &
    SIM=$!
    sleep 3
    timeout $((DUR + 12)) $PY run_loco.py --sim --script $SCRIPT --policy "$POLICY" --log $OUT/$TAG.ctrl.npz > $OUT/$TAG.ctrl.log 2>&1
    wait $SIM
    echo "== $TAG"; grep "DAMP" $OUT/$TAG.ctrl.log | grep -v "(exit)"
    $PY sim/analyze_loco.py $OUT/$TAG.ctrl.npz $OUT/$TAG.truth.npy
  done
done
