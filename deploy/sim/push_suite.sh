#!/bin/bash
# Push sim2sim in MuJoCo: pushing + locomotion policies through the deployment code, box and robot
# poses from the simulated mocap. Usage: sim/push_suite.sh <out_dir> [--video] [push_policy.onnx]
set -u
cd "$(dirname "$0")/.."
OUT=$1; VIDEO=${2:-}; PUSH=${3:-../policies/push_3e/policy.onnx}
PY=~/unitree/.venv/bin/python
mkdir -p "$OUT"
# name | box DX DY DZ MASS | friction | box x y yaw | goal x y yaw
CASES="
c1 0.25 0.25 0.20 1.4 0.5 0.9 0.0 0.0 2.5 0.5 0.3
c2 0.15 0.15 0.10 2.7 0.6 1.0 0.3 0.0 2.8 -0.6 1.5
c3 0.25 0.40 0.10 0.9 0.4 1.2 -0.4 0.5 2.0 -1.8 -1.0
c4 0.15 0.15 0.30 1.4 0.5 0.8 0.0 0.0 3.0 0.0 0.0
c5 0.35 0.15 0.20 0.8 0.3 1.0 0.2 1.2 2.2 1.5 2.5
c6 0.35 0.40 0.30 3.0 0.7 1.1 0.0 0.0 2.6 -0.8 0.8
c7 0.25 0.25 0.20 0.3 0.3 0.9 -0.3 0.0 1.8 1.2 -2.0
c8 0.25 0.15 0.20 2.0 0.8 1.4 0.5 0.0 3.5 1.5 0.0
"
echo "$CASES" | grep . > "$OUT/cases.txt"
echo "$CASES" | while read -r N DX DY DZ M MU BX BY BYAW GX GY GYAW; do
  [ -z "$N" ] && continue
  V=""; [ "$VIDEO" = "--video" ] && V="--video $OUT/$N.mp4"
  MUJOCO_GL=egl $PY sim/mujoco_sim.py --duration 60 --stop_on_damp --box $DX $DY $DZ $M --box_friction $MU \
    --box_xy $BX $BY --box_yaw $BYAW --goal $GX $GY $GYAW --mocap_port 9870 $V --log $OUT/$N.truth.npy > $OUT/$N.sim.log 2>&1 &
  SIM=$!
  sleep 3
  timeout 70 $PY run_push.py --sim --push_policy "$PUSH" --box $DX $DY $DZ --goal $GX $GY $GYAW --log $OUT/$N.npz > $OUT/$N.ctrl.log 2>&1
  wait $SIM
  echo "$N box ${DX}x${DY}x${DZ} ${M}kg mu=$MU: $(grep RESULT $OUT/$N.ctrl.log) | $($PY sim/analyze_push.py $OUT/$N)"
done
