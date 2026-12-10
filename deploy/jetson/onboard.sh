#!/bin/bash
# Run the push without the PC: camera + tag detection and the push loop, all on the Jetson, detached from ssh, so
# the Ethernet cable can be unplugged once it is started. The remote does the rest (START, A; B damps).
#   ./onboard.sh start <name> <run_push.py args without --iface/--remote/--tags/--log>   # logs in ~/go2push/repo/logs/<name>
#   with --lio 9873 among the args the LiDAR odometry (lidar/lio.sh) is started too and gives the robot pose;
#   with --goal_map X Y YAW too, the goal is in the room map (maps/cuarto.npz) and the robot can start anywhere
#   ./onboard.sh status | stop
# Python environment: ~/go2push/venv (installed from wheels copied from the PC; see deploy/README.md).
cd "$(dirname "$0")/.."
halt() {  # stop the loop, then the push program (SIGINT: damps and saves its log), then the camera; wait for them
  pkill -f "[r]un_push_loop.sh"; pkill -INT -f "[r]un_push.py"
  for i in $(seq 15); do pgrep -f "[r]un_push.py" > /dev/null || break; sleep 1; done; pkill -9 -f "[r]un_push.py"
  pkill -INT -f "[t]ag_bridge.py --local"
  for i in $(seq 5); do pgrep -f "[t]ag_bridge.py --local" > /dev/null || break; sleep 1; done; pkill -9 -f "[t]ag_bridge.py --local"
  ./lidar/lio.sh stop > /dev/null
}
export PY=$HOME/go2push/venv/bin/python LD_LIBRARY_PATH=/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
case "$1" in
  start)
    # all 8 cores (nvpmodel 25W): in the 15W mode only 4 are online, tag detection falls to ~10 fps and pushes fail
    CORES=$(nproc)
    if [ "$CORES" -lt 8 ]; then
      echo "only $CORES CPU cores online: run 'sudo nvpmodel -m 3' (25W, 8 cores; persists) and start again"; exit 1
    fi
    echo "CPU: $CORES cores online, $(nvpmodel -q 2>/dev/null | grep -o 'NV Power Mode: .*')"
    NAME=$2; shift 2; OUT=$HOME/go2push/repo/logs/$NAME; mkdir -p "$OUT"
    halt
    setsid nohup "$PY" -u tag_bridge.py --local /dev/video4 --fps 15 --threads 4 --refine subpix --exposure ${EXPOSURE:-50} --gain ${GAIN:-128} ${RECORD:+--record "$OUT/camera"} \
      > "$OUT/bridge.log" 2>&1 < /dev/null &
    # --goal_map: the bridge also relocalizes in the room map (ROOM_MAP, default maps/cuarto.npz)
    case " $* " in *" --goal_map "*) export ROOM_MAP=${ROOM_MAP:-$HOME/go2push/repo/maps/cuarto.npz};; esac
    case " $* " in *" --lio "*) ./lidar/lio.sh start "$NAME" | sed "s/^/LiDAR: /";; esac
    setsid nohup ./run_push_loop.sh "$OUT" --iface eth10 --remote --tags 9871 "$@" > "$OUT/loop_stdout.log" 2>&1 < /dev/null &
    sleep 3; echo "started, logs in $OUT"; tail -2 "$OUT/bridge.log";;
  stop)
    halt; pgrep -af "[r]un_push|[t]ag_bridge|[f]astlio" || echo "stopped";;
  status)
    pgrep -af "[r]un_push|[t]ag_bridge" || echo "nothing running"
    L=$(ls -td "$HOME"/go2push/repo/logs/*/ 2>/dev/null | head -1); [ -n "$L" ] && { echo "== $L"; tail -3 "$L/loop.log" 2>/dev/null; tail -1 "$L/bridge.log"; };;
  *) sed -n 2,6p "$0";;
esac
