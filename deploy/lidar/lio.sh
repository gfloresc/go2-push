#!/bin/bash
# Jetson: Livox Mid-360 + FAST-LIO2 + UDP bridge to run_push.py (--lio 9873), on an isolated ROS domain
# (on domain 0 the Livox driver sees the robot's DDS traffic and dies of bad_alloc).
#   lidar/lio.sh start NAME | stop | status        logs in ~/go2push/repo/logs/lio/NAME_*.log
#   ROOM_MAP=file.npz lidar/lio.sh start NAME       also answers relocalization requests in that room map
#   lidar/lio.sh map NAME [SECONDS]                 robot standing still mid-room: record and build maps/NAME.npz
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
source /opt/ros/foxy/setup.bash; source /unitree/module/graph_pid_ws/install/setup.bash; source $HOME/go2push/lio_ws/install/setup.bash
HERE=$(cd "$(dirname "$0")" && pwd); CFG=$HERE/cfg; OUT=$HOME/go2push/repo/logs/lio; mkdir -p "$OUT"
halt() { pkill -f "[l]io_bridge.py"; pkill -INT -f "[l]io.launch.py"; sleep 2; pkill -9 -f "[f]astlio_mapping|[l]ivox_ros_driver2_node|[l]io.launch.py"; }
case "$1" in
  start) halt; cd "$CFG"
    setsid nohup ros2 launch lio.launch.py > "$OUT/$2_lio.log" 2>&1 < /dev/null &
    setsid nohup python3 -u "$HERE/lio_bridge.py" 9873 ${ROOM_MAP:+--map "$ROOM_MAP"} > "$OUT/$2_bridge.log" 2>&1 < /dev/null &
    sleep 15; tail -1 "$OUT/$2_bridge.log";;
  map) halt; cd "$CFG"; MAPS=$HOME/go2push/repo/maps; mkdir -p "$MAPS"
    LIO_DENSE=1 setsid nohup ros2 launch lio.launch.py > "$OUT/$2_map_lio.log" 2>&1 < /dev/null &
    sleep 12; python3 -u "$CFG/rec_cloud.py" "$MAPS/$2_rec.npz" "${3:-15}" && halt
    # the map comes from the first 38 s, standing still: with the walk the drift smears the floor (found at the
    # wrong height, the whole room was taken as obstacles)
    python3 "$HERE/room_map.py" build "$MAPS/$2_rec.npz" "$MAPS/$2.npz" --seconds 38;;
  stop) halt; echo stopped;;
  status) pgrep -af "[f]astlio_mapping|[l]ivox_ros_driver2_node|[l]io_bridge" | cut -c1-100;;
esac
