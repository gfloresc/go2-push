#!/bin/bash
# Jetson: Livox Mid-360 + FAST-LIO2 + UDP bridge to run_push.py (--lio 9873), on an isolated ROS domain
# (on domain 0 the Livox driver sees the robot's DDS traffic and dies of bad_alloc).
#   lidar/lio.sh start NAME | stop | status        logs in ~/go2push/repo/logs/lio/NAME_*.log
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
source /opt/ros/foxy/setup.bash; source /unitree/module/graph_pid_ws/install/setup.bash; source $HOME/go2push/lio_ws/install/setup.bash
HERE=$(cd "$(dirname "$0")" && pwd); CFG=$HERE/cfg; OUT=$HOME/go2push/repo/logs/lio; mkdir -p "$OUT"
halt() { pkill -f "[l]io_bridge.py"; pkill -INT -f "[l]io.launch.py"; sleep 2; pkill -9 -f "[f]astlio_mapping|[l]ivox_ros_driver2_node|[l]io.launch.py"; }
case "$1" in
  start) halt; cd "$CFG"
    setsid nohup ros2 launch lio.launch.py > "$OUT/$2_lio.log" 2>&1 < /dev/null &
    setsid nohup python3 -u "$HERE/lio_bridge.py" 9873 > "$OUT/$2_bridge.log" 2>&1 < /dev/null &
    sleep 15; tail -1 "$OUT/$2_bridge.log";;
  stop) halt; echo stopped;;
  status) pgrep -af "[f]astlio_mapping|[l]ivox_ros_driver2_node|[l]io_bridge" | cut -c1-100;;
esac
