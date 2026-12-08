# Livox Mid-360 raw (no extrinsic: points and IMU in the same LiDAR frame) + FAST-LIO2 odometry, isolated ROS domain
import os
from launch import LaunchDescription
from launch_ros.actions import Node
D = os.path.dirname(os.path.abspath(__file__))
def generate_launch_description():
    livox = Node(package="livox_ros_driver2", executable="livox_ros_driver2_node", name="livox_lidar_publisher", output="screen",
                 parameters=[{"xfer_format": 1, "multi_topic": 0, "data_src": 0, "publish_freq": 10.0, "output_data_type": 0,
                              "frame_id": "livox_frame", "lvx_file_path": "", "user_config_path": os.path.join(D, "MID360_raw.json"),
                              "cmdline_input_bd_code": "livox0000000001"}])
    lio = Node(package="fast_lio", executable="fastlio_mapping", output="screen",
               parameters=[os.path.join(D, "fastlio_mid360.yaml"), {"use_sim_time": False},
                           # LIO_DENSE=1 (mapping): full-resolution /cloud_registered instead of the 0.5 m voxel one
                           {"publish.dense_publish_en": os.environ.get("LIO_DENSE", "0") == "1"}])
    return LaunchDescription([livox, lio])
