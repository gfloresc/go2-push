"""Record FAST-LIO /Odometry to CSV: t x y z qx qy qz qw (LiDAR IMU frame at start). Usage: python3 rec_odom.py out.csv SECONDS"""
import sys, time
import rclpy
from nav_msgs.msg import Odometry
rclpy.init(); n = rclpy.create_node("rec_odom")
f = open(sys.argv[1], "w"); t0 = time.time()
def cb(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    f.write(f"{time.time() - t0:.3f} {p.x:.4f} {p.y:.4f} {p.z:.4f} {q.x:.5f} {q.y:.5f} {q.z:.5f} {q.w:.5f}\n")
n.create_subscription(Odometry, "/Odometry", cb, 50)
while time.time() - t0 < float(sys.argv[2]):
    rclpy.spin_once(n, timeout_sec=0.1)
f.close()
