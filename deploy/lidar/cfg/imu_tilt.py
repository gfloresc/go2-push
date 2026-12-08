"""Average the Livox IMU for N s at rest: gravity direction in the LiDAR frame -> mount tilt."""
import sys, time, math
import rclpy
from sensor_msgs.msg import Imu
rclpy.init(); n = rclpy.create_node("imu_tilt"); acc = []; gyr = []
n.create_subscription(Imu, "/livox/imu", lambda m: (acc.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)), gyr.append(m.angular_velocity.z)), 200)
t0 = time.time()
while time.time() - t0 < float(sys.argv[1]): rclpy.spin_once(n, timeout_sec=0.1)
k = len(acc); ax, ay, az = (sum(a[i] for a in acc) / k for i in range(3)); g = math.sqrt(ax*ax + ay*ay + az*az)
sd = math.sqrt(sum((math.sqrt(a[0]**2+a[1]**2+a[2]**2) - g)**2 for a in acc) / k)
print(f"n {k}  acc mean ({ax:.4f}, {ay:.4f}, {az:.4f}) |g| {g:.4f} (sd {sd:.4f})")
print(f"pitch about y: {math.degrees(math.atan2(-ax, az)):.2f} deg (x toward -g = nose down), roll about x: {math.degrees(math.atan2(ay, az)):.2f} deg")
