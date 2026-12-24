"""Loopback-only integration of the unified C++ process and synthetic sensors."""
import http.client
import json
import os
import random
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Bool


def check(program, root):
    assert os.environ["ROS_LOCALHOST_ONLY"] == "1"
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1", 0))
        port = port_probe.getsockname()[1]
    site = Path(root) / "site"
    site.mkdir()
    (site / "index.html").write_text("tiny-ui")
    args = [program, "serve", "--orb", "--legacy-axes", "--db", root,
            "--site", str(site), "--port", str(port),
            "--ros-args", "-r", "/cmd_vel:=/test/no_motion"]
    rclpy.init()
    n = rclpy.create_node("tinynav_runtime_test")
    raw, visual, health, motion = [], [], [], []
    n.create_subscription(Odometry, "/slam/odometry", raw.append, 20)
    n.create_subscription(Odometry, "/slam/odometry_visual", visual.append, 10)
    n.create_subscription(Bool, "/tinynav/tracking", health.append, 10)
    n.create_subscription(Twist, "/test/no_motion", motion.append, 10)
    base = "/camera/camera/"
    gyro = n.create_publisher(Imu, base + "imu", 4096)
    ci = [n.create_publisher(CameraInfo, base + side + "/camera_info", 10)
          for side in ("infra1", "infra2")]
    images = [n.create_publisher(Image, base + side + "/image_rect_raw", 10)
              for side in ("infra1", "infra2", "depth")]
    mono = Image(width=320, height=240, step=320, encoding="mono8")
    mono.data = random.Random(1).randbytes(320 * 240)
    depth = Image(width=320, height=240, step=1280, encoding="32FC1")
    depth.data = struct.pack("<f", 2.0) * (320 * 240)
    left = CameraInfo(width=320, height=240)
    left.k = [220., 0., 160., 0., 220., 120., 0., 0., 1.]
    left.p = [220., 0., 160., 0., 0., 220., 120., 0., 0., 0., 1., 0.]
    imu = Imu()
    imu.header.frame_id = "camera_imu"
    imu.linear_acceleration.z = 9.81
    child = subprocess.Popen(args)
    try:
        start = time.monotonic()
        while not all(p.get_subscription_count() for p in [gyro, *ci, *images]):
            assert time.monotonic() - start < 8 and child.poll() is None
            rclpy.spin_once(n, timeout_sec=0.02)
        # DDS discovery and HTTP listen readiness are independent.
        while True:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                conn.request("GET", "/device/status")
                assert not json.loads(conn.getresponse().read())["motionEnabled"]
                break
            except ConnectionRefusedError:
                assert child.poll() is None and time.monotonic() - start < 8
                time.sleep(0.02)
            finally:
                conn.close()
        stamp = n.get_clock().now().nanoseconds
        start = time.monotonic()
        for i in range(551):
            due = start + 0.005 * i
            while time.monotonic() < due:
                rclpy.spin_once(n, timeout_sec=0.001)
            at = rclpy.time.Time(nanoseconds=stamp + i * 5000000).to_msg()
            imu.header.stamp = at
            gyro.publish(imu)
            if i % 25 == 0:
                left.header.stamp = at
                left.p[3] = 0.
                ci[0].publish(left)
                left.p[3] = -13.2
                ci[1].publish(left)
                mono.header.stamp = depth.header.stamp = at
                for pub, msg in zip(images, [mono, mono, depth]):
                    pub.publish(msg)
        assert len(raw) >= 15 and len(visual) >= 4, (len(raw), len(visual))
        assert health and health[-1].data and not motion
    finally:
        child.send_signal(signal.SIGINT)
        try:
            result = child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise
        n.destroy_node()
        rclpy.shutdown()
        assert result == 0, result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        check(sys.argv[1], root)
