"""Livox Mid-360 point reader (UDP, Livox SDK2 point protocol) -> points in the robot frame.

Robot frame: x forward, y left, z UP FROM THE FLOOR (what cashier/follow.py expects), origin under the lidar.

On this G1 the Mid-360 sits in the head UPSIDE DOWN (measured 2026-11-25: floor is a flat plane at
z_sensor = +1.245 m, tilt < 0.4 deg). The URDF (mid360_joint, rpy 0 0.04 0) does not show the flip.
So: x_robot = x_s, y_robot = -y_s, z_robot = HEIGHT - z_s. If the sensor's x turns out to point backwards,
pass yaw180=True (tools/follow_real.py --check tells you which).

The lidar must send its points to this computer: its "point cloud host" setting (Livox key 0x0006) was changed
from 192.168.123.161:56301 (factory, the locomotion computer) to 192.168.123.164:56301 on 2026-11-25.
tools/livox_host.py reads / changes it.
"""
import socket
import struct
import threading
import time
from collections import deque

import numpy as np

HEADER = 36
PT_HIGH = np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "u1"), ("t", "u1")])   # data_type 1, mm
PT_LOW = np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("r", "u1"), ("t", "u1")])    # data_type 2, cm
HEIGHT = 1.245            # lidar above the floor when standing, m (floor-plane fit, 2026-11-25)


class Mid360:
    def __init__(self, host_ip="192.168.123.164", port=56301, height=HEIGHT, yaw180=False, window=0.1,
                 self_box=(0.22, 0.38), max_points=5000):
        """window: seconds of points per scan (the Mid-360 covers its field of view in ~0.1 s).
        self_box: (half length x, half width y) around the lidar treated as the robot's own body/arms."""
        self.height, self.yaw180, self.window = height, yaw180, window
        self.self_box, self.max_points = self_box, max_points
        self.chunks = deque()
        self.lock = threading.Lock()
        self.last_packet = 0.0
        self.packets = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.sock.bind((host_ip, port))
        self.sock.settimeout(0.5)
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            try:
                d, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:               # socket closed by close()
                break
            if len(d) < HEADER:
                continue
            n, dtype = struct.unpack_from("<H", d, 5)[0], d[10]
            if dtype == 1:
                p = np.frombuffer(d, PT_HIGH, count=n, offset=HEADER)
                xyz = np.c_[p["x"], p["y"], p["z"]].astype(np.float32) * 0.001
            elif dtype == 2:
                p = np.frombuffer(d, PT_LOW, count=n, offset=HEADER)
                xyz = np.c_[p["x"], p["y"], p["z"]].astype(np.float32) * 0.01
            else:
                continue
            now = time.time()
            with self.lock:
                self.chunks.append((now, xyz))
                while self.chunks and now - self.chunks[0][0] > self.window:
                    self.chunks.popleft()
                self.last_packet = now
                self.packets += 1

    def age(self):
        """Seconds since the last packet (inf before the first one)."""
        return time.time() - self.last_packet if self.last_packet else np.inf

    def raw(self):
        with self.lock:
            if not self.chunks:
                return np.zeros((0, 3), np.float32)
            return np.vstack([c for _, c in self.chunks])

    def to_robot(self, s):
        s = s[np.any(s != 0, axis=1)]                      # (0,0,0) = no return
        x, y, z = s[:, 0], -s[:, 1], self.height - s[:, 2]
        if self.yaw180:
            x, y = -x, -y
        return np.c_[x, y, z]

    def points(self):
        """Latest scan in the robot frame (N x 3), own body removed, at most max_points (random subset)."""
        p = self.to_robot(self.raw())
        bx, by = self.self_box
        p = p[~((np.abs(p[:, 0]) < bx) & (np.abs(p[:, 1]) < by))]
        if len(p) > self.max_points:
            p = p[np.random.choice(len(p), self.max_points, replace=False)]
        return p

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.sock.close()
