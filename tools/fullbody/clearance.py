"""Obstacle distances for driving from the site when the follow program is OFF (2026-12-09).

The follow program (tools/follow_real.py) writes /tmp/g1_clearance.json 5x a second: the nearest obstacle per
90-degree sector (front, left, back, right), from the Mid-360 lidar + the head D435 depth. teach_web.py's obstacle
avoidance (avoid_limit) and Hermes's short moves read it. With follow switched off nobody wrote it, so avoidance
had nothing to go on. This does the same job inside teach_web.py while follow is off:

  * lidar: cashier/mid360.Mid360 (UDP 56301; only one program can bind it, so it is closed the moment follow is
    wanted - follow needs ~30 s to start, this lets go within 0.2 s)
  * depth: frames handed in by teach_web's HeadCam (it already owns the head camera while follow is off); the
    upside-down lidar sees almost nothing straight ahead below ~1 m, the 47-deg-down camera covers 0.3-3 m there

Only while someone drives or a control page is open (demand() in the last DEMAND_S seconds): no load otherwise.
"""
import json
import math
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

OUT_FILE = "/tmp/g1_clearance.json"
DEMAND_S = 20.0           # keep the sensors on this long after the last page poll / move
DEPTH_STEP = 8            # every 8th pixel (as cashier/person_cam.py)
MAX_RANGE, Z_MIN, Z_MAX = 3.0, 0.08, 1.7
K_NEAREST = 6             # points needed before something counts as an obstacle (per sector)
CAM_MIN_X = 0.25          # the head camera sees the floor from ~0.3 m ahead: nearer = own feet / noise


def sectors(pts):
    """Nearest obstacle (z 0.1-1.6 m) per 90-deg sector: front, left, back, right (= tools/follow_real.sectors)."""
    o = pts[(pts[:, 2] > 0.1) & (pts[:, 2] < 1.6)]
    if not len(o):
        return [np.inf] * 4
    a = np.degrees(np.arctan2(o[:, 1], o[:, 0]))
    r = np.hypot(o[:, 0], o[:, 1])
    out = []
    for lo, hi in ((-45, 45), (45, 135), (135, 225), (-135, -45)):
        m = ((a >= lo) & (a < hi)) | ((a + 360 >= lo) & (a + 360 < hi))
        rs = np.sort(r[m])
        # the K-th nearest point, not the nearest: single stray returns (shiny floor, depth noise) read as 0.1-0.3 m
        # obstacles on 2026-12-09; the follow program also counts an obstacle from its 3rd point (cfg.min_pts)
        out.append(float(rs[min(K_NEAREST, len(rs)) - 1]) if len(rs) >= K_NEAREST else np.inf)
    return out


class _Floor:
    """Floor plane z = a x + b y + c under the head camera, fitted every frame.

    2026-12-10 false stops while walking with nothing ahead: the head camera sees the floor ~9 deg more tilted than
    its URDF pitch (z = 0.156 x: 9 cm "high" at 0.6 m, 34 cm at 2.5 m). PersonCam._floor rejects fits over 5 deg and
    looks for floor points within 15 cm of a flat z = 0, so the fit never took and the floor itself read as an
    obstacle 0.6 m ahead (front 0.6 m from the camera while the lidar saw nothing). Here: tilt up to 20 deg, floor
    points searched around the last plane (not a flat one), the first fit from the lowest points in each distance
    band."""
    MAX_SLOPE = 0.36            # tan(20 deg)

    def __init__(self):
        self.abc, self.ok_t = None, 0.0

    def __call__(self, p):
        near = np.hypot(p[:, 0], p[:, 1]) < 2.8
        if self.abc is None or time.time() - self.ok_t > 5.0:   # no plane yet / lost: lowest 30% per 25 cm band
            q = []
            for lo in np.arange(0.25, 2.8, 0.25):
                m = near & (p[:, 0] >= lo) & (p[:, 0] < lo + 0.25)
                if m.sum() >= 10:
                    z = p[m, 2]; q.append(p[m][z <= np.percentile(z, 30)])
            q = np.vstack(q) if q else np.zeros((0, 3))
        else:
            a, b, c = self.abc
            q = p[near & (np.abs(p[:, 2] - (a * p[:, 0] + b * p[:, 1] + c)) < 0.10)]
        coef = None
        for _ in range(3):
            if len(q) < 150:
                coef = None
                break
            A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
            coef, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
            q = q[np.abs(q[:, 2] - A @ coef) < 0.03]
        if coef is not None and len(q) >= 150 and abs(coef[0]) < self.MAX_SLOPE and abs(coef[1]) < self.MAX_SLOPE \
                and abs(coef[2]) < 0.25:
            self.abc, self.ok_t = coef, time.time()
        if self.abc is None:
            return np.zeros(len(p))
        a, b, c = self.abc
        return a * p[:, 0] + b * p[:, 1] + c


class Clearance:
    def __init__(self, follow_wanted):
        self.follow_wanted = follow_wanted
        self.t_demand = 0.0
        self.lock = threading.Lock()
        self.cam_pts, self.cam_t = np.zeros((0, 3)), 0.0
        self.rays, self.floor = None, _Floor()
        self.state = "off"
        threading.Thread(target=self._run, daemon=True, name="clearance").start()

    # ---- called by teach_web ----
    def demand(self):
        self.t_demand = time.time()

    def active(self):
        return time.time() - self.t_demand < DEMAND_S and not self.follow_wanted()

    def depth_frame(self, df, intr, scale):
        """one depth frame (pyrealsense2 depth_frame) from HeadCam; cheap no-op while not active"""
        if not self.active():
            return
        from cashier.person_cam import URDF_PITCH, optical_to_robot
        if self.rays is None or self.rays[1] != (intr.width, intr.height):
            us, vs = np.meshgrid(np.arange(DEPTH_STEP // 2, intr.width, DEPTH_STEP),
                                 np.arange(DEPTH_STEP // 2, intr.height, DEPTH_STEP))
            rays = np.c_[(us.ravel() - intr.ppx) / intr.fx, (vs.ravel() - intr.ppy) / intr.fy, np.ones(us.size)]
            self.rays = ((rays, (vs.ravel(), us.ravel())), (intr.width, intr.height))
        (rays, pix), _ = self.rays
        d = np.asanyarray(df.get_data())[pix] * scale
        ok = (d > 0.2) & (d < MAX_RANGE / 0.6)
        p = optical_to_robot(rays[ok] * d[ok, None], URDF_PITCH)
        p = p[np.hypot(p[:, 0], p[:, 1]) < MAX_RANGE]
        p[:, 2] -= self.floor(p)                            # height above the floor actually seen
        if self.floor.abc is None:                          # floor not found yet: no camera obstacles rather than floor
            p = p[:0]
        p = p[(p[:, 2] > Z_MIN) & (p[:, 2] < Z_MAX) & (p[:, 0] > CAM_MIN_X)]
        with self.lock:
            self.cam_pts, self.cam_t = p, time.time()

    # ---- own loop: lidar + writing the file ----
    def _run(self):
        from cashier.mid360 import Mid360
        lidar = None
        while True:
            try:
                if not self.active():
                    if lidar is not None:
                        lidar.close(); lidar = None      # frees UDP 56301 for the follow program
                    self.state = "follow" if self.follow_wanted() else "off"
                    time.sleep(0.2)
                    continue
                if lidar is None:
                    lidar = Mid360(max_points=20000)
                    self.state = "starting"
                pts = lidar.points() if lidar.age() < 0.5 else None
                with self.lock:
                    cam = self.cam_pts if time.time() - self.cam_t < 0.4 else None
                if pts is None and cam is None:
                    self.state = "no data"
                    time.sleep(0.2)
                    continue
                allp = np.vstack([x for x in (pts, cam) if x is not None])
                f, l, b, r = sectors(allp)
                # diagnosis 2026-12-10 (false stops while walking): which sensor makes "front", and its points
                f_lid = sectors(pts)[0] if pts is not None else None
                f_cam = sectors(cam)[0] if cam is not None else None
                if f < 1.2 and time.time() - getattr(self, "t_dump", 0) > 1.0:
                    self.t_dump = time.time()
                    try:
                        np.savez("/tmp/clear_dbg_%d.npz" % (int(time.time()) % 20), t=time.time(),
                                 lidar=pts if pts is not None else np.zeros((0, 3)),
                                 cam=cam if cam is not None else np.zeros((0, 3)),
                                 floor=self.floor.abc if self.floor.abc is not None else np.zeros(3))
                    except OSError:
                        pass
                self.state = "lidar+camera" if pts is not None and cam is not None else "lidar" if pts is not None \
                    else "camera"
                if pts is None:                   # camera only sees in front: the other sides are unknown -> 0
                    l = b = r = 0.0
                tmp = OUT_FILE + ".site"
                with open(tmp, "w") as fp:
                    json.dump({"t": time.time(), "src": "site:" + self.state,
                               "front": round(min(f, 99.0), 2), "left": round(min(l, 99.0), 2),
                               "back": round(min(b, 99.0), 2), "right": round(min(r, 99.0), 2),
                               "front_lidar": None if f_lid is None else round(min(f_lid, 99.0), 2),
                               "front_cam": None if f_cam is None else round(min(f_cam, 99.0), 2)}, fp)
                os.replace(tmp, OUT_FILE)
            except Exception as e:  # noqa: BLE001 - lidar port busy (follow starting), file errors: try again
                self.state = "error: %s" % str(e)[:80]
                if lidar is not None:
                    try:
                        lidar.close()
                    except Exception:  # noqa: BLE001
                        pass
                    lidar = None
                time.sleep(1.0)
                continue
            time.sleep(0.2)


if __name__ == "__main__":       # on the robot, follow off, nothing else holding the lidar: print distances
    c = Clearance(lambda: False)
    for _ in range(40):
        c.demand()
        time.sleep(0.5)
        try:
            print(c.state, open(OUT_FILE).read())
        except OSError:
            print(c.state)
