"""People in the robot frame from the G1 head D435(i): YOLO (ids from a simple position tracker) on colour, distance from aligned depth.

Robot frame as in cashier/mid360.py: x forward, y left, origin under the lidar (z up from the floor).
Camera mount: URDF d435_joint (torso_link + (0.0576, 0.0175, 0.4299), pitched 0.83 rad = 47.6 deg DOWN).
The D435i's accelerometer measures the real pitch at start; it is used when it is within 10 deg of the URDF.
Pitched that far down the camera sees mostly legs beyond ~1.5 m; YOLO usually still finds the person.

It also gives OBSTACLE points from the depth image (every `step`-th pixel, robot frame, floor removed). They
are needed: the upside-down Mid-360 sees almost nothing in front of the robot (+-30 deg, below ~1 m; measured
2026-11-25, something on the head blocks it). The camera covers the floor from 0.3 m to ~3.8 m ahead.
"""
import math
import os
import threading
import time

import numpy as np

from cashier.appearance import LEG_KPTS, appearance_hist, hist_distance

URDF_PITCH = 0.8307767239493009
CAM_IN_TORSO = np.array([0.0576235, 0.01753, 0.42987])
LIDAR_IN_TORSO = np.array([0.0002835, 0.00003, 0.41618])
LIDAR_HEIGHT = 1.245


def optical_to_robot(p, pitch):
    """Camera optical frame (x right, y down, z forward) -> robot frame (see module doc)."""
    p = np.atleast_2d(p)
    link = np.c_[p[:, 2], -p[:, 0], -p[:, 1]]                      # d435_link: x fwd, y left, z up
    c, s = math.cos(pitch), math.sin(pitch)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    t = link @ R.T + CAM_IN_TORSO - LIDAR_IN_TORSO
    t[:, 2] += LIDAR_HEIGHT
    return t


REID_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "follow_reid.json")


def reid_params():
    """(leg keypoint minimum, re-ID distance threshold, source) from config/follow_reid.json
    (tools/train_follow_reid.py), else untrained defaults."""
    try:
        import json
        p = json.load(open(REID_FILE))
        return float(p["leg_kpt_min"]), float(p["reid_threshold"]), f"trained {p.get('trained', '?')}"
    except Exception:
        return 0.2, 0.5, "untrained defaults"


class PersonCam:
    def __init__(self, model="yolo11n-pose.pt", width=640, height=480, fps=15, conf=0.45, pitch=None,
                 detect=True, step=8, max_range=3.0, z_min=0.08, z_max=1.7, serial=None):
        """detect=False: depth obstacles only (no YOLO). serial: which RealSense (two are connected since
        2026-11-25: head 243222070967 looking 47 deg down, top-of-head 243622072690 looking level)."""
        import pyrealsense2 as rs
        os.environ["YOLO_AUTOINSTALL"] = "False"     # never pip-install on the robot (it tried to add "lap")
        os.environ["YOLO_OFFLINE"] = "True"
        from ultralytics import YOLO
        self.rs, self.conf = rs, conf
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(str(serial))
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.has_imu = True
        try:
            cfg.enable_stream(rs.stream.accel)
            prof = self.pipe.start(cfg)
        except RuntimeError as e:
            if "busy" in str(e).lower():
                raise SystemExit("D435 is busy: another program has it open (on the G1: "
                                 "sudo systemctl stop gym_assistant)") from e
            self.has_imu = False
            cfg.disable_stream(rs.stream.accel)
            prof = self.pipe.start(cfg)
        self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.pitch_imu = self._measure_pitch() if self.has_imu else None
        if pitch is not None:
            self.pitch, self.pitch_src = pitch, "given"
        elif self.pitch_imu is not None and abs(self.pitch_imu - URDF_PITCH) < math.radians(10):
            self.pitch, self.pitch_src = self.pitch_imu, "camera IMU"
        else:
            self.pitch, self.pitch_src = URDF_PITCH, "URDF"
        self.detect = detect
        self.imgsz = None
        if detect:                               # TensorRT engine if built (cashier/trt_model.py), else the .pt
            from cashier.trt_model import load_pose
            self.model, self.imgsz = load_pose(model, "head")
        else:
            self.model = None
        self.obst, self.obst_stamp = np.zeros((0, 3)), 0.0
        self.floor_abc, self.floor_c, self.floor_ok = np.zeros(3), 0.0, 0.0
        self.keep_frames, self._frame = False, None
        self.leg_min, self.reid_thr, self.reid_src = reid_params()
        self.rejected = 0
        self.max_range, self.z_min, self.z_max = max_range, z_min, z_max
        us, vs = np.meshgrid(np.arange(step // 2, width, step), np.arange(step // 2, height, step))
        i = self.intr                                     # pixel rays (distortion ignored: < 1 % here)
        self.rays = np.c_[(us.ravel() - i.ppx) / i.fx, (vs.ravel() - i.ppy) / i.fy, np.ones(us.size)]
        self.pix = (vs.ravel(), us.ravel())
        self.people = []            # [(track id, (x, y) robot frame, box xyxy, conf)]
        self.tracks = {}            # id -> (xy, time last seen)
        self.next_id = 1
        self.stamp = 0.0
        self.fps = 0.0
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _measure_pitch(self, secs=1.0):
        acc, t0 = [], time.time()
        while time.time() - t0 < secs:
            for f in self.pipe.wait_for_frames(1000):
                if f.is_motion_frame():
                    d = f.as_motion_frame().get_motion_data()
                    acc.append((d.x, d.y, d.z))
        if not acc:
            return None
        a = np.mean(acc, axis=0)
        # at rest the accelerometer reads "up": level camera = (0, -g, 0); pitched down by th: (0, -g cos, -g sin)
        return math.atan2(-a[2], -a[1])

    def _locate(self, depth_m, box):
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        u0, u1 = int(x0 + 0.3 * w), int(x1 - 0.3 * w)
        v0, v1 = int(y0 + 0.2 * h), int(y1 - 0.15 * h)
        patch = depth_m[max(v0, 0):max(v1, 1), max(u0, 0):max(u1, 1)]
        d = patch[(patch > 0.2) & (patch < 8.0)]
        if len(d) < 30:
            return None
        z = float(np.percentile(d, 30))              # nearer part of the patch = the body, not the wall behind
        u, v = (u0 + u1) / 2, (v0 + v1) / 2
        p = self.rs.rs2_deproject_pixel_to_point(self.intr, [u, v], z)
        return optical_to_robot(p, self.pitch)[0, :2]

    def _assign_ids(self, dets, now, gate=0.7, keep=1.5):
        """dets: [(xy, box, conf, hist, leg)] -> [(id, xy, box, conf, hist)].
        A detection keeps the id of the nearest track seen < keep s ago within gate m whose appearance also matches
        (re-ID threshold). Position-only ids changed every few seconds on 2026-11-25 (85 switches in 6200 cycles)
        and could pass to another person."""
        self.tracks = {i: v for i, v in self.tracks.items() if now - v[1] < keep}
        pairs = []
        for di, (xy, _, _, h, _) in enumerate(dets):
            for ti, (txy, _, th) in self.tracks.items():
                d = np.hypot(*(xy - txy))
                if d < gate and (th is None or hist_distance(h, th) <= self.reid_thr):
                    pairs.append((d, di, ti))
        pairs.sort()
        used_d, used_t, ids = set(), set(), {}
        for d, di, ti in pairs:
            if di not in used_d and ti not in used_t:
                ids[di] = ti
                used_d.add(di)
                used_t.add(ti)
        out = []
        for di, (xy, box, cf_, h, _) in enumerate(dets):
            if di not in ids:
                ids[di], self.next_id = self.next_id, self.next_id + 1
            old = self.tracks.get(ids[di])
            th = h if old is None or old[2] is None else 0.8 * old[2] + 0.2 * h
            self.tracks[ids[di]] = (xy, now, th)
            out.append((ids[di], xy, box, cf_, h))
        return out

    def _run(self):
        n, t_fps = 0, time.time()
        while self.running:
            try:
                fs = self.pipe.wait_for_frames(1000)
            except RuntimeError:
                continue
            fs = self.align.process(fs)
            cf, df = fs.get_color_frame(), fs.get_depth_frame()
            if not cf or not df:
                continue
            color = np.asanyarray(cf.get_data())
            raw = np.asanyarray(df.get_data())
            depth = raw * self.depth_scale
            if self.keep_frames:                              # for cashier/recorder.py
                mm = raw if abs(self.depth_scale - 0.001) < 1e-6 else (depth * 1000).astype(np.uint16)
                with self.lock:
                    self._frame = (time.time(), color.copy(), mm.copy())
            d = depth[self.pix]
            ok = (d > 0.2) & (d < self.max_range / 0.6)
            p = optical_to_robot(self.rays[ok] * d[ok, None], self.pitch)
            p = p[np.hypot(p[:, 0], p[:, 1]) < self.max_range]
            p[:, 2] -= self._floor(p)                     # height above the floor actually seen
            p = p[(p[:, 2] > self.z_min) & (p[:, 2] < self.z_max)]
            with self.lock:
                self.obst, self.obst_stamp = p, time.time()
            dets = []
            r = self.model.predict(color, classes=[0], conf=self.conf, verbose=False, half=True,
                                   **({'imgsz': self.imgsz} if self.imgsz else {}))[0] \
                if self.detect else None
            if r is not None and r.boxes is not None and len(r.boxes):
                kc = r.keypoints.conf.cpu().numpy() if (r.keypoints is not None and r.keypoints.conf is not None) \
                    else None
                for j, (box, cf_) in enumerate(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())):
                    # real people show knee/ankle keypoints; harness bars and shiny floor (seen as "person" at
                    # conf ~0.45 on 2026-11-25) do not. 2nd best of the 4 leg keypoints, threshold trained.
                    leg = float(np.sort(kc[j][LEG_KPTS])[-2]) if kc is not None else 1.0
                    if leg < self.leg_min:
                        self.rejected += 1
                        continue
                    xy = self._locate(depth, box)
                    if xy is not None:
                        dets.append((xy, box, cf_, appearance_hist(color, box), leg))
            people = self._assign_ids(dets, time.time())
            with self.lock:
                self.people, self.stamp = people, time.time()
            n += 1
            if time.time() - t_fps > 2.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def _floor(self, p):
        """Floor plane z = a x + b y + c fitted to this frame (measured 2026-11-25: the mount model leaves the floor
        4 cm high and tilted ~1 deg, so at 2-3 m the floor itself read as 10-30 cm obstacles). Walking sway changes
        it, hence per frame. Falls back to the last good fit."""
        # 2026-12-10: floor points searched around the last plane (was a flat z = floor_c) and tilts up to 20 deg
        # (was 5): the head camera sees the floor ~9 deg more tilted than the URDF says, every fit was rejected and
        # the floor itself read as an obstacle 0.6 m ahead -> stops with nothing in the way (tools/fullbody/clearance.py)
        a0, b0, _ = self.floor_abc
        m = (np.abs(p[:, 2] - (a0 * p[:, 0] + b0 * p[:, 1] + self.floor_c)) < 0.15) & (np.hypot(p[:, 0], p[:, 1]) < 2.8)
        q = p[m]
        for _ in range(3):
            if len(q) < 200:
                break
            A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
            coef, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
            res = q[:, 2] - A @ coef
            q = q[np.abs(res) < 0.03]
        else:
            if len(q) >= 200 and abs(coef[0]) < 0.36 and abs(coef[1]) < 0.36 and abs(coef[2]) < 0.25:   # < 20 deg, < 25 cm
                self.floor_abc, self.floor_c, self.floor_ok = coef, coef[2], time.time()
        a, b, c = self.floor_abc
        return a * p[:, 0] + b * p[:, 1] + c

    def frame(self):
        """(time, colour BGR, depth uint16 mm) of the newest frame, or None; needs keep_frames = True."""
        with self.lock:
            return self._frame

    def obstacles(self):
        """(depth obstacle points N x 3 robot frame, age in s)."""
        with self.lock:
            return self.obst, (time.time() - self.obst_stamp if self.obst_stamp else np.inf)

    def get(self):
        """(people, age in s)."""
        with self.lock:
            return list(self.people), (time.time() - self.stamp if self.stamp else np.inf)

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.pipe.stop()
