"""People all around the robot from the Insta360's 360 picture (replaces cashier/top_people.py's top RealSense).

A thread takes the newest 360 frame (cashier/insta360.InstaCam.eq_frame), cuts the band where people are (40 deg
above to 60 deg below the horizon: no ceiling, no own shoulders), runs the pose model on it (TensorRT engine
"insta", 1280x356 -> 384x1280 letterboxed) and gives each person, like TopPeople:
    xy (robot frame floor position), box, kp (17 COCO points) - pixels of the FULL 360 picture (2880x1440),
    conf, upper (re-ID vector or upper-body Lab histogram), upper_lab, lower, bearing (rad, + = left),
    src ("lidar" / "floor": where the distance came from)
The camera has no depth: distance from the lidar on the person's bearing (get(lidar_pts)), else from the ankles
on the floor (cashier/insta_geom.py, mount config/insta_mount.json). People at the picture's left/right edge (the
robot's back when the mount yaw is ~0) can be cut in two: the halves are merged by bearing.
3-D body points for arm copying / pointing: body_points(person) (cashier/lift3d.py).

    ip = InstaPeople(insta_cam, model_path)
    people, age = ip.get(lidar_pts)
"""
import math
import threading
import time

import numpy as np

from cashier.appearance import body_hist, body_lab
from cashier.insta_geom import lidar_range, load_mount, person_point, pix_to_ray
from cashier.lift3d import Lengths, eq_rays, lift

BAND = (math.radians(-40), math.radians(60))       # latitude band used (+ = down)
BAND_W = 1280
# Only the lens that faces the robot's front sees people (2026-12-10, recording 20261210_173433): the other half is
# ~47 % helmet, and the pose model calls the blue helmet a person (conf ~0.74, no body points) ~1x per frame.
FRONT_HALF_DEG = 95.0      # picture columns within +-this of the centre (robot front) are searched; None = all 360
MIN_KP = 5                 # body points with conf > 0.5 a real person shows (median 14); helmet ghosts show 0-2


def front_cols(W, half_deg=FRONT_HALF_DEG):
    """first / last+1 column of the front lens's part of a W-wide 360 picture (centre = robot front)"""
    if half_deg is None or half_deg >= 180:
        return 0, W
    w = int(round(W * half_deg / 360.0))
    return W // 2 - w, W // 2 + w


def real_person(kc, min_kp=MIN_KP):
    return int((np.asarray(kc) > 0.5).sum()) >= min_kp


class InstaPeople:
    def __init__(self, cam, model_path, conf=0.5, min_px=60, device=None, mount=None, max_hz=8.0, reid=None,
                 front_half_deg=FRONT_HALF_DEG, min_kp=MIN_KP):
        self.cam, self.conf, self.min_px = cam, conf, min_px            # min_px: box height in the 2880x1440 picture
        self.front_half_deg, self.min_kp = front_half_deg, min_kp
        self.min_dt = 1.0 / max_hz
        from cashier.trt_model import load_pose
        self.model, self.imgsz = load_pose(model_path, "insta")
        self.device = device
        self.mount = mount or load_mount()
        self.cam_meta = {"insta": True, "mount": self.mount,               # arm_copy / point_go switch on this
                         "lift": self.body_points}
        self.reid = reid
        self.lock = threading.Lock()
        self.people, self.stamp, self.fps, self.running = [], 0.0, 0.0, True
        self.past = []                          # the last ~1 s of (time, pose, lidar points): remember() / people_now()
        self.lidar_pts = None                   # newest lidar points (tools/follow_real.py), for locate()
        self.depth = None                       # no depth camera; body_points() lifts from rays instead
        self.color = None                       # the 360 picture of the people's frame (faces, re-ID crops)
        self.skip_reid = False
        self.lengths = Lengths()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _band(self, eq):
        """the people band of the front lens's columns, scaled to BAND_W wide: (image, first row, first column, scale)"""
        import cv2
        H, W = eq.shape[:2]
        r0 = int((BAND[0] / math.pi + 0.5) * H); r1 = int((BAND[1] / math.pi + 0.5) * H)
        c0, c1 = front_cols(W, self.front_half_deg)
        sx = BAND_W / (c1 - c0)
        bh = int(round((r1 - r0) * sx))
        return cv2.resize(eq[r0:r1, c0:c1], (BAND_W, bh), interpolation=cv2.INTER_AREA), r0, c0, sx

    def detect(self, eq):
        H, W = eq.shape[:2]
        band, r0, c0, sx = self._band(eq)
        kw = {"imgsz": self.imgsz} if self.imgsz else {"device": self.device, "imgsz": BAND_W}
        r = self.model.predict(band, classes=[0], conf=self.conf, verbose=False, **kw)[0]
        out = []
        if r.boxes is None or not len(r.boxes):
            return out
        B = r.boxes.xyxy.cpu().numpy() / sx; B[:, [1, 3]] += r0; B[:, [0, 2]] += c0
        C = r.boxes.conf.cpu().numpy()
        KX = r.keypoints.xy.cpu().numpy() / sx; KX[..., 1] += r0; KX[..., 0] += c0
        KC = r.keypoints.conf.cpu().numpy()
        for j, b in enumerate(B):
            if b[3] - b[1] < self.min_px or not real_person(KC[j], self.min_kp):
                continue
            pp = person_point(KX[j], KC[j], b, self.mount, None, W, H)        # floor estimate (lidar in get())
            d = pix_to_ray((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, self.mount, W, H)
            lab = body_lab(eq, b, "upper")
            out.append(dict(xy=None if pp is None else pp[0], src=None if pp is None else pp[2],
                            bearing=math.atan2(d[1], d[0]) if pp is None else pp[1], box=b, conf=float(C[j]),
                            upper=lab, upper_lab=lab, lower=body_hist(eq, b, "lower"), kp=KX[j], kc=KC[j],
                            size=(W, H)))
        if front_cols(W, self.front_half_deg) == (0, W):
            out = self._merge_seam(out, W)
        if self.reid is not None and out and not self.skip_reid:
            for p, e in zip(out, self.reid.embed(eq, [p["box"] for p in out])):
                p["upper"] = e
        return out

    @staticmethod
    def _merge_seam(ppl, W, edge=40):
        """a person standing on the picture's left/right edge is found twice (two halves): keep the bigger half"""
        left = [p for p in ppl if p["box"][0] < edge]
        right = [p for p in ppl if p["box"][2] > W - edge]
        drop = set()
        for a in left:
            for b in right:
                if abs(a["box"][1] - b["box"][1]) < 0.3 * (a["box"][3] - a["box"][1]):
                    small = a if (a["box"][2] - a["box"][0]) < (b["box"][2] - b["box"][0]) else b
                    drop.add(id(small))
        return [p for p in ppl if id(p) not in drop]

    def _run(self):
        last, n, t_fps = None, 0, time.time()
        while self.running:
            fr = self.cam.eq_frame()
            if fr is None or fr[0] == last:
                time.sleep(0.01)
                continue
            last = fr[0]
            t_det = time.time()
            try:
                ppl = self.detect(fr[1])
            except Exception as e:  # noqa: BLE001
                print("insta people:", e)
                time.sleep(0.2)
                continue
            with self.lock:
                self.people, self.stamp, self.color = ppl, fr[0], fr[1]
            n += 1
            time.sleep(max(0.0, self.min_dt - (time.time() - t_det)))
            if time.time() - t_fps > 2.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def locate(self, p, lidar_pts=None):
        """(xy, src) of one person: lidar on their bearing, else the floor estimate; (None, None) = no distance known
        (standing close, feet out of the picture, and no lidar return)"""
        pts = self.lidar_pts if lidar_pts is None else lidar_pts
        xy, src = p["xy"], p["src"]
        if pts is not None and len(pts):
            r = lidar_range(pts, p["bearing"])
            rf = None if xy is None else float(np.hypot(*xy))
            if r is not None and rf is not None and abs(r - rf) > max(0.6, 0.3 * rf):
                r = None                         # lidar hit something else on that line (chair, table, own frame)
            if r is not None:
                xy, src = np.array([r * math.cos(p["bearing"]), r * math.sin(p["bearing"])]), "lidar"
        return xy, src

    def get(self, lidar_pts=None):
        """people with a floor position: lidar distance on their bearing when the lidar has one, else the floor
        estimate; people with neither are left out (like TopPeople's reflection check: no lidar return where a
        far 'person' stands and no feet seen = most likely a reflection or a poster)."""
        with self.lock:
            ppl, stamp = list(self.people), self.stamp
        out = []
        for p in ppl:
            q = dict(p)
            if lidar_pts is not None and len(lidar_pts):
                q["xy"], q["src"] = self.locate(p, lidar_pts)
            if q["xy"] is not None:
                out.append(q)
        return out, time.time() - stamp

    def remember(self, t, pose, pts):
        """once per control cycle: where the robot was and what the lidar saw, for people_now()"""
        self.past.append((t, None if pose is None else tuple(pose), pts))
        while len(self.past) > 2 and self.past[0][0] < t - 1.2:
            self.past.pop(0)

    def people_now(self, now, pose, max_age=0.8):
        """(people, age) with positions in the robot's frame of NOW. While following, results come ~4 times a second and
        are 0.2-0.5 s old; they were thrown away after 0.3 s, so the tracker had the 360 camera in only 26 % of the cycles
        (2026-12-11, tools/replay_insta.py: on the right person 74 -> 92 % and 43 -> 97 %). Here each person's distance
        is taken from the lidar of the picture's own moment, then moved by the odometry."""
        with self.lock:
            ppl, stamp = list(self.people), self.stamp
        age = now - stamp
        if age >= max_age or pose is None or not self.past:
            return [], age
        t, old, pts = min(self.past, key=lambda h: abs(h[0] - stamp))
        if old is None or abs(t - stamp) > 0.3:
            return [], age
        co, so, cn, sn = math.cos(old[2]), math.sin(old[2]), math.cos(pose[2]), math.sin(pose[2])
        out = []
        for p in ppl:
            xy, src = self.locate(p, pts)
            if xy is None:
                continue
            wx, wy = old[0] + co * xy[0] - so * xy[1] - pose[0], old[1] + so * xy[0] + co * xy[1] - pose[1]
            out.append(dict(p, xy=np.array([cn * wx + sn * wy, -sn * wx + cn * wy]), src=src))
        return out, age

    def body_points(self, person, optical=True):
        """3-D shoulders / elbows / wrists / hips / knees / ankles of a person (cashier/lift3d.py).
        optical=True: virtual camera frame looking at them (x right, y down, z toward them) - what
        cashier/arm_copy.py's arm_dirs expects; False: robot frame, z = height relative to the camera."""
        W, H = person.get("size", (2880, 1440))
        rays, R = eq_rays(person["kp"], self.mount, W, H)
        D = float(np.hypot(*person["xy"])) if person.get("xy") is not None else None
        P = lift(rays, person["kc"], D, lengths=self.lengths)
        if optical:
            return P
        c = np.array([self.mount["x"], self.mount["y"], 0.0])
        return {i: R @ p + c for i, p in P.items()}

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
