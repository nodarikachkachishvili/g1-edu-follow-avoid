"""Point-to-go: a person points at a spot on the floor with a straight arm and holds it -> that spot (robot frame).

Top camera pose keypoints (COCO 17, pixels) + its depth -> 3-D shoulder / elbow / wrist / ankles in the robot frame
(levelled with the camera IMU's pitch / roll, then the config/top_camera.json mount; z = height relative to the top
camera, up). The ray shoulder -> wrist is extended to the floor CAM_H below the camera.

    P = lift(kp, kc, depth_mm, cam_meta, mount)       # {COCO index: np.array([x, y, z])}, robot frame
    hit, why = point_target(P, side)                  # floor point (x, y) or None, and the reason
    pg = PointGo(); goal = pg.update(now, [(key, P, person_xy), ...])   # (key, (x, y)) once held still 1.5 s

A pointing arm: elbow straight (> 150 deg), arm stretched (shoulder -> wrist > 0.35 m), aimed below the horizontal
(10-60 deg below the horizontal); exactly one arm pointing and the other not held out (arms spread); the floor point within
max_dist of the robot and at least min_from_person from the pointing person's feet; held still (every point of the
last hold seconds within `still` m of their median). Pure numpy, Python 3.8 (the robot).
"""
import math

import numpy as np

# top camera above the floor, m: mode of the levelled depth of the lower image half, 2026-12-01 recordings (mount of
# 12-01; 11-26's mount 1.16). People's ankles are NOT usable for this: the top camera cuts near people's feet off and
# the ankle depth comes from the background (camera height from ankles 0.7-0.9 m, p10-p90 spread 0.6 m)
CAM_H = 1.21
SIDES = {"left": (5, 7, 9), "right": (6, 8, 10)}


def _level(p, meta):
    """Camera optical frame (x right, y down, z forward) -> levelled frame (x fwd, y left, z up), as
    cashier/fusion.top_point_level."""
    link = np.array([p[2], -p[0], -p[1]])
    pt, rl = meta.get("pitch_rad", 0.0) or 0.0, meta.get("roll_rad", 0.0) or 0.0
    cr, sr = math.cos(rl), math.sin(rl)
    link = np.array([link[0], cr * link[1] - sr * link[2], sr * link[1] + cr * link[2]])
    cp, sp = math.cos(pt), math.sin(pt)
    return np.array([cp * link[0] + sp * link[2], link[1], -sp * link[0] + cp * link[2]])


def lift(kp, kc, depth, meta, mount, conf=0.5):
    """3-D keypoints (shoulders, elbows, wrists, hips, ankles) in the robot frame."""
    if meta.get("insta"):                       # Insta360 (cashier/insta_people.py): robot frame from rays
        P = meta["lift"](dict(kp=kp, kc=kc, xy=meta.get("xy"), size=meta.get("size", (2880, 1440))), optical=False)
        dz = meta["mount"]["h"] - CAM_H                                   # floor_z() expects the floor CAM_H below
        return {i: p + np.array([0.0, 0.0, dz]) for i, p in P.items()}
    from cashier.arm_copy import _deproject, body_points
    P = body_points(kp, kc, depth, meta, conf)
    for i in (15, 16):
        P[i] = _deproject(kp[i], depth, meta) if kc[i] > conf else None
    c, s = math.cos(mount["yaw"]), math.sin(mount["yaw"])
    out = {}
    for i, p in P.items():
        if p is None:
            continue
        q = _level(p, meta)
        out[i] = np.array([c * q[0] - s * q[1] + mount["x"], s * q[0] + c * q[1] + mount["y"], q[2]])
    return out


def spread(P, side):
    """The arm is held out from the body: straight (> 150 deg) and > 35 deg away from straight down."""
    s_i, e_i, w_i = SIDES[side]
    if not all(i in P for i in (s_i, e_i, w_i)):
        return False
    a, b = P[s_i] - P[e_i], P[w_i] - P[e_i]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 0.08 or nb < 0.08 or a @ b / (na * nb) > math.cos(math.radians(150)):
        return False
    d = P[w_i] - P[s_i]
    return math.degrees(math.acos(np.clip(-d[2] / max(np.linalg.norm(d), 1e-6), -1, 1))) > 35


def floor_z(P):
    return -CAM_H


def point_target(P, side, max_dist=5.0, min_from_person=0.7):
    s_i, e_i, w_i = SIDES[side]
    if not all(i in P for i in (s_i, e_i, w_i)):
        return None, "arm not seen"
    s, e, w = P[s_i], P[e_i], P[w_i]
    a, b = s - e, w - e
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 0.08 or nb < 0.08:
        return None, "arm too short"
    elbow = math.degrees(math.acos(np.clip(a @ b / (na * nb), -1, 1)))
    if elbow < 150:
        return None, "elbow bent"
    d = w - s
    L = np.linalg.norm(d)
    if L < 0.35:
        return None, "arm not stretched"
    d = d / L
    down = math.degrees(math.asin(np.clip(-d[2], -1, 1)))       # below the horizontal
    if down < 10:
        return None, "not aimed at the floor"
    if down > 60:                   # a floor point >= 0.8 m away is <= 58 deg down from a 1.4 m shoulder
        return None, "arm hanging"
    fz = floor_z(P)
    t = (fz - w[2]) / d[2]
    if t <= 0:
        return None, "wrist below the floor"
    hit = (w + t * d)[:2]
    if np.hypot(*hit) > max_dist:
        return None, "too far"
    feet = np.mean([P[i][:2] for i in (15, 16, 11, 12) if i in P], axis=0)
    if np.hypot(*(hit - feet)) < min_from_person:
        return None, "at their own feet"
    return hit, "ok"


class PointGo:
    """Hold detector: the same person (key), exactly one arm pointing, the floor point still for `hold` s."""

    def __init__(self, hold=1.5, still=0.35, gap=0.3, max_dist=5.0, min_from_person=0.7, max_person=4.0):
        self.hold, self.still, self.gap = hold, still, gap
        self.max_dist, self.min_from_person, self.max_person = max_dist, min_from_person, max_person
        self.hist = {}              # key -> [(t, hit)]
        self.last = {}

    def update(self, now, people):
        """people: [(key, P, person_xy)] (robot frame). Returns (key, goal xy) when someone held a point, else None."""
        out = None
        seen = set()
        for key, P, xy in people:
            if xy is not None and np.hypot(*xy) > self.max_person:
                continue
            hits = [(s, h) for s, h in ((s, point_target(P, s, self.max_dist, self.min_from_person)[0]) for s in SIDES)
                    if h is not None]
            if len(hits) != 1 or spread(P, "left" if hits[0][0] == "right" else "right"):
                continue
            hits = [hits[0][1]]
            seen.add(key)
            h = self.hist.get(key, [])
            if h and now - h[-1][0] > self.gap:
                h = []
            h.append((now, hits[0]))
            h = [x for x in h if now - x[0] <= self.hold + 0.5]
            self.hist[key] = h
            if now - h[0][0] >= self.hold:
                win = np.array([p for t, p in h if now - t <= self.hold])
                med = np.median(win, axis=0)
                if np.max(np.hypot(*(win - med).T)) < self.still and out is None:
                    out = (key, med)
        for k in list(self.hist):
            if k not in seen and self.hist[k] and now - self.hist[k][-1][0] > self.gap:
                del self.hist[k]
        if out is not None:
            self.hist.clear()           # one command per hold
        return out


def goal_blocked(pts, goal, person_xy=None, r=0.3):
    """Reason the floor point cannot be a goal by the lidar (robot frame N x 3), else None: something stands on it,
    or a wall / glass lies on the straight line to it (0.3-1.2 m high; the planner walks around low things)."""
    if pts is None or not len(pts):
        return None
    p = np.asarray(pts, float)
    p = p[(p[:, 2] > 0.12) & (p[:, 2] < 1.6)]
    if person_xy is not None and len(p):
        p = p[np.hypot(p[:, 0] - person_xy[0], p[:, 1] - person_xy[1]) > 0.6]
    if (np.hypot(p[:, 0] - goal[0], p[:, 1] - goal[1]) < r).sum() >= 5:
        return "something stands there"
    d = float(np.hypot(*goal))
    if d < 0.3:
        return None
    u = np.asarray(goal, float) / d
    along = p[:, 0] * u[0] + p[:, 1] * u[1]
    side = np.abs(-p[:, 0] * u[1] + p[:, 1] * u[0])
    wall = (along > 0.4) & (along < d - r) & (side < 0.15) & (p[:, 2] > 0.3) & (p[:, 2] < 1.2)
    if wall.sum() >= 10:
        return "behind an obstacle"
    return None
