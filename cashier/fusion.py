"""Two-camera people: head D435 (47 deg down, sees legs, 0.3-3 m) + top-of-head D435 (level, whole bodies, 1-5 m).

Both cameras' detections go to the robot frame (x fwd, y left, origin under the lidar, see cashier/person_cam.py),
are matched by floor position, and are tracked as ONE list of people. Identity (who is who) uses, per person:
  upper  = shirt / jacket colours from the top camera (the best cue: tools/eval_follow_reid.py)
  lower  = trousers + shoes from the top camera
  legs   = trousers + shoes from the head camera (the only cue when the person is too close for the top camera)
Position comes from the head camera when it has the person (better depth up close), else from the top camera.

The top camera's mount is temporary and was not measured: config/top_camera.json (tools/calib_topcam.py) holds its
yaw and position on the robot, fitted from people seen by both cameras at the same time.

    from cashier.fusion import FusedTracker, head_xy, top_xy
    trk = FusedTracker()
    people = trk.step(t, head_dets, top_dets, pose, lidar_pts)   # pose = odometry (x, y, yaw) or None; dets: dicts with "xy" and the feature histograms (see Det below)
"""
import json
import math
import os

import numpy as np

from cashier.appearance import hist_distance
from cashier.person_cam import optical_to_robot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP_FILE = os.path.join(ROOT, "config", "top_camera.json")
FUSION_FILE = os.path.join(ROOT, "config", "follow_fusion.json")


def _patch_depth(depth_mm, box, fx0, fx1, fy0, fy1, pct):
    x0, y0, x1, y1 = [float(v) for v in box]
    w, h = x1 - x0, y1 - y0
    u0, u1, v0, v1 = int(x0 + fx0 * w), int(x0 + fx1 * w), int(y0 + fy0 * h), int(y0 + fy1 * h)
    patch = depth_mm[max(v0, 0):max(v1, 1), max(u0, 0):max(u1, 1)].astype(np.float32) / 1000
    d = patch[(patch > 0.2) & (patch < 8.0)]
    if len(d) < 30:
        return None
    return float(np.percentile(d, pct)), (u0 + u1) / 2, (v0 + v1) / 2


def head_xy(depth_mm, box, cam):
    """Same as PersonCam._locate (robot code), from the recorded intrinsics + pitch (meta.json "camera")."""
    r = _patch_depth(depth_mm, box, 0.3, 0.7, 0.2, 0.85, 30)
    if r is None:
        return None
    z, u, v = r
    p = np.array([(u - cam["ppx"]) / cam["fx"] * z, (v - cam["ppy"]) / cam["fy"] * z, z])
    return optical_to_robot(p, cam["pitch_rad"])[0, :2]


def kpt_depth(depth_mm, kxy, kconf, min_conf=0.5, r=4):
    """Depth (m) and pixel of the torso from pose keypoints: points INSIDE the body (shoulder midpoint, hip midpoint,
    1/3 and 2/3 between them, torso centre), 9x9 window each (nearer 30 %), median over the points. Shoulders /
    hips themselves lie on the body outline and often catch the wall behind (1.5 <-> 2.8 m flips on 2026-11-25).
    Replay: depth jumps > 0.5 m between frames 2.6 % (box patch) -> 1.1 %."""
    h, w = depth_mm.shape[:2]
    ok = lambda i: kconf[i] >= min_conf                                # noqa: E731
    k = np.asarray(kxy, np.float32)
    pts = []
    sh = (k[5] + k[6]) / 2 if ok(5) and ok(6) else None
    hp = (k[11] + k[12]) / 2 if ok(11) and ok(12) else None
    if sh is not None:
        pts.append(sh)
    if hp is not None:
        pts.append(hp)
    if sh is not None and hp is not None:
        pts += [sh + f * (hp - sh) for f in (0.33, 0.5, 0.66)]
    zs, us, vs = [], [], []
    for u, v in pts:
        u, v = int(u), int(v)
        if not (r <= u < w - r and r <= v < h - r):
            continue
        win = depth_mm[v - r:v + r + 1, u - r:u + r + 1].astype(np.float32).ravel() / 1000
        win = win[(win > 0.2) & (win < 8.0)]
        if len(win) >= 10:
            zs.append(float(np.percentile(win, 30))); us.append(u); vs.append(v)
    if not zs:
        return None
    return float(np.median(zs)), float(np.mean(us)), float(np.mean(vs))


def top_point_level(depth_mm, box, cam, kxy=None, kconf=None):
    """Torso centre of a whole-body box in the top camera's LEVELLED frame (x fwd, y left, z up; pitch and roll
    from the camera IMU removed), before the mount yaw / position. With pose keypoints: depth inside the torso
    (kpt_depth; robust to people overlapping); else a torso patch of the box."""
    r = kpt_depth(depth_mm, kxy, kconf) if kxy is not None else None
    if r is None:
        r = _patch_depth(depth_mm, box, 0.3, 0.7, 0.2, 0.55, 40)        # torso: middle of the width, upper half
    if r is None:
        return None
    z, u, v = r
    p = np.array([(u - cam["ppx"]) / cam["fx"] * z, (v - cam["ppy"]) / cam["fy"] * z, z])
    link = np.array([p[2], -p[0], -p[1]])                             # x fwd, y left, z up
    pt, rl = cam.get("pitch_rad", 0.0), cam.get("roll_rad", 0.0)
    # undo roll (about x) then pitch (about y; positive = looking down, as for the head camera)
    cr, sr = math.cos(rl), math.sin(rl)
    link = np.array([link[0], cr * link[1] - sr * link[2], sr * link[1] + cr * link[2]])
    cp, sp = math.cos(pt), math.sin(pt)
    return np.array([cp * link[0] + sp * link[2], link[1], -sp * link[0] + cp * link[2]])


def load_top_mount(path=TOP_FILE):
    try:
        return json.load(open(path))
    except Exception:
        return None


def top_xy(depth_mm, box, cam, mount):
    """Robot-frame floor position of a top-camera person; mount = config/top_camera.json (yaw, x, y)."""
    p = top_point_level(depth_mm, box, cam)
    if p is None or mount is None:
        return None
    c, s = math.cos(mount["yaw"]), math.sin(mount["yaw"])
    return np.array([c * p[0] - s * p[1] + mount["x"], s * p[0] + c * p[1] + mount["y"]])


def lidar_support(pts, xy, half_w=0.3, z_lo=0.3, z_hi=1.8):
    """Lidar points (robot frame N x 3) along the line of sight to a person at xy (robot frame) AT the person's
    range (+-max(0.4 m, 12 %)), within +-half_w m sideways, 0.3-1.8 m high. A real person returns many (people
    both cameras see: >= 150 in 90 % of frames); a reflection in glass returns none, the lidar stops at the glass
    (2026-11-25 recordings: 75 % of known reflections, 0 % of head-confirmed people below 3 points)."""
    r = float(np.hypot(*xy))
    if pts is None or not len(pts) or r < 0.3:
        return None
    pts = np.asarray(pts, np.float32)
    pr = np.hypot(pts[:, 0], pts[:, 1])
    da = np.abs((np.arctan2(pts[:, 1], pts[:, 0]) - math.atan2(xy[1], xy[0]) + math.pi) % (2 * math.pi) - math.pi)
    m = (da < half_w / max(r, 0.5)) & (pts[:, 2] > z_lo) & (pts[:, 2] < z_hi) & (pr > 0.3)
    return int((np.abs(pr[m] - r) < max(0.4, 0.12 * r)).sum())



def lidar_blocked(pts, xy, half_w=0.3, z_lo=0.3, z_hi=1.8):
    """Lidar points (robot frame) along the line of sight to xy that are clearly NEARER than the person (glass, a
    wall, a mirror): a reflection sits behind such a surface. Beyond ~2 m the upside-down Mid-360 often has no
    returns at body height at all (2026-11-26: none on the line in 62 % of top-camera people at 2-3 m), so 'no points
    at the person' alone does not mean a reflection."""
    r = float(np.hypot(*xy))
    if pts is None or not len(pts) or r < 0.3:
        return 0
    pts = np.asarray(pts, np.float32)
    pr = np.hypot(pts[:, 0], pts[:, 1])
    da = np.abs((np.arctan2(pts[:, 1], pts[:, 0]) - math.atan2(xy[1], xy[0]) + math.pi) % (2 * math.pi) - math.pi)
    m = (da < half_w / max(r, 0.5)) & (pts[:, 2] > z_lo) & (pts[:, 2] < z_hi) & (pr > 0.3)
    return int((pr[m] < r - max(0.4, 0.12 * r)).sum())


def lidar_ok(pts, xy, min_pts=3, far=1.8):
    """Top-camera-only person passes the reflection check: lidar points at their range, or (beyond far m, where the
    lidar is sparse at body height) nothing solid in front of them."""
    if (lidar_support(pts, xy) or 0) >= min_pts:
        return True
    return float(np.hypot(*xy)) >= far and lidar_blocked(pts, xy) < min_pts


DEFAULTS = dict(
    lidar_min=3,              # top-camera-only person needs this many lidar points at its range (0 = no check)
    match_head_top=0.6,       # m: a head and a top detection closer than this are the same person
    gate=0.8,                 # m: how far a person may move between frames (at 10 Hz incl. turning robot)
    keep=2.0,                 # s: a lost person keeps its id this long
    w_upper=0.5, w_lower=0.2, w_legs=0.3,     # weights of the appearance cues (renormalised over the ones present)
    reid_thr=0.5,             # combined appearance distance above which it is NOT the same person
    pos_weight=0.3,           # cost = appearance + pos_weight * distance (m)
    ema=0.15,                 # appearance model update rate
)


def load_params(path=FUSION_FILE):
    p = dict(DEFAULTS)
    try:
        p.update(json.load(open(path)).get("params", {}))
    except Exception:
        pass
    return p


def app_distance(a, b, P):
    """Weighted Bhattacharyya distance over the cues both sides have; None if they share no cue."""
    num = den = 0.0
    for k, w in (("upper", P["w_upper"]), ("lower", P["w_lower"]), ("legs", P["w_legs"])):
        if a.get(k) is not None and b.get(k) is not None:
            num += w * hist_distance(a[k], b[k]); den += w
    return num / den if den else None


class FusedTracker:
    """One track list fed by both cameras. step() returns [(id, xy, person dict)]."""

    def __init__(self, params=None, use_top=True, use_head=True):
        self.P = params or load_params()
        self.use_top, self.use_head = use_top, use_head
        self.tracks = {}            # id -> dict(xy, t, upper, lower, legs)
        self.next_id = 1

    def fuse(self, head, top, lidar=None):
        """Merge one frame's detections into people: head dets {xy, legs}, top dets {xy, upper, lower}.
        lidar: this cycle's lidar points (robot frame); top-camera-only people without lidar support at their
        range are dropped as reflections (see lidar_support)."""
        head = head if self.use_head else []
        top = top if self.use_top else []
        people = [dict(xy=np.asarray(h["xy"]), legs=h.get("legs"), upper=None, lower=None, src="head", h=h)
                  for h in head]
        pairs = sorted((float(np.hypot(*(np.asarray(p["xy"]) - t["xy"]))), i, j)
                       for i, p in enumerate(people) for j, t in enumerate(top))
        used_p, used_t = set(), set()
        for d, i, j in pairs:
            if d > self.P["match_head_top"] or i in used_p or j in used_t:
                continue
            used_p.add(i); used_t.add(j)
            people[i].update(upper=top[j].get("upper"), lower=top[j].get("lower"), src="both", t=top[j])
        self.ghosts = 0
        for j, t in enumerate(top):
            if j not in used_t:
                if lidar is not None and self.P.get("lidar_min", 0) > 0:
                    n = lidar_support(lidar, t["xy"])
                    if n is not None and n < self.P["lidar_min"]:
                        self.ghosts += 1
                        continue
                people.append(dict(xy=np.asarray(t["xy"]), legs=None, upper=t.get("upper"), lower=t.get("lower"),
                                   src="top", t=t))
        return people

    def step(self, now, head, top, pose=None, lidar=None):
        """pose: odometry (x, y, yaw) at this frame. With it, people are tracked in world coordinates, so the
        robot turning does not move them (at 4 m one 10 Hz frame of 0.7 rad/s turning is ~0.3 m).
        lidar: lidar points of this cycle (robot frame) for the reflection check."""
        P = self.P
        people = self.fuse(head, top, lidar)
        if pose is not None:
            c, s_ = math.cos(pose[2]), math.sin(pose[2])
            for p in people:
                p["xy_robot"] = p["xy"]
                p["xy"] = np.array([c * p["xy"][0] - s_ * p["xy"][1] + pose[0], s_ * p["xy"][0] + c * p["xy"][1] + pose[1]])
        self.tracks = {i: v for i, v in self.tracks.items() if now - v["t"] < P["keep"]}
        cand = []
        for di, p in enumerate(people):
            for ti, tr in self.tracks.items():
                d = float(np.hypot(*(p["xy"] - tr["xy"])))
                if d > P["gate"] * (1 + (now - tr["t"])):           # lost longer -> may have moved further
                    continue
                a = app_distance(p, tr, P)
                if a is not None and a > P["reid_thr"]:
                    continue
                cand.append(((a if a is not None else P["reid_thr"]) + P["pos_weight"] * d, di, ti))
        cand.sort()
        ids, used_t = {}, set()
        for c, di, ti in cand:
            if di not in ids and ti not in used_t:
                ids[di] = ti; used_t.add(ti)
        out = []
        for di, p in enumerate(people):
            if di not in ids:
                ids[di], self.next_id = self.next_id, self.next_id + 1
            tr = self.tracks.get(ids[di]) or dict(upper=None, lower=None, legs=None)
            new = dict(xy=p["xy"], t=now)
            for k in ("upper", "lower", "legs"):
                if p.get(k) is None:
                    new[k] = tr.get(k)
                elif tr.get(k) is None:
                    new[k] = p[k]
                else:
                    new[k] = (1 - P["ema"]) * tr[k] + P["ema"] * p[k]
            self.tracks[ids[di]] = new
            out.append((ids[di], p.get("xy_robot", p["xy"]), p))
        return out
