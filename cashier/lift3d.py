"""3-D body points from 2-D pose keypoints without a depth camera (the Insta360, 2026-12-09).

Input: each keypoint's viewing RAY (unit vector, camera optical frame: x right, y down, z forward - exact for the 360
picture, cashier/insta_geom.py, or a pinhole view) and the torso's distance D (lidar, or None).
  * torso (shoulders, hips): on a plane facing the camera at distance D;
  * each limb point: on its ray, one bone length from the point before it (shoulder -> elbow -> wrist,
    hip -> knee -> ankle). Two places on a ray fit; the one NEARER the camera is taken (arms and knees are mostly
    in front of the body when someone faces the robot to be copied). If the ray passes further than a bone length
    from the parent (bone length underestimated) the nearest point on the ray is used.
Bone lengths: the larger of (a) a fixed fraction of the torso length (shoulder mid -> hip mid, ~0.5 m adult) and
(b) the longest it has been seen in the last frames (a limb seen side-on shows its true length) - Lengths().
Without D the torso is put where a 0.5 m torso would be: the joint ANGLES (all arm copying needs) do not depend on it.
Pure numpy, Python 3.8.
"""
import math
import time

import numpy as np

TORSO_M = 0.50
FRAC = {"upper_arm": 0.62, "forearm": 0.56, "thigh": 0.88, "shin": 0.86}
CHAINS = [((5, 7), "upper_arm"), ((7, 9), "forearm"), ((6, 8), "upper_arm"), ((8, 10), "forearm"),
          ((11, 13), "thigh"), ((13, 15), "shin"), ((12, 14), "thigh"), ((14, 16), "shin")]


class Lengths:
    """bone lengths per tracked person, as a fraction of the torso: max seen in the last `keep` seconds"""

    def __init__(self, keep=8.0):
        self.keep, self.seen = keep, {}

    def update(self, P, now=None):
        now = time.time() if now is None else now
        t = _torso_len(P)
        if t is None:
            return
        for (a, b), name in CHAINS:
            if a in P and b in P:
                self.seen.setdefault(name, []).append((now, float(np.linalg.norm(P[b] - P[a])) / t))
        for k in self.seen:
            self.seen[k] = [x for x in self.seen[k] if now - x[0] < self.keep][-200:]

    def frac(self, name):
        s = [f for _, f in self.seen.get(name, [])]
        base = FRAC[name]
        if len(s) < 10:
            return base
        return float(np.clip(np.percentile(s, 95), base, base * 1.3))     # never shorter than the fixed fraction


def _torso_len(P):
    if 5 in P and 6 in P and 11 in P and 12 in P:
        return float(np.linalg.norm((P[5] + P[6]) / 2 - (P[11] + P[12]) / 2))
    return None


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def lift(rays, kc, D=None, conf=0.4, lengths=None, torso_m=TORSO_M):
    """rays: 17 x 3 unit rays (optical frame), kc: 17 confidences -> {index: 3-D point (same frame, m)}.
    Needs both shoulders; hips optional (torso length then from the shoulder width)."""
    rays = np.asarray(rays, float); kc = np.asarray(kc, float)
    ok = lambda i: kc[i] >= conf                                               # noqa: E731
    if not (ok(5) and ok(6)):
        return {}
    sh = _unit(rays[5] + rays[6])
    hips = ok(11) and ok(12)
    hp = _unit(rays[11] + rays[12]) if hips else None
    if hips:
        ang = math.acos(np.clip(sh @ hp, -1, 1))                               # torso length seen as an angle
    else:
        ang = math.acos(np.clip(rays[5] @ rays[6], -1, 1)) / 0.72              # shoulder width ~0.72 torso
    if D is None:
        D = torso_m / max(2 * math.tan(ang / 2), 1e-3)
    n = _unit(sh if hp is None else sh + hp)                                   # torso plane faces the camera
    P = {}
    for i in (5, 6, 11, 12):
        if ok(i):
            P[i] = rays[i] * (D / max(rays[i] @ n, 0.2))
    T = _torso_len(P) or (np.linalg.norm(P[5] - P[6]) / 0.72)
    for (a, b), name in CHAINS:
        if a not in P or not ok(b):
            continue
        L = T * (lengths.frac(name) if lengths is not None else FRAC[name])
        d, p = rays[b], P[a]
        dp = float(d @ p)
        disc = dp * dp - float(p @ p) + L * L
        s = dp - math.sqrt(disc) if disc > 0 else dp                           # nearer of the two, else closest
        P[b] = d * max(s, 0.3)
    if lengths is not None:
        lengths.update(P)
    return P


def pinhole_rays(kp, meta):
    """17 x 2 pixels of a pinhole image (fx, fy, ppx, ppy) -> 17 x 3 unit rays, optical frame"""
    kp = np.asarray(kp, float)
    r = np.stack([(kp[:, 0] - meta["ppx"]) / meta["fx"], (kp[:, 1] - meta["ppy"]) / meta["fy"],
                  np.ones(len(kp))], 1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def eq_rays(kp, mount, w, h):
    """17 x 2 pixels of the 360 picture (w x h) -> (17 x 3 unit rays in a virtual optical frame looking at the
    person's torso, level: x right, y down, z toward them; R: optical -> robot frame rotation)"""
    from cashier.insta_geom import pix_to_ray
    kp = np.asarray(kp, float)
    d = pix_to_ray(kp[:, 0], kp[:, 1], mount, w, h)                           # robot frame (x fwd, y left, z up)
    c = _unit(d[5] + d[6])
    zf = _unit(np.array([c[0], c[1], 0.0]))                                    # level forward toward the person
    xr = np.array([zf[1], -zf[0], 0.0])                                        # right of that
    yd = np.array([0.0, 0.0, -1.0])
    R = np.stack([xr, yd, zf], 1)                                              # optical -> robot
    return d @ R, R
