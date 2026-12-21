"""Insta360 X4 (top of the head, 2026-12-09) geometry: 360 picture pixel <-> direction in the robot frame, and where
a person stands (robot frame x fwd, y left, metres, origin under the lidar like cashier/mid360.py).

The camera sends a stitched equirectangular picture (2880x1440): column -> longitude (right = +), row -> latitude
(down = +). Its mount on the robot (config/insta_mount.json, fitted by tools/calib_insta.py from people the lidar
and the camera both see):
    yaw     robot-forward longitude offset (rad): lon of the robot's forward direction in the picture
    pitch   + = camera looks down (rad);  roll  + = camera's right side down (rad)
    h       camera height above the floor when standing (m);  x, y  camera position relative to the lidar (m)

The camera has no depth. A person's distance comes from:
    1. lidar points on the person's bearing at body height (Mid-360 is in the same head: no extra mount to fit),
    2. else the floor: the ray through their ankles hits the floor h below the camera (only when the ankles are
       seen and the ray goes clearly down).
Pure numpy, Python 3.8 (the robot).
"""
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOUNT_FILE = os.path.join(ROOT, "config", "insta_mount.json")
# before calibration: level, forward = middle of the picture, about 0.25 m above the lidar (1.245 m)
DEFAULT_MOUNT = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "h": 1.50, "x": 0.0, "y": 0.0, "fitted": False}
EQ_W, EQ_H = 2880, 1440


def load_mount(path=MOUNT_FILE):
    try:
        m = dict(DEFAULT_MOUNT)
        m.update(json.load(open(path)))
        return m
    except (OSError, ValueError):
        return dict(DEFAULT_MOUNT)


def rot(m):
    """camera frame (x fwd, y left, z up) -> robot frame"""
    cy, sy = math.cos(m["yaw"]), math.sin(m["yaw"])
    cp, sp = math.cos(m["pitch"]), math.sin(m["pitch"])
    cr, sr = math.cos(m["roll"]), math.sin(m["roll"])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])        # + pitch tips the forward axis down
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def pix_to_ray_cam(u, v, w=EQ_W, h=EQ_H):
    """equirect pixel(s) -> unit ray(s) in the camera frame (x fwd, y left, z up)"""
    u, v = np.asarray(u, float), np.asarray(v, float)
    lon = (u / w - 0.5) * 2 * math.pi              # + = right
    lat = (v / h - 0.5) * math.pi                  # + = down
    ce = np.cos(lat)
    return np.stack([ce * np.cos(lon), -ce * np.sin(lon), -np.sin(lat)], -1)


def ray_to_pix_cam(d, w=EQ_W, h=EQ_H):
    d = np.asarray(d, float)
    lon = np.arctan2(-d[..., 1], d[..., 0])
    lat = -np.arcsin(np.clip(d[..., 2] / np.linalg.norm(d, axis=-1), -1, 1))
    return (lon / (2 * math.pi) + 0.5) * w, (lat / math.pi + 0.5) * h


def pix_to_ray(u, v, m, w=EQ_W, h=EQ_H):
    """equirect pixel(s) -> unit ray(s) in the robot frame"""
    return pix_to_ray_cam(u, v, w, h) @ rot(m).T


def robot_to_pix(p, m, w=EQ_W, h=EQ_H):
    """robot-frame points (N x 3, z up from the floor) -> equirect pixels (u, v)"""
    p = np.atleast_2d(np.asarray(p, float))
    c = np.array([m["x"], m["y"], m["h"]])
    return ray_to_pix_cam((p - c) @ rot(m), w, h)


def lidar_range(pts, bearing, half_w=0.3, z_lo=0.3, z_hi=1.9, min_pts=4, max_r=8.0):
    """Distance (m, from the lidar origin) of the nearest solid group of lidar points along a bearing (rad, robot
    frame, + = left) at body height, None if there is none. Nearest group, not nearest point: a single stray
    return in front of the person does not count (min_pts within 0.4 m of range)."""
    if pts is None or not len(pts):
        return None
    pts = np.asarray(pts, np.float32)
    o = pts[(pts[:, 2] > z_lo) & (pts[:, 2] < z_hi)]
    if not len(o):
        return None
    r = np.hypot(o[:, 0], o[:, 1])
    da = np.abs((np.arctan2(o[:, 1], o[:, 0]) - bearing + math.pi) % (2 * math.pi) - math.pi)
    # nearer than 0.55 m: the robot's own arms / a frame around it. (2026-12-11: the bearing test had slipped into this
    # comment, so the nearest thing in ANY direction was taken)
    sel = (r > 0.55) & (r < max_r) & (da * np.maximum(r, 0.5) < half_w)
    r = np.sort(r[sel])
    for i in range(len(r) - min_pts + 1):
        if r[i + min_pts - 1] - r[i] < 0.4:
            g = r[i:][r[i:] < r[i] + 0.4]
            return float(np.median(g))
    return None


def floor_range(u, v, m, w=EQ_W, h=EQ_H, min_down=math.radians(8)):
    """(x, y) on the floor where the ray through pixel (u, v) (a person's ankles) hits it, None if the ray does not
    go clearly down (far people: tiny angle errors -> big range errors)."""
    d = pix_to_ray(u, v, m, w, h)
    if -d[2] < math.sin(min_down):
        return None
    s = m["h"] / -d[2]
    return np.array([m["x"] + s * d[0], m["y"] + s * d[1]])


def person_point(kp, kc, box, m, lidar_pts=None, w=EQ_W, h=EQ_H, conf=0.4):
    """Where a person stands, from their pose keypoints in the equirect picture (pixels at size w x h).
    Returns (xy robot frame, bearing rad, source "lidar"/"floor") or None."""
    kp, kc = np.asarray(kp, float), np.asarray(kc, float)
    tors = [i for i in (5, 6, 11, 12) if kc[i] >= conf]
    if tors:                                               # bearing from the torso, not the box (arms out)
        u = float(np.median(kp[tors, 0])); vv = float(np.median(kp[tors, 1]))
    else:
        u, vv = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    d = pix_to_ray(u, vv, m, w, h)
    bearing = math.atan2(d[1], d[0])
    r = lidar_range(lidar_pts, bearing) if lidar_pts is not None else None
    if r is not None:
        return np.array([r * math.cos(bearing), r * math.sin(bearing)]), bearing, "lidar"
    ank = [i for i in (15, 16) if kc[i] >= conf]
    if ank:
        fu = float(np.mean(kp[ank, 0])); fv = float(np.max(kp[ank, 1])) + 0.01 * h   # ankle -> sole, ~1.8 deg
        xy = floor_range(fu, fv, m, w, h)
        if xy is not None:
            return xy, bearing, "floor"
    return None
