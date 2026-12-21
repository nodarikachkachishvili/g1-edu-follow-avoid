"""Where the G1's own arms are, from the joint angles, so their points can be removed from obstacle data.

Why: in running mode (FSM 802) the arms swing forward. The right Dex3 hand then sat at x 0.25-0.41 m, y -0.15..-0.20,
z 0.83-0.94 in the robot frame (2026-11-25 live run, seen in the head camera too): inside the hard front stop box
and "moving", so the robot kept stopping ("blocked") and yielding to its own hand. A bigger fixed self-box would
also hide real obstacles at hand height; this removes only points on the actual forearm + hand.

Frame: robot frame of cashier/mid360.py (x fwd, y left, z up from the floor, origin under the lidar). The lidar is
fixed on torso_link, so arm positions are taken in torso_link (waist and legs do not matter) and shifted by the
torso height. Kinematics: g1_29dof.urdf (unitree_rl_gym), arm joints = lowstate motors 15-21 (left), 22-28 (right).
"""
import numpy as np

TORSO_Z = 1.245 - 0.41618          # torso_link origin above the floor when standing (lidar height - lidar mount)
TORSO_X = -0.0002835               # torso_link origin relative to the point under the lidar

# (xyz, rpy, axis) per joint, torso_link -> wrist_yaw_link
_CHAIN = {
    "left": [((0.0039563, 0.10022, 0.23778), (0.27931, 5.4949e-05, -0.00019159), (0, 1, 0)),
             ((0, 0.038, -0.013831), (-0.27925, 0, 0), (1, 0, 0)),
             ((0, 0.00624, -0.1032), (0, 0, 0), (0, 0, 1)),
             ((0.015783, 0, -0.080518), (0, 0, 0), (0, 1, 0)),
             ((0.100, 0.00188791, -0.010), (0, 0, 0), (1, 0, 0)),
             ((0.038, 0, 0), (0, 0, 0), (0, 1, 0)),
             ((0.046, 0, 0), (0, 0, 0), (0, 0, 1))],
    "right": [((0.0039563, -0.10021, 0.23778), (-0.27931, 5.4949e-05, 0.00019159), (0, 1, 0)),
              ((0, -0.038, -0.013831), (0.27925, 0, 0), (1, 0, 0)),
              ((0, -0.00624, -0.1032), (0, 0, 0), (0, 0, 1)),
              ((0.015783, 0, -0.080518), (0, 0, 0), (0, 1, 0)),
              ((0.100, -0.00188791, -0.010), (0, 0, 0), (1, 0, 0)),
              ((0.038, 0, 0), (0, 0, 0), (0, 1, 0)),
              ((0.046, 0, 0), (0, 0, 0), (0, 0, 1))],
}
MOTORS = {"left": list(range(15, 22)), "right": list(range(22, 29))}
HAND_REACH = 0.17                  # palm + Dex3 fingers beyond the wrist_yaw origin, m (palm 0.0415 + fingers)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_rot(axis, q):
    a = np.asarray(axis, float)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def arm_points(side, q7):
    """Key points of one arm in the robot frame: shoulder, elbow, wrist, hand tip (4 x 3)."""
    R, p = np.eye(3), np.zeros(3)
    pts = []
    for i, ((xyz, rpy, axis), q) in enumerate(zip(_CHAIN[side], q7)):
        p = p + R @ np.asarray(xyz, float)
        R = R @ _rpy(*rpy) @ _axis_rot(axis, q)
        if i in (1, 3, 4):                 # shoulder (roll), elbow, wrist
            pts.append(p.copy())
    pts.append(p + R @ np.array([HAND_REACH, 0.0, 0.0]))    # hand tip along the wrist_yaw x axis
    out = np.array(pts)
    out[:, 0] += TORSO_X
    out[:, 2] += TORSO_Z
    return out


def hand_frame(side, q7):
    """Rotation of the hand (wrist_yaw link) in the robot frame: column 0 = along the fingers (as in arm_points)."""
    R = np.eye(3)
    for (xyz, rpy, axis), q in zip(_CHAIN[side], q7):
        R = R @ _rpy(*rpy) @ _axis_rot(axis, q)
    return R


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def arms_mask(pts, motor_q, radius=0.10, hand_radius=0.13):
    """True for points that are NOT on the robot's own forearms/hands. motor_q: 29+ motor angles (lowstate)."""
    if motor_q is None or len(pts) == 0:
        return np.ones(len(pts), bool)
    keep = np.ones(len(pts), bool)
    for side in ("left", "right"):
        k = arm_points(side, [motor_q[i] for i in MOTORS[side]])
        near = (_seg_dist(pts, k[1], k[2]) < radius) | (_seg_dist(pts, k[2], k[3]) < hand_radius)
        keep &= ~near
    return keep
