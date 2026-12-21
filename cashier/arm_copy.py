"""Arms-only copying: the G1's arms mirror the arms of the person in front (top-of-head camera), legs untouched.

Like cashier/gestures.py this uses rt/arm_sdk on top of Unitree's walking controller - no developer mode: Unitree keeps
the legs and the balance, only the arm joints (and the waist, held still) are overridden with a blend weight.
Pose: the top camera's YOLO pose (cashier/top_people.py, 17 COCO points) + its depth -> shoulders, elbows, wrists in
3-D (camera frame) -> per arm the directions of the upper arm and the forearm -> the G1's own arm kinematics
(cashier/arms.py, URDF) solved for shoulder pitch / roll / yaw (upper-arm rotation) + elbow so the robot's arm points
the same way (solve_arm). Mirror mode (face to face): the person's RIGHT arm drives the robot's LEFT arm.
Wrists: MediaPipe hand landmarks (tools/hand_server.py in ~/hands_venv, cashier/hands.py) -> finger direction + palm
normal -> wrist roll / pitch / yaw on the same kinematics (solve_wrist); without a hand seen the wrist holds still.
Safety:
  * only while the robot stands still (not walking / turning, no stick input) - same rule as the talking hands;
  * joint targets clamped well inside the G1 limits; arms kept a little out from the body when they hang down
    (no hand into the torso); 2.0 rad/s rate limit and smoothing (camera noise / missed points);
  * person lost or a point uncertain -> that arm eases back to its start pose; mode off -> both arms ease back and
    the blend weight goes to 0 (arms back to Unitree's controller).
    ac = ArmCopy(lowstate.joints)          # publisher on rt/arm_sdk
    ac.start(); ac.update(person_dict, depth_mm, cam_meta) at the camera rate; ac.stop()
"""
import math
import threading
import time

import numpy as np

WEIGHT_SLOT = 29
WAIST = [12, 13, 14]
LEFT = list(range(15, 22))
RIGHT = list(range(22, 29))
JOINTS = WAIST + LEFT + RIGHT
KP = {"arm": 50.0, "wrist": 25.0, "waist": 200.0}
KD = {"arm": 1.2, "wrist": 0.8, "waist": 5.0}
# COCO: 5 L shoulder, 6 R shoulder, 7 L elbow, 8 R elbow, 9 L wrist, 10 R wrist, 11 L hip, 12 R hip (person's sides)
LIM = {"pitch": (-2.3, 0.6), "roll_out": (0.08, 1.45), "elbow": (0.05, 1.9)}
START_RATE, START_SECS = 0.5, 2.5   # gentle start: rad/s at switch-on, seconds to full speed
RATE = 2.2          # rad/s per joint (2026-12-01: 1.5 left the arm 0.25 s behind its target; the balance twisting at 2.0 is ignored now)
SMOOTH = 0.35       # (old fixed smoothing, replaced by the One-Euro filter below)
# 2026-12-01 replay (tools/eval_arm_copy.py --tune, 6 sessions): beta 2.3 -> 1.0 with the jump gate below = total delay
# 0.52 -> 0.41 s, wobble 0.74 -> 0.73 deg, single wrong readings followed 5.7 -> 4.9 deg; less delay in every session
EURO_MINCUT, EURO_BETA, EURO_DCUT = 0.3, 1.0, 1.0   # Hz; per rad/s; Hz
JUMP = 0.4          # rad: a solve this far from the filtered goal passes only when the next solve confirms it


def _alpha(cut, dt):
    r = 2 * math.pi * cut * dt
    return r / (r + 1)


def _deproject(kp, depth, meta, r=4):
    """3-D point (camera frame, m) of pixel kp from the median depth around it, or None."""
    u, v = int(round(kp[0])), int(round(kp[1]))
    h, w = depth.shape
    if not (r <= u < w - r and r <= v < h - r):
        return None
    d = depth[v - r:v + r + 1, u - r:u + r + 1].astype(np.float32).ravel()
    d = d[(d > 300) & (d < 4500)]
    if len(d) < 5:
        return None
    z = float(np.median(d)) / 1000.0
    return np.array([(kp[0] - meta["ppx"]) / meta["fx"] * z, (kp[1] - meta["ppy"]) / meta["fy"] * z, z])


def _redepth(kp, z, meta):
    return np.array([(kp[0] - meta["ppx"]) / meta["fx"] * z, (kp[1] - meta["ppy"]) / meta["fy"] * z, z])


def body_points(kp, kc, depth, meta, conf=0.5, max_dz=0.3):
    """3-D shoulder / elbow / wrist / hip points. A thin forearm's depth often comes from the background behind it
    (recordings: elbow 'folded' 160-180 deg): an elbow / wrist more than max_dz deeper or closer than the joint
    before it takes that joint's depth instead."""
    P = {i: (_deproject(kp[i], depth, meta) if kc[i] > conf else None) for i in (5, 6, 7, 8, 9, 10, 11, 12)}
    for s, e, w in ((5, 7, 9), (6, 8, 10)):
        for parent, child in ((s, e), (e, w)):
            if P.get(parent) is not None and kc[child] > conf:
                if P.get(child) is None or abs(P[child][2] - P[parent][2]) > max_dz:
                    P[child] = _redepth(kp[child], P[parent][2], meta)
    return P


def arm_angles(P, side):
    """(pitch, roll_out, elbow) for the person's `side` arm ("L"/"R") from 3-D points P[i], or None."""
    s, e, w = (5, 7, 9) if side == "L" else (6, 8, 10)
    if P.get(5) is None or P.get(6) is None or P.get(s) is None or P.get(e) is None:
        return None
    across = P[5] - P[6]                         # person's right -> left shoulder
    across /= max(np.linalg.norm(across), 1e-6)
    hips = [P[i] for i in (11, 12) if P.get(i) is not None]
    if hips:
        up = 0.5 * (P[5] + P[6]) - np.mean(hips, axis=0)
    else:
        up = np.array([0.0, -1.0, 0.0])          # camera y points down; the top camera looks level
    up -= across * (up @ across)
    up /= max(np.linalg.norm(up), 1e-6)
    fwd = np.cross(up, across)                   # person's forward (toward the camera when facing it)
    if fwd[2] > 0:
        fwd = -fwd
    out = across if side == "L" else -across
    u = P[e] - P[s]
    if np.linalg.norm(u) < 0.12:
        return None
    u /= np.linalg.norm(u)
    down, f, o = -(u @ up), u @ fwd, u @ out
    pitch = -math.atan2(f, down)                 # forward raise -> negative (G1 convention)
    roll = math.atan2(max(o, 0.0), math.hypot(down, f))
    elbow = 0.0
    if P.get(w) is not None:
        v = P[w] - P[e]
        if np.linalg.norm(v) > 0.1:
            v /= np.linalg.norm(v)
            elbow = math.acos(float(np.clip(u @ v, -1.0, 1.0)))
    return pitch, roll, elbow


# --- joint solve on the G1's own arm kinematics (cashier/arms.py, URDF): 4 joints incl. the upper-arm rotation ---------
# G1 limits (URDF): pitch -3.09..2.67, roll left -1.59..2.25 (right mirrored), yaw -2.62..2.62, elbow -1.05..2.09.
# NOTE the G1 elbow at 0 is bent 90 deg (forearm forward with the arm hanging); a straight arm is about +1.4..1.6.
BOUNDS = {"left": [(-2.7, 0.6), (0.08, 1.55), (-1.6, 1.6), (-0.6, 1.9)],
          "right": [(-2.7, 0.6), (-1.55, -0.08), (-1.6, 1.6), (-0.6, 1.9)]}
STARTS = [(-1.5, 0.2, 0.0, 1.2), (0.0, 1.4, 0.0, 1.2), (-2.4, 0.3, 0.0, 1.2), (0.2, 0.25, 0.0, 0.0)]


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _dirs(side, q4):
    from cashier.arms import arm_points
    k = arm_points(side, list(q4) + [0.0, 0.0, 0.0])
    return _unit(k[1] - k[0]), _unit(k[2] - k[1])


def solve_arm(side, u_t, v_t, q0, iters=10, reg=0.05):
    """Joint angles (shoulder pitch, roll, yaw, elbow) that point the robot's upper arm along u_t and its forearm along
    v_t (unit vectors, robot frame). Damped least squares with a numeric Jacobian; reg pulls toward q0 (the previous
    solution), which keeps the upper-arm rotation steady when the elbow is nearly straight (then it is not defined)."""
    q = np.array(q0, float)
    lo = np.array([b[0] for b in BOUNDS[side]]); hi = np.array([b[1] for b in BOUNDS[side]])
    q = np.clip(q, lo, hi)

    def res(qq):
        u, v = _dirs(side, qq)
        r = [u - u_t]
        if v_t is not None:
            r.append(v - v_t)
        r.append(reg * (qq - q0))
        return np.concatenate(r)
    for _ in range(iters):
        r = res(q)
        J = np.empty((len(r), 4))
        for i in range(4):
            dq = np.zeros(4); dq[i] = 1e-4
            J[:, i] = (res(q + dq) - r) / 1e-4
        step = np.linalg.solve(J.T @ J + 1e-3 * np.eye(4), -J.T @ r)
        q = np.clip(q + step, lo, hi)
        if np.abs(step).max() < 1e-4:
            break
    return q


def hits_body(side, q4):
    """True if the hand of this arm pose would be inside the robot's torso / head (robot frame: x fwd, y left, z up
    from the floor; torso about +-0.11 m wide, +-0.10 m deep, from the hips at 0.75 m up through the head)."""
    from cashier.arms import arm_points
    k = arm_points(side, list(q4) + [0.0, 0.0, 0.0])
    for p in (k[2], k[3]):                         # wrist and hand tip (the elbow sits next to the torso when hanging)
        if abs(p[1]) < 0.11 and -0.10 < p[0] < 0.10 and p[2] > 0.75:
            return True
    return False


def solve_arm_robust(side, u_t, v_t, q_prev):
    """solve_arm from the previous solution; if the arm does not point the right way (> ~17 deg off), also from a few
    typical poses (arm forward / out / up / down) and keep the best - a big new pose is not reachable step by step."""
    def err(q):
        u, v = _dirs(side, q)
        e = np.linalg.norm(u - u_t)
        return e + (np.linalg.norm(v - v_t) if v_t is not None else 0.0)
    q = solve_arm(side, u_t, v_t, q_prev, iters=6)
    best, be = q, err(q)
    if be > 0.3:
        sg = 1.0 if side == "left" else -1.0
        for st in STARTS:
            q0 = np.array(st) * np.array([1.0, sg, 1.0, 1.0])
            q = solve_arm(side, u_t, v_t, q0, iters=10, reg=0.0)
            e = err(q)
            if e < be:
                best, be = q, e
    return best


# --- wrist (roll, pitch, yaw) from MediaPipe hand landmarks (tools/hand_server.py, cashier/hands.py) ----------------
WRIST_BOUNDS = [(-1.6, 1.6), (-1.4, 1.4), (-1.4, 1.4)]       # G1: roll +-1.97, pitch / yaw +-1.61
PALM_AXIS = {"left": -1.0, "right": 1.0}     # palm normal = this sign x hand y axis (Dex3 palms face the thighs)


def hand_dirs(world, person_side):
    """(finger direction, palm normal) of a hand in camera axes from 21 MediaPipe world points, or None.
    Palm normal out of the palm: cross(index base - wrist, little-finger base - wrist) for a RIGHT hand (camera x
    right, y down, z away), negated for a left hand."""
    if world is None or len(world) < 21:
        return None
    w = np.asarray(world, float)
    f = _unit(w[9] - w[0])
    n = np.cross(w[5] - w[0], w[17] - w[0])
    if np.linalg.norm(n) < 1e-6:
        return None
    n = _unit(n) * (1.0 if person_side == "R" else -1.0)
    return f, n


def solve_wrist(side, q4, f_t, n_t, q0, iters=8, reg=0.05):
    """Wrist roll / pitch / yaw so the robot hand's finger axis points along f_t and its palm normal along n_t
    (robot frame), the arm joints fixed at q4."""
    from cashier.arms import hand_frame
    lo = np.array([b[0] for b in WRIST_BOUNDS]); hi = np.array([b[1] for b in WRIST_BOUNDS])
    q = np.clip(np.array(q0, float), lo, hi)
    def res(qq):
        R = hand_frame(side, list(q4) + list(qq))
        return np.concatenate([R[:, 0] - f_t, PALM_AXIS[side] * R[:, 1] - n_t, reg * (qq - q0)])
    for _ in range(iters):
        r = res(q)
        J = np.empty((len(r), 3))
        for i in range(3):
            dq = np.zeros(3); dq[i] = 1e-4
            J[:, i] = (res(q + dq) - r) / 1e-4
        step = np.linalg.solve(J.T @ J + 1e-3 * np.eye(3), -J.T @ r)
        q = np.clip(q + step, lo, hi)
        if np.abs(step).max() < 1e-4:
            break
    return q


def person_frame(P):
    """(fwd, out_left, up) unit vectors of the person in camera axes, or None (shoulders not seen)."""
    if P.get(5) is None or P.get(6) is None:
        return None
    across = _unit(P[5] - P[6])
    hips = [P[i] for i in (11, 12) if P.get(i) is not None]
    up = 0.5 * (P[5] + P[6]) - np.mean(hips, axis=0) if hips else np.array([0.0, -1.0, 0.0])
    up = _unit(up - across * (up @ across))
    fwd = np.cross(up, across)
    if fwd[2] > 0:
        fwd = -fwd
    return fwd, across, up


def arm_dirs(P, side):
    """Person's upper-arm and forearm directions (unit) in the person's frame mapped to the ROBOT frame for a mirror:
    toward the person = robot forward (+x), the arm's outward side = robot outward, up = up. None if not seen."""
    s, e, w = (5, 7, 9) if side == "L" else (6, 8, 10)
    if P.get(5) is None or P.get(6) is None or P.get(s) is None or P.get(e) is None:
        return None
    across = _unit(P[5] - P[6])
    hips = [P[i] for i in (11, 12) if P.get(i) is not None]
    up = 0.5 * (P[5] + P[6]) - np.mean(hips, axis=0) if hips else np.array([0.0, -1.0, 0.0])
    up = _unit(up - across * (up @ across))
    fwd = np.cross(up, across)
    if fwd[2] > 0:
        fwd = -fwd
    out = across if side == "L" else -across
    def to_robot(d):
        return np.array([d @ fwd, d @ out, d @ up])     # y = outward; the caller sets the robot side's sign
    u = P[e] - P[s]
    if np.linalg.norm(u) < 0.12:
        return None
    u = to_robot(_unit(u))
    v = None
    if P.get(w) is not None and np.linalg.norm(P[w] - P[e]) > 0.1:
        v = to_robot(_unit(P[w] - P[e]))
    return u, v


class ArmCopy:
    def __init__(self, joints_fn, hz=50.0, mirror=True):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        self.joints, self.dt, self.mirror = joints_fn, 1.0 / hz, mirror
        self.pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.pub.Init()
        self.cmd, self.crc = unitree_hg_msg_dds__LowCmd_(), CRC()
        self.lock = threading.Lock()
        self.active, self.moving = False, False
        self.goal = {}                    # motor index -> target angle (filtered)
        self.raw = {}                     # motor index -> last measured angle (jump gate)
        self.q_prev = {}                  # robot side -> last joint solution (start of the next solve)
        self.qw_prev, self.wrist_seen = {}, {}   # wrist (roll, pitch, yaw) solutions; hand seen this update
        self.euro = {}                    # motor index -> [filtered, derivative, time] (One-Euro filter)
        self.seen_t = 0.0
        self.thread = None
        self.last_angles = {}             # for the live view: robot side -> (pitch, roll, elbow)
        self.rec = None                   # list of 14 joint goals (15..28) per 50 Hz tick while recording a gesture
        self.play_q, self.play_t0 = None, 0.0   # gesture being replayed (cashier/arm_gestures.py) and its start time

    # ---------------------------------------------------------------------------------------------------------
    def start(self):
        q = self.joints()
        if q is None or self.active:
            return False
        self.q0 = np.array(q[:29], float)
        self.q = self.q0.copy()
        self.goal, self.raw, self.q_prev, self.qw_prev, self.euro = {}, {}, {}, {}, {}
        self.active, self.stopping = True, False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.stopping = True

    # recorded gestures (cashier/arm_gestures.py) --------------------------------------------------------------
    def record_start(self):
        """While copying: keep the arm goals the robot follows (after all filters), 50 Hz."""
        if self.active and self.play_q is None:
            self.rec = []
            return True
        return False

    def record_stop(self):
        """-> the recorded goals (N x 14, joints 15..28) with the still start / end trimmed, or None."""
        from cashier.arm_gestures import trim
        r, self.rec = self.rec, None
        return trim(np.array(r)) if r and len(r) > 10 else None

    def play(self, q):
        """Replay a checked gesture through the same arm control as copying (gentle start, rate limit, blend,
        standing only). The arms first move slowly to its first pose (START_SECS), then it plays at recorded speed."""
        if self.active or q is None or len(q) < 2:
            return False
        self.play_q, self.play_t0 = np.asarray(q, float), time.time() + START_SECS + 0.5
        if not self.start():
            self.play_q = None
            return False
        return True

    def update(self, person, depth, meta, hands=None):
        """Feed one top-camera detection (dict with kp, kc), its depth frame and (optional) MediaPipe hands."""
        if not self.active or person is None or person.get("kp") is None:
            return
        if meta.get("insta"):                    # Insta360: no depth, 3-D from rays (cashier/lift3d.py)
            P = meta["lift"](person)
        elif depth is None:
            return
        else:
            P = body_points(person["kp"], person["kc"], depth, meta)
        goal = {}
        for pside in ("L", "R"):
            d = arm_dirs(P, pside)
            if d is None:
                continue
            rside = ("right" if pside == "L" else "left") if self.mirror else ("left" if pside == "L" else "right")
            sign = 1.0 if rside == "left" else -1.0          # robot outward: left +y, right -y
            u, v = d
            u = u * np.array([1.0, sign, 1.0])
            v = None if v is None else v * np.array([1.0, sign, 1.0])
            base = 15 if rside == "left" else 22
            q0 = self.q_prev.get(rside)
            if q0 is None:
                q0 = np.array([0.2, 0.25 * sign, 0.0, 0.9])   # near the G1's relaxed arm
            q = solve_arm_robust(rside, u, v, q0)
            if hits_body(rside, q):              # never drive the hand into the torso / head: keep the last pose
                q = q0
            # arm almost straight (G1 elbow > ~1.2 rad = bent < ~20 deg): the upper-arm turn cannot be seen from
            # outside and the solve swung it -90..+90 deg (2026-12-01, 4.5-4.8 deg per cycle): keep it until the
            # elbow bends again; otherwise at most 0.25 rad per update
            if q[3] > 1.2:
                q[2] = q0[2]
            else:
                q[2] = q0[2] + float(np.clip(q[2] - q0[2], -0.25, 0.25))
            if q[0] > -0.4 and abs(q[1]) < 0.18:            # arm hanging: keep the hand off the hip / torso
                q[1] = 0.18 * sign
            self.q_prev[rside] = q
            for i in range(4):
                goal[base + i] = float(q[i])
            # wrist: the MediaPipe hand whose wrist is within 70 px of this arm's wrist point
            kwi = 9 if pside == "L" else 10
            hd = None
            if hands and person["kc"][kwi] > 0.4:
                near = [h for h in hands if h.get("tag") == pside and np.hypot(*(h["img"][0] - person["kp"][kwi])) < 90]
                if near:
                    hd = hand_dirs(near[0]["world"], pside)
            pf = person_frame(P) if hd is not None else None
            if hd is not None and pf is not None:
                fwd, across, up = pf
                out = across if pside == "L" else -across
                def to_r(d):
                    return np.array([d @ fwd, sign * (d @ out), d @ up])
                f_t, n_t = _unit(to_r(hd[0])), _unit(to_r(hd[1]))
                qw0 = self.qw_prev.get(rside, np.zeros(3))
                qw = solve_wrist(rside, q, f_t, n_t, qw0)
                qw = qw0 + np.clip(qw - qw0, -0.3, 0.3)            # at most ~17 deg per update
                self.qw_prev[rside] = qw
                for i in range(3):
                    goal[base + 4 + i] = float(qw[i])
            self.wrist_seen[rside] = hd is not None
            self.last_angles[rside] = (float(q[0]), float(abs(q[1])), float(q[3]), float(q[2]))
        # jump gate (replaces the median of the last 3, which delayed every move by one measurement): a measurement
        # passes at once unless it is > JUMP from the filtered goal; such a jump passes only when the next measurement
        # is within JUMP of it. One wrong reading (2026-12-01: the wanted elbow jumped 3 -> 109 -> 3 deg in 10 % of the
        # moments, wrist depth misread) still never moves the arm; a real fast move comes through one measurement later
        for j in list(goal):
            v, last = goal[j], self.raw.get(j)
            self.raw[j] = v
            y = self.goal.get(j)
            if y is not None and abs(v - y) > JUMP and (last is None or abs(v - last) >= JUMP):
                del goal[j]
        # adaptive (One-Euro) smoothing: strong while the arm is nearly still, light while it moves fast. Replay of the
        # 2026-12-01 21:52 run: fixed 0.35 = wobble 1.70 deg / delay 0.31 s on fast moves; One-Euro 0.3 Hz / 0.04 =
        # ~1.75 deg / ~0.14 s
        now_t = time.time()
        with self.lock:
            for j, v in goal.items():
                st = self.euro.get(j)
                if st is None or j not in self.goal:
                    self.euro[j] = [v, 0.0, now_t]
                    self.goal[j] = v
                    continue
                y, dx, tp = st
                dt = max(now_t - tp, 1e-3)
                dx += _alpha(EURO_DCUT, dt) * ((v - y) / dt - dx)
                y += _alpha(EURO_MINCUT + EURO_BETA * abs(dx), dt) * (v - y)
                self.euro[j] = [y, dx, now_t]
                self.goal[j] = y
            if goal:
                self.seen_t = now_t

    # ---------------------------------------------------------------------------------------------------------
    def _send(self, q, w):
        c = self.cmd
        for j in JOINTS:
            m = c.motor_cmd[j]
            kind = "waist" if j in WAIST else ("wrist" if (j - 15) % 7 >= 4 else "arm")
            m.q, m.dq, m.tau, m.kp, m.kd = float(q[j]), 0.0, 0.0, KP[kind], KD[kind]
        c.motor_cmd[WEIGHT_SLOT].q = float(min(max(w, 0.0), 1.0))
        c.crc = self.crc.Crc(c)
        self.pub.Write(c)

    def _run(self):
        w, t_end = 0.0, None
        nxt = t_start = time.time()
        try:
            while True:
                if self.moving and not self.stopping:
                    self.stopping = True             # robot started to walk / turn: arms back now
                    print("\n>>> ARM COPY paused: the robot is driven / walking (arms back to Unitree's controller; "
                          "resumes when it stands still)", flush=True)
                if self.play_q is not None:
                    from cashier.arm_gestures import sample
                    goal = sample(self.play_q, max(0.0, time.time() - self.play_t0))
                    if goal is None:                   # gesture done: arms back, release
                        goal, self.stopping = {}, True
                    fresh = True
                else:
                    with self.lock:
                        goal = dict(self.goal)
                        fresh = time.time() - self.seen_t < 1.0
                target = self.q0.copy()
                if fresh and not self.stopping:
                    for j, v in goal.items():
                        target[j] = v
                # gentle start (2026-12-01: the arms jumped to the person's pose at full speed and scared them):
                # 0.5 rad/s (~30 deg/s) at first, full speed after 2.5 s; the blend-in takes 1.5 s
                rate = START_RATE + (RATE - START_RATE) * min(1.0, (time.time() - t_start) / START_SECS)
                step = rate * self.dt
                self.q = self.q + np.clip(target - self.q, -step, step)
                if self.stopping:
                    if np.abs(self.q - self.q0).max() < 0.03:
                        t_end = t_end or time.time()
                        w = max(0.0, 1.0 - (time.time() - t_end) / 0.5)
                        if w <= 0.0:
                            break
                else:
                    w = min(1.0, w + self.dt / 1.5)
                self._send(self.q, w)
                if self.rec is not None and fresh and not self.stopping:
                    self.rec.append(target[15:29].copy())
                nxt += self.dt
                time.sleep(max(0.0, nxt - time.time()))
            self._send(self.q0, 0.0)
        except Exception as e:  # noqa: BLE001 - never leave the arms overridden
            print(f"\n[arm copy] {e}", flush=True)
            try:
                self._send(self.q0, 0.0)
            except Exception:  # noqa: BLE001
                pass
        finally:
            self.active = False
            self.play_q = None
