"""Recorded arm gestures (wave, hello, ...) for the G1: record while arm copying, replay through ArmCopy.

File gestures/<name>.json: {"hz": 50, "joints": [15..28], "q": [[rad per joint] per sample], "checked": {...}}
    q = trim(samples)                     # drop the still start / end
    ok, why = check_body(q)               # every sample: the hands stay out of the torso / head (cashier.arm_copy.hits_body)
    ok, why = check_mujoco(q)             # every sample in the MuJoCo G1 (sim/third_party): no arm - body contact
    save(name, q) / load(name)
Replay (cashier/arm_copy.ArmCopy.play) uses ArmCopy's own safety: gentle start, rate limit, weight blend-in / out,
standing only (pauses and brings the arms back as soon as the robot moves). A file is refused unless both checks pass.
Pure numpy except check_mujoco; Python 3.8.
"""
import json
import math
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "gestures")
JOINTS = list(range(15, 29))          # left arm 15-21, right arm 22-28 (shoulder p/r/y, elbow, wrist r/p/y)
HZ = 50.0
G1_XML = os.path.join(ROOT, "sim", "third_party", "unitree_mujoco", "unitree_robots", "g1", "g1_29dof.xml")


def trim(q, still=0.05, hz=HZ):
    """Drop the samples at the start / end where no joint moves faster than `still` rad/s."""
    q = np.asarray(q, float)
    if len(q) < 3:
        return q
    v = np.abs(np.diff(q, axis=0)).max(1) * hz
    mov = np.where(v > still)[0]
    if not len(mov):
        return q[:1]
    return q[max(0, mov[0] - 5):min(len(q), mov[-1] + 6)]


def check_body(q):
    from cashier.arm_copy import hits_body
    for i, s in enumerate(np.asarray(q, float)):
        for side, base in (("left", 0), ("right", 7)):
            if hits_body(side, s[base:base + 4]):
                return False, f"sample {i}: {side} hand inside the torso / head"
    return True, "ok"


def check_mujoco(q, every=2):
    """Pose the MuJoCo G1 (standing, base fixed) at every `every`-th sample; any contact between an arm / hand body
    and another robot body = refused."""
    try:
        import mujoco
    except ImportError:
        return False, "mujoco not installed (check on the PC: ~/g1_sim_env)"
    if not os.path.exists(G1_XML):
        return False, f"no G1 model at {G1_XML}"
    m = mujoco.MjModel.from_xml_path(G1_XML)
    d = mujoco.MjData(m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m.njnt)]
    arm = [n for n in names if any(k in n for k in ("shoulder", "elbow", "wrist"))]
    order = [f"{s}_{k}_joint" for s in ("left", "right") for k in
             ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
    if not all(o in arm for o in order):
        return False, "arm joints not found in the model"
    adr = [m.jnt_qposadr[names.index(o)] for o in order]
    arm_bodies = {m.jnt_bodyid[names.index(o)] for o in order}
    # bodies below the arm joints (hands) count as arm too
    for b in range(m.nbody):
        p = b
        while p > 0:
            if p in arm_bodies:
                arm_bodies.add(b)
                break
            p = m.body_parentid[p]
    for i, s in enumerate(np.asarray(q, float)[::every]):
        d.qpos[:] = m.qpos0
        for a, v in zip(adr, s):
            d.qpos[a] = v
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in arm_bodies) != (b2 in arm_bodies) and c.dist < -0.005:
                n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1)
                n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)
                return False, f"sample {i * every}: {n1} touches {n2}"
    return True, "ok"


def save(name, q, checked=None):
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, f"{name}.json")
    json.dump({"hz": HZ, "joints": JOINTS, "q": np.round(np.asarray(q, float), 4).tolist(),
               "recorded": time.strftime("%F %T"), "checked": checked or {}}, open(path, "w"))
    return path


def load(name):
    z = json.load(open(os.path.join(DIR, f"{name}.json")))
    return np.asarray(z["q"], float), z.get("checked", {})


def sample(q, t, hz=HZ):
    """Joint goals {motor: rad} at time t (s) into the gesture, linear between samples; None after the end."""
    x = t * hz
    if x >= len(q) - 1:
        return None
    i = int(x); f = x - i
    v = q[i] * (1 - f) + q[i + 1] * f
    return {j: float(v[k]) for k, j in enumerate(JOINTS)}


def main():
    """python -m cashier.arm_gestures NAME [NAME ...]  (on the PC, ~/g1_sim_env: needs mujoco)
    Runs both checks on gestures/NAME.json and stores the result in the file; only then may the robot play it."""
    import sys
    for name in sys.argv[1:]:
        q, _ = load(name)
        ok_b, why_b = check_body(q)
        ok_m, why_m = check_mujoco(q)
        save(name, q, {"body": ok_b, "mujoco": ok_m, "why": f"body: {why_b}; mujoco: {why_m}",
                       "at": time.strftime("%F %T")})
        print(f"{name}: {len(q) / HZ:.1f} s  body {why_b}  MuJoCo {why_m}  -> {'MAY PLAY' if ok_b and ok_m else 'REFUSED'}")


if __name__ == "__main__":
    main()


# --- handshake (2026-12-03): Kala "ხელი ჩამომართვი" -> right hand out, a few gentle pumps, back -------------------
# Right arm (motors 22-25: shoulder pitch, roll, yaw, elbow) from solve_arm on the G1 URDF: upper arm 30 deg forward,
# forearm forward and a little down -> hand ~0.45 m in front, ~0.84 m above the floor, clear of the body (hits_body).
SHAKE_ARM = (-0.435, -0.13, 0.087, 0.559)


def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)        # minimum-jerk 0 -> 1


def handshake(q_now, reach=1.6, wait=1.0, pumps=3, pump_hz=1.6, pump=0.07, hold=1.2, back=1.6, hz=HZ):
    """Joint goals (N x 14, motors 15-28) for a handshake starting from the current pose q_now (29 motor angles): only
    the right arm moves - out (reach s), still (wait s: the person takes the hand), `pumps` gentle up-down shakes of
    the shoulder (+-pump rad), still (hold s), back to where it was (back s). Left arm and wrists stay as they are."""
    rest = np.asarray(q_now, float)[15:29].copy()
    out = rest.copy()
    out[7:11] = SHAKE_ARM
    T = reach + wait + pumps / pump_hz + hold + back
    q = []
    for i in range(int(T * hz) + 1):
        t = i / hz
        if t < reach:
            s = _ease(t / reach)
            v = rest + (out - rest) * s
        elif t < T - back:
            v = out.copy()
            tp = t - reach - wait
            if 0.0 <= tp < pumps / pump_hz:
                v[7] += pump * math.sin(2 * math.pi * pump_hz * tp)     # shoulder pitch: hand up / down
                v[10] -= 0.5 * pump * math.sin(2 * math.pi * pump_hz * tp)
        else:
            s = _ease((t - (T - back)) / back)
            v = out + (rest - out) * s
        q.append(v)
    return np.array(q)


# --- wave and high five (2026-12-03), right arm; poses from solve_arm on the G1 URDF, palm direction from
# cashier.arms.hand_frame (column 1 = palm normal of the right hand). Motors 22-28 = shoulder p/r/y, elbow, wrist r/p/y.
WAVE_C = (-0.57, -1.202, -1.041, -0.203, -0.35)      # upper arm out to the side, forearm up, palm forward; hand ~1.39 m
WAVE_OUT = (-0.588, -1.196, -1.174, 0.202, -0.35)     # forearm tilted ~35 deg outward
HI5 = (-2.172, -0.755, 0.111, 0.801, -1.0)            # hand up in front (~1.56 m, 0.21 m forward), palm forward


def _keyframes(q_now, keys, hz=HZ):
    """keys: [(seconds to get there, right-arm pose (4 or 5 values) or None = start pose)], minimum-jerk between."""
    rest = np.asarray(q_now, float)[15:29].copy()
    q, cur = [rest.copy()], rest.copy()
    for secs, pose in keys:
        nxt = rest.copy() if pose is None else cur.copy()
        if pose is not None:
            nxt[7:7 + len(pose)] = pose
        n = max(1, int(round(secs * hz)))
        for i in range(1, n + 1):
            q.append(cur + (nxt - cur) * _ease(i / n))
        cur = nxt
    return np.array(q)


def wave(q_now, waves=3):
    """Hand up beside the head, palm forward, `waves` side-to-side waves (~0.5 s each), back down."""
    keys = [(1.6, WAVE_C)]
    for _ in range(waves):
        keys += [(0.45, WAVE_OUT), (0.45, WAVE_C)]
    keys += [(0.3, WAVE_C), (1.6, None)]
    return _keyframes(q_now, keys)


def high_five(q_now):
    """Hand up in front, palm forward, held 2.5 s for the person to hit it, back down."""
    return _keyframes(q_now, [(2.4, HI5), (2.5, HI5), (2.2, None)])
