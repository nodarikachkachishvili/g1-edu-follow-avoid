"""Talking gestures: the G1 moves its arms a little, like a person, while it speaks (follow-mode voice messages).

How: rt/arm_sdk (Unitree's arm override on top of the locomotion controller; blend weight in motor_cmd[29].q, like
unitree_sdk2_python/example/g1/high_level/g1_arm7_sdk_dds_example.py). Published only while a gesture runs:
  weight 0 -> 1 (0.4 s, holding the arms where they are) -> ease into a relaxed "talking" pose with both forearms
  forward -> small beat movements (right hand leads, left hand half as much, a fresh random rhythm per message) for
  the length of the clip -> back to the start pose -> weight 1 -> 0 (0.4 s) -> stop publishing.
Safety:
  - only while the robot stands still (no walking / turning / stick input): arms swing for balance when walking or
    running, so a gesture never starts then, and one in progress is cut short (fast ease-out) as soon as it moves;
  - waist held where it was at the start (stiff, like Unitree's own arm examples); Dex3 hands not touched;
  - small amplitudes inside a pose with the hands ~0.3 m in front of the torso (no contact with the body);
  - any error -> weight to 0.
Standalone test ON THE ROBOT, standing, harness on (one 4 s gesture):
    python -m cashier.gestures --iface eth0 --secs 4
"""
import math
import random
import threading
import time

import numpy as np

WEIGHT_SLOT = 29
LEFT = list(range(15, 22))      # shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw
RIGHT = list(range(22, 29))
WAIST = [12, 13, 14]
JOINTS = WAIST + LEFT + RIGHT

# talking pose (rad): upper arms a little forward (~11 deg) and out, elbows bent ~69 deg -> hands a bit in front
# (2026-11-26: shoulders -0.05 was too far back, -0.45 / elbows 1.10 too much; asked for "a little forward")
POSE = {
    15: -0.20, 16: 0.18, 17: -0.10, 18: 1.20, 19: 0.25, 20: 0.0, 21: 0.0,      # left
    22: -0.20, 23: -0.18, 24: 0.10, 25: 1.20, 26: -0.25, 27: 0.0, 28: 0.0,     # right
}
# beat amplitude per joint (rad), right hand; left uses LEFT_SCALE of it (mirrored roll / yaw / wrist roll)
AMP = {"sp": 0.07, "sr": 0.03, "sy": 0.06, "el": 0.09, "wr": 0.15, "wp": 0.06}   # ~60 % of the first (moved too much)
LEFT_SCALE = 0.5
KP = {"arm": 40.0, "wrist": 20.0, "waist": 200.0}
KD = {"arm": 1.0, "wrist": 0.8, "waist": 5.0}


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


class Gestures:
    """g = Gestures(joints_fn)   joints_fn() -> 29 motor angles or None (cashier/remote.Remote.joints)
    g.moving = True/False        set every control cycle (robot walking / turning / driven by the sticks)
    g.talk(seconds)              start a gesture for one spoken message (ignored while moving or busy)"""

    def __init__(self, joints_fn, enabled=True, hz=50.0):
        self.joints, self.enabled, self.dt = joints_fn, enabled, 1.0 / hz
        self.moving = False
        self.busy = False
        self.n_done = self.n_skipped = 0
        self.pub = None
        if enabled:
            from unitree_sdk2py.core.channel import ChannelPublisher
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
            from unitree_sdk2py.utils.crc import CRC
            self.pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
            self.pub.Init()
            self.cmd, self.crc = unitree_hg_msg_dds__LowCmd_(), CRC()

    def talk(self, secs, keep=None, onset=None):
        """Talking for `secs` seconds; with keep (a function), it lasts while keep() is True, at most `secs`.
        onset() -> True once per stressed syllable in the voice: a hand gesture is made then (else every ~1.5 s)."""
        if not self.enabled or self.busy or self.moving:
            self.n_skipped += 1
            return False
        q0 = self.joints()
        if q0 is None:
            self.n_skipped += 1
            return False
        self.busy = True
        threading.Thread(target=self._run, args=(np.array(q0[:29], float), float(secs), keep, onset), daemon=True).start()
        return True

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

    # Human-like: no constant swinging. People hold their hands still and make a short stroke on a stressed word
    # (2026-11-26: continuous sine beats "swing too much"). Each stroke = offsets (rad) for the right arm
    # [shoulder pitch, roll(+ = out), yaw, elbow, wrist roll(+ = palm up), wrist pitch], duration s, rise fraction.
    STROKES = {
        "beat":    ([0.00, 0.00, 0.00, -0.09, 0.00, 0.10], 0.45, 0.35),   # quick small downward flick
        "open":    ([-0.03, 0.08, 0.00, -0.04, 0.30, 0.00], 1.00, 0.35),  # hands open, palms turn up
        "present": ([-0.08, 0.02, 0.00, -0.10, 0.12, 0.00], 0.90, 0.40),  # small push forward ("here...")
    }
    STROKE_P = (("beat", "r", 0.40), ("beat", "both", 0.15), ("beat", "l", 0.10), ("open", "both", 0.20),
                ("present", "r", 0.15))

    @staticmethod
    def _bump(t, dur, rise):
        if t < 0 or t > dur:
            return 0.0
        return _smooth(t / (rise * dur)) if t < rise * dur else 1.0 - _smooth((t - rise * dur) / ((1 - rise) * dur))

    def _offsets(self, t, strokes):
        off = {}
        for (name, side, t_s, gain) in strokes:
            vec, dur, rise = self.STROKES[name]
            b = gain * self._bump(t - t_s, dur, rise)
            if b == 0.0:
                continue
            for s_name, base, sign, scale in (("r", 22, -1.0, 1.0), ("l", 15, 1.0, LEFT_SCALE)):
                if side not in (s_name, "both"):
                    continue
                k = b * (scale if side == "both" else 1.0)
                for i, v in enumerate(vec):
                    mirror = sign if i in (1, 2, 4) else 1.0        # roll / yaw / wrist roll mirror left-right
                    off[base + i] = off.get(base + i, 0.0) + k * v * mirror
        return off

    def _run(self, q0, secs, keep=None, onset=None):
        try:
            rnd = random.Random()
            strokes, last_stroke, ended = [], -10.0, False
            names, sides, probs = zip(*self.STROKE_P)
            pose = q0.copy()
            for j, v in POSE.items():
                pose[j] = v
            t_in, t_to, t_back, t_out = 0.4, 0.7, 0.6, 0.4
            talk = max(secs, 1.0)
            t0 = time.time()
            nxt = t0
            q = q0.copy()
            cut = None                   # time when it had to stop early (robot started moving)
            while True:
                t = time.time() - t0
                if cut is None and self.moving:
                    cut = t
                if cut is not None:      # fast ease back to q0 from wherever it is, then release
                    a = _smooth((t - cut) / 0.3)
                    qc = q * (1 - a) + q0 * a
                    w = 1.0 - _smooth((t - cut - 0.3) / 0.3)
                    self._send(qc, w)
                    if t - cut > 0.6:
                        break
                else:
                    tt = t - t_in
                    if t < t_in:                                     # take over, holding still
                        q, w = q0.copy(), _smooth(t / t_in)
                    elif keep is not None and not ended and t_to + 0.5 < tt < talk and not keep():
                        talk, ended = tt + 0.5, True                 # speech ended: finish the stroke and go back
                        continue
                    elif tt < t_to + talk:                           # ease in + strokes on stressed words
                        a = _smooth(tt / t_to)
                        hit = onset() if onset is not None else False
                        quiet = tt - last_stroke
                        if tt > t_to and tt < talk - 0.6 and ((hit and quiet > 0.7) or quiet > (2.5 if onset else 1.5)):
                            k = rnd.choices(range(len(names)), weights=probs)[0]
                            strokes.append((names[k], sides[k], tt, rnd.uniform(0.7, 1.0)))
                            strokes = strokes[-4:]
                            last_stroke = tt
                        off = self._offsets(tt, strokes)
                        off[15] = off.get(15, 0.0) + 0.015 * math.sin(2 * math.pi * 0.23 * tt)   # alive, barely
                        off[22] = off.get(22, 0.0) + 0.015 * math.sin(2 * math.pi * 0.19 * tt + 1.0)
                        env = _smooth(tt / t_to) * _smooth((t_to + talk - tt) / 0.5)
                        q = q0 * (1 - a) + pose * a
                        for j, v in off.items():
                            q[j] += env * v
                        w = 1.0
                    elif tt < t_to + talk + t_back:                  # back to the start pose
                        a = _smooth((tt - t_to - talk) / t_back)
                        q, w = pose * (1 - a) + q0 * a, 1.0
                    elif tt < t_to + talk + t_back + t_out:          # hand back to Unitree's controller
                        q, w = q0.copy(), 1.0 - _smooth((tt - t_to - talk - t_back) / t_out)
                    else:
                        break
                    self._send(q, w)
                nxt += self.dt
                time.sleep(max(0.0, nxt - time.time()))
            self._send(q0, 0.0)
            self.n_done += 1
        except Exception as e:           # noqa: BLE001 - never leave the arms overridden
            print(f"\n[gestures] {e}")
            try:
                self._send(q0, 0.0)
            except Exception:            # noqa: BLE001
                pass
        finally:
            self.busy = False


def main():
    import argparse
    ap = argparse.ArgumentParser(description="one talking gesture on the real G1 (standing, harness on)")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--secs", type=float, default=4.0)
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, a.iface)
    from cashier.remote import Remote
    r = Remote()
    t0 = time.time()
    while r.joints() is None and time.time() - t0 < 5:
        time.sleep(0.05)
    if r.joints() is None:
        raise SystemExit("no rt/lowstate")
    g = Gestures(r.joints)
    print("gesture start")
    g.talk(a.secs)
    while g.busy:
        time.sleep(0.05)
    print("done (arms back to Unitree's controller)")


if __name__ == "__main__":
    main()
