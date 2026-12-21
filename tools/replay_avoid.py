#!/usr/bin/env python3
"""Replay recorded follow sessions through the robot's planner + hard front stop and say WHY it stood still.

    python tools/replay_avoid.py [recordings/2*] [--variant NAME ...]

Open loop: every recorded cycle (lidar + camera depth points as the robot planned with them, the tracked person,
odometry) goes through tools/follow_real.py's robot_config / front_count and cashier/follow.py, in order. The
robot's real motion came from the recorded commands, so this says what the planner WOULD decide in each recorded
situation, not where it would have walked. Per cycle with the person tracked and further than the follow distance
(the robot should be walking), the reason it would not:
  front:person   hard stop, the followed person's own body too close        (correct)
  front:hand     hard stop, points within 0.25 m of the robot's own hand    (false)
  front:other    hard stop, anything else
  yield:person   yielding to "moving" points within 1.2 m of the followed person (their own limbs; false)
  yield:other    yielding to something else moving ahead
  blocked        no free corridor toward the person
  corridor-stop  follow.py's stop_dist check on the chosen corridor
  slow           walking, but < 40 % of the speed the gap allows (obstacle slow-down)
Variants (--variant) change one thing at a time to measure a fix; "all" runs every variant.
"""
import argparse
import collections
import glob
import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import follow_real as FR  # noqa: E402
from cashier.arms import MOTORS, arm_points  # noqa: E402
from cashier.follow import Follower  # noqa: E402
from cashier.recording import Recording  # noqa: E402

ARGS = SimpleNamespace(params=os.path.join(ROOT, "sim", "follow_params.json"), vmax=float(os.environ.get("G1_VMAX", "0.7")), wmax=float(os.environ.get("G1_WMAX", "1.5")), turn_comp=1.45,
                       follow_dist=1.15, lag=0.4, stop_time=0.6, person_min=0.45, time_gap=0.2, max_follow=1.35)


def hand_dist(pts, arm_q):
    """Distance of each point to the nearer of the robot's two hands (inf without arm angles)."""
    if arm_q is None or not len(pts):
        return np.full(len(pts), np.inf)
    q = np.zeros(29); q[15:29] = arm_q
    d = np.full(len(pts), np.inf)
    for side in ("left", "right"):
        k = arm_points(side, [q[i] for i in MOTORS[side]])
        a, b = np.asarray(k[2]), np.asarray(k[3])
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    return d


def replay(sessions, variant=None, verbose=False):
    V = variant or {}
    reasons = collections.Counter()
    n_should = 0
    fidelity = []
    for s in sessions:
        R = Recording(s)
        cfg = FR.robot_config(ARGS)
        for k, v in V.get("cfg", {}).items():
            setattr(cfg, k, v)
        fol = Follower(cfg=cfg)
        base_follow = cfg.follow_dist
        last_t = None
        for c in R.cycles():
            if not (c.get("active") and c.get("go")) or c.get("pose") is None:
                fol, last_t = Follower(cfg=cfg), None
                continue
            t = c["t"]
            dt = 1 / 15 if last_t is None else min(t - last_t, 0.3)
            last_t = t
            pts = R.lidar(t).astype(np.float64)
            if "filter" in V:
                pts = V["filter"](pts, c)
            person = np.array(c["person"]) if c.get("person") is not None else None
            v_now = float(c.get("speed") if c.get("speed") is not None else np.hypot(*c["odom_vel"][:2]))
            cfg.follow_dist = min(base_follow + ARGS.time_gap * max(fol.cmd[0], 0.0), ARGS.max_follow)
            plan_pts = pts[pts[:, 2] >= V.get("plan_z_min", FR.PLAN_Z_MIN)]   # as the robot: floor cut (2026-12-01)
            if person is not None:
                plan_pts = plan_pts[np.hypot(plan_pts[:, 0] - person[0], plan_pts[:, 1] - person[1]) > 0.9]
            plan_person = person
            if person is not None:
                r_p = float(np.hypot(*person))
                plan_person = person * max(r_p - v_now * ARGS.lag, 0.05) / max(r_p, 1e-6)
            cmd, state = fol.step(plan_pts, plan_person, t, dt, pose=tuple(c["pose"]))
            cmd = np.array(cmd, float)
            fc = V.get("front_count", FR.front_count)
            nb = fc(pts, person, fol.cmd[0], v_now, ARGS) if "front_count" not in V else fc(pts, person, fol.cmd[0], v_now, ARGS, c)
            if nb >= 5:
                cmd[0] = min(cmd[0], 0.0)
            fidelity.append(state.split("+")[0] == str(c["state"]).split("+")[0])
            if person is None:
                continue
            gap = float(np.hypot(*person)) - cfg.follow_dist
            if gap < 0.15:
                continue                                  # at follow distance: standing is right
            n_should += 1
            if nb >= 5:
                mine = np.hypot(pts[:, 0] - person[0], pts[:, 1] - person[1]) <= 0.9
                x1 = FR.FRONT_BOX[1] + FR.FRONT_BOX_PER_MPS * max(fol.cmd[0], 0)
                box = (pts[:, 0] > 0.2) & (pts[:, 0] < x1) & (np.abs(pts[:, 1]) < 0.35) & (pts[:, 2] > 0.1) & \
                    (pts[:, 2] < 1.6)
                other = box & ~mine
                if other.sum() < 5:
                    why = "front:person"
                elif (hand_dist(pts[other], c.get("arm_q")) < 0.25).mean() > 0.5:
                    why = "front:hand"
                else:
                    why = "front:other"
            elif state.startswith("yielding"):
                mi = getattr(fol, "moving_info", (0, 9, 9))
                why = "yield:person" if np.hypot(mi[1] - person[0], mi[2] - person[1]) < 1.2 else "yield:other"
            elif state.startswith("blocked"):
                why = "blocked"
            elif state.endswith("+stop"):
                why = "corridor-stop"
            elif fol.cmd[0] < 0.4 * min(cfg.v_max, cfg.gap_gain * gap):
                why = "slow"
            else:
                why = "walking"
            reasons[why] += 1
    return reasons, n_should, float(np.mean(fidelity)) if fidelity else 0.0


def show(name, r, n, fid=None):
    held = n - r["walking"]
    parts = "  ".join(f"{k} {r[k] / max(n, 1) * 100:4.1f}%" for k in
                      ("front:person", "front:hand", "front:other", "yield:person", "yield:other", "blocked",
                       "corridor-stop", "slow"))
    print(f"{name:22s} walking {r['walking'] / max(n, 1) * 100:5.1f}% | held/slow {held / max(n, 1) * 100:5.1f}%: {parts}"
          + (f"  (state match {fid * 100:.0f} %)" if fid is not None else ""))


VARIANTS = {
    "memory off in view": dict(cfg=dict(mem_skip_cone=38.0)),
    "stop strip +8 cm": dict(cfg=dict(stop_margin=0.08)),
    "both": dict(cfg=dict(mem_skip_cone=38.0, stop_margin=0.08)),
    "3rd nearest": dict(cfg=dict(min_pts=3)),
    "5th nearest": dict(cfg=dict(min_pts=5)),
    "both + 3rd": dict(cfg=dict(mem_skip_cone=38.0, stop_margin=0.08, min_pts=3)),
    "both + 5th": dict(cfg=dict(mem_skip_cone=38.0, stop_margin=0.08, min_pts=5)),
    "yield skip person": dict(cfg=dict(yield_skip_person=1.0)),
    # 2026-11-27 (what kept it from walking on 2026-11-26)
    "acc 1.0": dict(cfg=dict(acc=1.0)),
    "acc 1.4": dict(cfg=dict(acc=1.4)),
    "movers >= 30 pts": dict(cfg=dict(move_min_pts=30)),
    "movers 2 cycles": dict(cfg=dict(yield_cycles=2)),
    "movers 3 cycles": dict(cfg=dict(yield_cycles=3)),
    "yield skip person 1.4": dict(cfg=dict(yield_skip_person=1.4)),
    "stop memory 0.5 m": dict(cfg=dict(stop_mem_r=0.5)),
    "stop memory 0.3 m": dict(cfg=dict(stop_mem_r=0.3)),
    "acc 1.4 + 3 cycles + skip 1.4": dict(cfg=dict(acc=1.4, yield_cycles=3, yield_skip_person=1.4)),
    "no floor cut (PLAN_Z_MIN 0)": dict(plan_z_min=-9.0),
    # 2026-12-02: corridor stops = remembered stray chest-height points 0.2-0.4 m ahead while avoiding (live view clear)
    "mem skip from 0.25 m": dict(cfg=dict(mem_skip_min=0.25)),
    "mem skip from 0.20 m": dict(cfg=dict(mem_skip_min=0.20)),
    "mem skip from 0.15 m": dict(cfg=dict(mem_skip_min=0.15)),
    "mem skip from 0.20 m, cone 50": dict(cfg=dict(mem_skip_min=0.20, mem_skip_cone=50.0)),
    "stop memory 0.2 m": dict(cfg=dict(stop_mem_r=0.2)),
    "mem skip tall > 0.5 m from 0.15": dict(cfg=dict(mem_skip_tall=0.5)),
    "mem skip tall > 0.35 m from 0.15": dict(cfg=dict(mem_skip_tall=0.35)),
    "mem skip tall > 0.7 m from 0.15": dict(cfg=dict(mem_skip_tall=0.7)),
    "stop memory off": dict(cfg=dict(stop_mem_r=0.0)),
    "robot before 2026-11-25 fix": dict(cfg=dict(mem_skip_cone=0.0, stop_margin=-1.0, min_pts=1,
                                                 yield_skip_person=0.0)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*", default=sorted(glob.glob(os.path.join(ROOT, "recordings", "2*"))))
    ap.add_argument("--variant", nargs="*", default=[], help=f"{list(VARIANTS)} or all")
    a = ap.parse_args()
    r, n, fid = replay(a.sessions)
    print(f"{n} cycles where the person was tracked and further than the follow distance")
    show("current robot code", r, n, fid)
    for name in (list(VARIANTS) if "all" in a.variant else a.variant):
        r, n, _ = replay(a.sessions, VARIANTS[name])
        show(name, r, n)


if __name__ == "__main__":
    main()
