#!/usr/bin/env python3
"""Human following + obstacle avoidance on the REAL G1 (roadmap #2). Runs ON the G1 user computer (.164).

    tools/robot_follow.sh --check          # sensors only, never moves: lidar sectors, people, lidar orientation
    tools/robot_follow.sh                  # dry run: full loop, prints the Move() it WOULD send
    tools/robot_follow.sh --live           # moves, only while you HOLD the space bar (dead-man), 0.3 m/s cap

Decision part = cashier/follow.py (tuned in sim/follow_sim.py, sim/follow_params.json), unchanged.
Inputs: Mid-360 points (cashier/mid360.py) + depth-camera obstacle points and people from the head D435
(cashier/person_cam.py; the lidar is nearly blind straight ahead below ~1 m, the camera covers that), odometry from
rt/odommodestate. Output: LocoClient.SetVelocity(vx, vy, wz, duration=0.4) - the robot stops by itself 0.4 s
after the last command if this script dies. Unitree's walking controller does legs and balance.

Who is followed: at start stand 0.8-3 m in front of the robot (within +-25 deg); that person is locked. When their
track id is lost, the lock moves to a person seen within 0.6 m of where they were (and only if exactly one).

Extra safety on top of follow.py (all force vx = vy = 0):
  * lidar, camera or odometry data older than 0.3 s
  * any lidar point in the box 0.20-0.55 m in front, |y| < 0.35 m, 0.10-1.60 m high
  * dead-man not held (--live): commands stop, follow.py's speed is reset to 0 so it ramps up again
  * robot not in a walking FSM state (--live refuses to start)
Keep the remote in hand: its damping / e-stop combination is the real stop.
"""
import argparse
import json
import math
import os
import select
import signal
import sys
import threading
import time
try:                  # Windows (training PC) has neither; only the dead-man key needs them
    import termios
    import tty
except ImportError:
    termios = tty = None

# 2026-11-26: 7 math-library worker threads (one per core) busy-waited at ~80 % CPU each: the whole program used 6.7 of
# the Jetson's 8 cores and the head camera got 7 fps ("camera stale" stops, lost people). Two threads are plenty here:
# YOLO runs on the GPU.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cashier.follow import FollowConfig, Follower  # noqa: E402
if os.environ.get("FOLLOW_PROFILE"):       # FOLLOW_PROFILE=30: where the CPU time goes -> out/profile.txt
    from cashier.sampler import start as _prof_start  # noqa: E402
    _prof_start(float(os.environ["FOLLOW_PROFILE"]), os.path.join(ROOT, "out", "profile.txt"))
from cashier.mid360 import Mid360  # noqa: E402
from cashier.voice import Voice, voice_for_state  # noqa: E402
from cashier.appearance import hist_distance  # noqa: E402
from cashier.arms import arms_mask  # noqa: E402

WALK_FSM = {500, 501, 801}          # G1 locomotion states that accept velocity commands (+ --run-fsm)
SWITCH_TO_RUN = {550}               # seen on 2026-11-25; accepted as walking in one run, the robot then ignored
                                    # 15 s of speed commands (odometry 0.00 m/s) -> switch to --run-fsm first
STAND_FSM = 4                       # locked standing (L2+Up); --remote switches it to walking (501) on SELECT+A
FRONT_BOX = (0.20, 0.45, 0.35, 0.10, 1.60)   # x0, x1 (at standstill), |y|, z0, z1
FRONT_BOX_PER_MPS = 0.4                       # x1 grows by this many m per m/s of forward speed
PLAN_Z_MIN = 0.12                             # planner ignores points lower than this (shiny floor, 2026-12-01)
# (was 0.55 + 0.5 v: with the shorter follow distance asked for on 2026-11-25 it kept hitting the person)


class Odom:
    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        self.pose, self.stamp, self.vel = None, 0.0, np.zeros(3)
        self.sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
        self.sub.Init(self._cb, 10)

    def _cb(self, m):
        self.pose = (float(m.position[0]), float(m.position[1]), float(m.imu_state.rpy[2]))
        self.vel = np.array([m.velocity[0], m.velocity[1], m.yaw_speed])
        self.stamp = time.time()

    def age(self):
        return time.time() - self.stamp if self.stamp else np.inf


class DeadMan:
    """Space bar held = go. Key auto-repeat starts after ~0.5 s, so a press counts for 0.65 s."""

    def __init__(self, hold=0.65):
        self.hold, self.last, self.quit = hold, 0.0, False
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        if self.fd is None:
            return
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.quit:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                ch = sys.stdin.read(1)
                if ch == " ":
                    self.last = time.time()
                elif ch in "qQ":
                    self.quit = True

    def held(self):
        return time.time() - self.last < self.hold

    def restore(self):
        if self.fd is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


def front_blocked(pts, vx=0.0):
    x0, x1, yw, z0, z1 = FRONT_BOX
    x1 += FRONT_BOX_PER_MPS * max(vx, 0.0)
    m = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (np.abs(pts[:, 1]) < yw) & (pts[:, 2] > z0) & (pts[:, 2] < z1)
    return int(m.sum())


def robot_config(a):
    """FollowConfig for the real robot: sim/follow_params.json + the live-run fixes below (also used by
    tools/replay_avoid.py, so the replay plans exactly like the robot)."""
    p = json.load(open(a.params)) if os.path.exists(a.params) else {}
    cfg = FollowConfig(**{k: v for k, v in p.items() if k in FollowConfig.__dataclass_fields__})
    cfg.v_max, cfg.w_max, cfg.follow_dist = min(cfg.v_max, a.vmax), a.wmax / a.turn_comp, a.follow_dist
    # 2026-11-26 run (FSM 802): turning in place at the sim's search rate (0.29, sent 0.42) did not turn the robot at
    # all (odometry 0.02 rad/s); it needs >= 0.5 planned (0.7 sent) to really turn, so searching only stood still
    if getattr(a, "search_w", None):
        cfg.search_w = min(a.search_w, cfg.w_max)
    # real Mid-360: every scan hits new spots, so static walls show up to 3 "new" points per cycle at 0.15 m
    # (measured 2026-11-25); a person walking within 1.3 m gives hundreds
    cfg.move_eps, cfg.move_min_pts = 0.25, 15
    # 2026-11-25 live run: a hoist strap 0.22 m behind the head zeroed all forward speed (the sim slows for
    # obstacles in every direction), and it wobbled left/right in front of a box. Box replay (40 s, 10 seeds):
    # stop/slow 0.60/1.50 m -> ~10 turn flips, 31 s; 0.50/1.20 + w_keep 0.3 -> ~4 flips, 20 s; box clearance
    # 0.53 m in both (set by the corridor width, not the stop distance). FRONT_BOX stays the hard stop.
    cfg.stop_dist, cfg.slow_dist = max(cfg.stop_dist, 0.45), 0.9
    cfg.near_front_only, cfg.w_keep = True, 0.3
    # second live run: yielding 53 % of the held time and slowed by the harness/helper behind and beside it.
    # near_front_only now also limits yielding to movers within +-60 deg ahead (helper 0.5 m behind: 1.6 -> 3.5 m
    # walked in 12 s in a replay). Logged states now say where the "moving" points were.
    # third live run: still yielding 48 %, "moving" points at (+0.65, +-0.93) = the pushed gantry's posts
    cfg.ignore_comoving = True
    # fifth run: still 27 % yielding, movers at (+0.66, +-0.93) = gantry posts at 55 deg when it is pushed while
    # the robot stands/turns. A person stepping into the path comes through +-50 deg.
    cfg.front_cone = 50.0
    # 2026-11-25 running-mode run: slowed for anything within 1.2 m in +-50 deg (median 0.8 m away), the person
    # walked out of view and was lost; delays from slow ramps and 1 s yield holds. Narrower/closer slow-down,
    # faster ramps, shorter yield hold.
    cfg.front_cone = 35.0
    cfg.w_acc, cfg.yield_hold = 3.0, 0.5
    # first follow run: median 0.19 m/s (gap-limited), lost the person by a wall, yielded to the person's own
    # steps (camera torso point vs lidar legs differ > 0.4 m). Faster gap closing, wider "this is the person".
    cfg.gap_gain, cfg.person_radius = 1.2, 0.55
    # 2026-11-25 22:01-22:04 runs: while going after the person the robot was slower than the gap allowed 55-95 %
    # of the time (vx p50 0.40-0.58 with 0.55-1.06 m to close), the person got > 2 m away and out of view.
    # Replay (walker 0.8 m/s, clutter, 0.4 s robot lag): gain 2.0 -> 0.90 m behind instead of 1.11, same stop.
    cfg.gap_gain = 2.0
    # 2026-11-25 replay of all 33 recorded sessions (tools/replay_avoid.py): with the person tracked and beyond the
    # follow distance the planner let it walk only 56 % of the time. Single stray points (noise, missed hand
    # points) stopped it, and the 1.5 s obstacle memory kept each of them for 1.5 s ("corridor stop"
    # 12.5 %); the straight-ahead stop strip was 1 m wide (robot 0.64 m). Fixes (walking 56 -> 69 %; the hard
    # FRONT_BOX stop is unchanged; MuJoCo follow_sim, 40 rooms: no box/pillar touched with or without them):
    cfg.min_pts = 3              # an obstacle = the 3rd nearest point, not the nearest
    cfg.stop_margin = 0.08       # stop strip = robot + 8 cm a side (path choice keeps the 18 cm margin)
    cfg.mem_skip_cone = 38.0     # no remembered points where the head camera looks now (it shows the live state)
    # obstacle memory 1.5 -> 0.8 s (2026-11-26 runs, tools/replay_avoid.py): with the path to the person clear in 83 % of
    # the corridor stops, the smeared old points stopped it (walking 37.5 -> 44.9 % of the time it should).
    # tools/tune_avoid.py --check, 240 held-out sim rooms: obstacle rooms 1 -> 1, walker rooms 72 -> 72, walk
    # 62.7 -> 67.0 %, reached the end 76.7 -> 79.6 %. 0.5 s walked more but touched one more obstacle: not used.
    cfg.map_memory = 0.8
    cfg.yield_skip_person = 1.0  # do not yield to the followed person's own arms / legs
    # 2026-11-27 (tools/replay_avoid.py breakdown of 2026-11-26): 297 of 399 "slow" cycles were the 0.6 m/s^2 speed-up
    # after a stop, most yields were 15-30 noisy "moving" points (+ the hold), many at 1.0-1.4 m from the person.
    # Replay 2026-11-26, walking when it should 45.8 -> 65.1 % (all recordings 67.0 -> 78.1 %). MuJoCo, 720 rooms
    # never used for tuning (1000-1719, 0.4 s lag): obstacle rooms 5 -> 4, crossing-walker rooms 212 -> 201,
    # reached the person 78.5 -> 78.4 %. The hard FRONT_BOX stop is unchanged. (5-h search tools/tune_avoid.py
    # TUNE_SPACE=walk found nothing better that did not add walker contacts; slow_dist 1.0 on top: obstacle rooms
    # 0, reached 81.9 %, but walker rooms 214 - not used.)
    cfg.acc = 1.4                # m/s^2 speeding up (braking stays 1.5)
    cfg.yield_cycles = 3         # something must move 3 cycles in a row (0.2 s) before it yields
    cfg.yield_skip_person = 1.4  # movers within 1.4 m of the followed person are their own arms / legs
    # 2026-12-02 (tools/replay_avoid.py breakdown of the corridor stops on 2026-11-26 / 12-01): 97 % happened while
    # avoiding, the chosen path free, the straight-ahead strip blocked by REMEMBERED points 0.2-0.4 m ahead (85 %) -
    # a few stray chest-height returns per scan (z 0.9-1.1 m, nothing there in the head camera) that the 0.8 s memory
    # stacked past min_pts. Drop remembered points higher than 0.5 m in the camera cone from 0.15 m (low ones - boxes
    # at the feet - stay). Replay walking when it should 68.2 -> 73.3 % (11-26), 70.0 -> 77.1 % (12-01); MuJoCo 960
    # held-out rooms (1000-1959): obstacle rooms 8 -> 8, walker rooms 284 -> 284, walk 76.3 -> 81.0 %, reached
    # 79.2 -> 78.9 %. (Without the height test - all points from 0.15 m: obstacle rooms 8 -> 9: not used.)
    cfg.mem_skip_tall = 0.5
    if getattr(a, "avoid_profile", "default") == "keepup":
        # tools/tune_avoid.py night search 2 (TUNE_W=1.0,1.0,0.2), 240 held-out sim rooms vs the default: reached the
        # person 79.6 -> 91.7 %, lost 24.9 -> 19.7 %, obstacle rooms 1 -> 0, clearance p10 6.5 -> 11.3 cm, walk 67.0 ->
        # 66.5 %, BUT crossing-walker contact rooms 72 -> 76: opt-in only, try it with the e-stop in hand
        for k, v in {"slow_dist": 1.005, "stop_dist": 0.456, "front_cone": 43.329, "w_free": 1.587, "look_ahead": 1.755, "margin": 0.148, "min_pts": 3.425, "yield_dist": 1.258, "yield_hold": 0.619, "gap_gain": 2.102, "w_turn": 0.171}.items():
            setattr(cfg, k, int(round(v)) if k == "min_pts" else v)
    if getattr(a, "avoid_profile", "default") == "careful":
        # night search 3 (240 search rooms, walker contacts weighted 6x), 240 held-out rooms vs the default: walker
        # contact rooms 72 -> 68, obstacle rooms 1 -> 0, clearance p10 6.5 -> 16.4 cm, walk 67.0 -> 66.8 %, BUT reached
        # the person 79.6 -> 67.9 %, lost 24.9 -> 29.0 %: for crowded places, opt-in
        for k, v in {"slow_dist": 0.951, "stop_dist": 0.461, "front_cone": 42.352, "w_free": 1.925, "look_ahead": 1.927, "margin": 0.246, "min_pts": 3.397, "yield_dist": 1.244, "yield_hold": 0.529, "gap_gain": 2.088, "w_turn": 0.129}.items():
            setattr(cfg, k, int(round(v)) if k == "min_pts" else v)
    return cfg


def front_count(pts, person, cmd_vx, v_now, a):
    """Points that trigger the hard front stop (>= 5 = stop). Other obstacles: FRONT_BOX, growing with the commanded
    speed; the followed person (lidar points <= 0.9 m from their camera point): their own minimum, growing with the
    measured speed (lag), normal approach is left to the follow controller."""
    if person is None:
        return front_blocked(pts, cmd_vx)
    mine = np.hypot(pts[:, 0] - person[0], pts[:, 1] - person[1]) <= 0.9
    nb = front_blocked(pts[~mine], cmd_vx)
    pm = a.person_min + a.stop_time * v_now     # delay + braking: 0.4 s let it end ~2 cm away (replay)
    p = pts[mine]
    nb_p = int(((p[:, 0] > 0.2) & (p[:, 0] < pm) & (np.abs(p[:, 1]) < 0.35) & (p[:, 2] > 0.1)).sum())
    return nb if nb >= 5 else nb_p


def to_world(pose, xy):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * xy[0] - s * xy[1], y + s * xy[0] + c * xy[1]])


def emb_distance(a, b):
    """1 - cosine similarity of two re-ID vectors (the model may be a running mean, so normalise both)."""
    return float(1.0 - np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


class Target:
    """Who to follow. The camera picks and re-confirms the person; between camera sightings the lidar keeps
    tracking the same body (the head camera looks 47 deg down and loses people beyond ~1.8 m)."""

    def __init__(self, lidar_secs=8.0, reid_thr=0.5, app_keep=30.0, reid_loose=0.75, lidar_gap=3.0, cam_confirm=1.5,
                 top_gap=6.0, top_thr=0.70, top_relock_thr=0.45, top_veto=True, top_keep=60.0, top_loose=0.70,
                 top_margin=0.12, veto_min=0.0, near_grow=0.0, top_metric="hist",
                 veto_tracked=True, relock_lone=False, lock_min=0.6, relock_top=False,
                 gallery=0, top_anywhere=False, top_cont=0.0, top_cont_gap=1.0, top_cont_r=0.5, top_cont_alone=1.2):
        self.id, self.world, self.seen, self.cam_seen, self.src = None, None, -1e9, -1e9, ""
        self.how = ""                  # which top-camera rule found them (refind / gap / cont / anywhere; replay stats)
        self.lidar_secs = lidar_secs          # max time on lidar alone (outside the camera's view) before giving up
        self.cam_confirm = cam_confirm        # inside the camera's view the camera must confirm within this many s
        self.reid_thr = reid_thr              # appearance distance that still counts as the same person (trained)
        self.reid_loose = max(reid_loose, reid_thr)   # with only one person in view: reject only clear mismatches
        self.lidar_gap = lidar_gap            # s the lidar keeps searching (around the predicted spot) after a loss
        self.vel_w = None                     # walking velocity of the person, world frame
        self.app = None                       # appearance (legs/shoes colour histogram) of the followed person
        self.app_keep = app_keep              # s to keep waiting for the same-looking person after losing them
        self.events = []                      # "locked" / "refound" for the voice
        # top-of-head camera (--top-follow): whole people at 1-5 m. Its shirt-colour model of the followed person is
        # learned while the head camera has them; it keeps / re-finds them further away (tools/replay_follow_far.py)
        self.app_up = None                    # upper-body Lab colour histogram of the followed person (top camera)
        self.app_up_n = 0                     # views averaged into it (frozen at 10)
        # thresholds from tools/eval_follow_reid.py f_top_upper_lab: 0.55 keeps ~95 % of the same person, 0.45 stricter
        # top_thr 0.55 -> 0.70 (2026-11-26 runs, tools/replay_target.py): the followed person's own shirt scored > 0.55
        # in 32-72 % of top views (worse up close and > 2.5 m), so the veto dropped them while they were the only person
        # in view (40 % of those frames; tracked 44.5 % -> 57.3 %). 0.75 let the stranger of 2026-11-25 in (wrong person
        # 0 -> 11 %); 0.70 keeps that at 0.1 %.
        self.top_gap, self.top_thr, self.top_relock_thr, self.top_veto = top_gap, top_thr, top_relock_thr, top_veto
        # replay of 2026-11-25 23:09 (tools/replay_follow_far.py): the followed person walked to 3-5 m, someone else
        # stood 1.3 m in front. The shirt veto held them off (0.75 from the model), but the followed person's own
        # shirt scored 0.49-0.68 from behind / far away (model learned up close, frozen), above the 0.45 re-find
        # threshold - after app_keep (30 s) the robot forgot both models and took the person in front for 35 s.
        # Now: the shirt model is kept top_keep s (the stranger in front stays vetoed); the person is found again
        # by the top camera with a looser shirt match (<= top_loose) when they are clearly the best of several people
        # in view (top_margin closer than the next), and once found kept by position with the loose match.
        self.top_keep, self.top_loose, self.top_margin = top_keep, top_loose, top_margin
        self.veto_min = veto_min              # no shirt veto closer than this (m): top camera sees only part of them
        self.near_grow = near_grow            # re-lock gate grows by this many m per s since last seen
        # top camera appearance: "hist" = upper-body Lab colour histogram (cashier/appearance.body_lab), "emb" = learned
        # re-ID vector (cashier/reid.py OSNet; top_people gives it as "upper" then), distance 1 - cosine
        self.top_metric = top_metric
        self.veto_tracked = veto_tracked      # False: no shirt veto on the person tracked a moment ago (< 0.5 s)
        self.relock_lone = relock_lone        # True: a lone person in front who passes the lock checks is taken back
        self.lock_min = lock_min              # m: nearest a person may be to be locked on
        self.relock_top = relock_top          # True: a head-camera person the top camera clearly confirms (same spot, re-ID <= top_relock_thr) is taken back
        self.gallery = gallery                # > 0: also keep up to this many different views of the person (top camera)
        self.gal = []                         #      and compare with the closest one (close up the view differs a lot)
        self.top_anywhere = top_anywhere      # True: tracked person not where expected - take a clear top match anywhere
        self.top_cont = top_cont              # > 0: < 1 s after a sighting, the only top person within 0.5 m of where they should be is them if re-ID <= this
        self.top_cont_gap, self.top_cont_r, self.top_cont_alone = top_cont_gap, top_cont_r, top_cont_alone
        self.prefer = None                    # (robot-frame xy, until time): lock only on the person there (--gesture-start)
        self.top_dist = hist_distance if top_metric == "hist" else emb_distance

    @staticmethod
    def lidar_find(pts, guess, min_pts=10):
        """Person-like lidar cluster near guess (robot frame): mean-shift, then check it stands alone and is tall.
        min_pts 10: 6 (with a looser ring test) let it take chairs and tables for the person (2026-11-25 22:20, it
        walked up to a chair and stood there); 15 lost people 1.5-2.5 m away. Height alone does not separate them:
        straight ahead the lidar is blind low, a close person's highest point is often only ~1.0 m."""
        o = pts[(pts[:, 2] > 0.3) & (pts[:, 2] < 1.9)]
        c = np.asarray(guess, float)
        for _ in range(4):
            m = np.hypot(*(o[:, :2] - c).T) < 0.4
            if m.sum() < min_pts:
                return None
            c = np.median(o[m, :2], axis=0)
        d = np.hypot(*(o[:, :2] - c).T)
        inner, ring = int((d < 0.4).sum()), int(((d > 0.5) & (d < 0.8)).sum())
        if inner < min_pts or ring > 1.0 * inner or o[d < 0.4, 2].max() < 0.9:
            return None                       # part of a wall / big object, or too low to be a person
        return c

    def _top_near(self, top, xy, r=0.6):
        if not top:
            return None
        d = [np.hypot(*(t["xy"] - xy)) for t in top]
        i = int(np.argmin(d))
        return top[i] if d[i] < r else None

    def _up(self, u):
        """Distance of a top-camera look to the followed person's model (mean, and the closest stored view)."""
        d = self.top_dist(u, self.app_up)
        if self.gallery and self.gal:
            d = min(d, min(self.top_dist(u, g) for g in self.gal))
        return d

    def _top_best(self, top):
        """The top-camera person who clearly looks like the followed person (stricter threshold), or None."""
        if not top or self.app_up is None:
            return None
        d = [self._up(t["upper"]) for t in top]
        i = int(np.argmin(d))
        return top[i] if d[i] <= self.top_relock_thr else None

    def _shirt_ok(self, xy, top):
        """Top camera veto: False when the top camera sees this person and their shirt clearly is not the followed
        person's (the head camera alone, with one person in view, accepted almost anyone: replay of 2026-11-25,
        person 3-6 m away -> on the WRONG person 61 % of the time)."""
        if not top or self.app_up is None or not self.top_veto or np.hypot(*xy) < self.veto_min:
            return True
        t = self._top_near(top, xy)
        return t is None or self._up(t["upper"]) <= self.top_thr

    def _top_confirmed(self, ok):
        """(id, xy, legs) of the head-camera person whom the top camera, at the same spot, clearly matches."""
        if not ok or self.app_up is None or not getattr(self, "_top", None):
            return None
        best = None
        for tid, p, h in ok:
            t = self._top_near(self._top, p, r=0.5)
            if t is not None:
                d = self._up(t["upper"])
                if d <= self.top_relock_thr and (best is None or d < best[0]):
                    best = (d, (tid, p, h))
        return best[1] if best else None

    def _lone_ok(self, person, top, now):
        tid, p, _, _, h = person
        if not (self.lock_min < np.hypot(*p) < 3.0 and abs(math.atan2(p[1], p[0])) < math.radians(35)):
            return False
        if self.app is not None and hist_distance(h, self.app) > self.reid_loose:
            return False
        if not self._shirt_ok(p, top):
            return False
        tb = self._top_best(top) if now - self.seen < 1.0 else None
        return tb is None or np.hypot(*(p - tb["xy"])) < 0.8

    def update(self, people, pose, now, pts, top=None):
        """people: [(id, xy, box, conf, appearance hist)] from cashier/person_cam.py.
        top: [dict(xy, upper, ...)] from cashier/top_people.py (None = top camera not used)."""
        xy = None
        thr = self.reid_thr
        self._top = top
        if self.id is not None and now - self.seen > 6.0:     # lost: wait for THIS person (by appearance) ...
            print(f"\n>>> lost person id {self.id}; waiting for them to come back in front of the robot")
            self.id, self.world, self.vel_w = None, None, None
        if self.app is not None and now - self.seen > self.app_keep:   # ... for app_keep s, then anyone
            print("\n>>> forgot the person's appearance; will lock on whoever stands in front")
            self.app = None
            if not top or self.app_up is None or now - self.seen > self.top_keep:
                self.app_up, self.app_up_n, self.gal = None, 0, []
        if self.app_up is not None and self.app is None and now - self.seen > self.top_keep:
            print("\n>>> forgot the person's shirt")
            self.app_up, self.app_up_n, self.gal = None, 0, []
        if self.id is None:                               # lock: someone standing in front
            lim = self.reid_loose if len(people) <= 1 else thr
            cand = [(np.hypot(*p), tid, p, h) for tid, p, _, _, h in people
                    if self.lock_min < np.hypot(*p) < 3.0 and abs(math.atan2(p[1], p[0])) < math.radians(35)
                    and (self.app is None or hist_distance(h, self.app) <= lim) and self._shirt_ok(p, top)]
            # still tracking the person a moment ago and the top camera clearly sees them: a head-camera person
            # elsewhere is someone else (2026-11-25 replay: someone 0.8 m in front - too close for the top camera to
            # check the shirt - was taken while the followed person stood 3.7 m away)
            if self.prefer is not None and now < self.prefer[1]:
                # follow started by a hand-raise: only the person who raised it (head-camera position within 0.8 m)
                cand = [c for c in cand if np.hypot(*(c[2] - self.prefer[0])) < 0.8]
            tb = self._top_best(top) if now - self.seen < 1.0 else None
            if tb is not None:
                cand = [c for c in cand if np.hypot(*(c[2] - tb["xy"])) < 0.8]
            if not cand:
                # the person we lost is further away: find them again by their shirt (top camera, stricter match)
                if top and self.app_up is not None:
                    tc = sorted([(self._up(t["upper"]), t) for t in top
                                 if 0.6 < np.hypot(*t["xy"]) < 6.0 and abs(math.atan2(t["xy"][1], t["xy"][0])) < math.radians(60)],
                                key=lambda c: c[0])
                    loose = []
                    if self.top_loose > 0 and tc and tc[0][0] <= self.top_loose:
                        if len(tc) > 1 and tc[1][0] - tc[0][0] >= self.top_margin:
                            loose = tc[:1]                    # clearly the best of several people in view
                        elif self.world is not None and pose is not None and now - self.seen < 0.7:
                            guess = Follower._to_robot(pose, self.world)[0]
                            if np.hypot(*(tc[0][1]["xy"] - guess)) < 0.6 and \
                                    (len(tc) == 1 or tc[1][0] - tc[0][0] >= 0.05):
                                loose = tc[:1]                # the one found a moment ago, still there
                    tc = [c for c in tc if c[0] <= self.top_relock_thr] or loose
                    if tc:
                        xy = min(tc, key=lambda c: c[0])[1]["xy"]
                        self.src, self.how = "top", "refind"
                        self.events.append("refound")
                        print(f"\n>>> found again by the top camera at x={xy[0]:.2f} y={xy[1]:.2f}")
                if xy is None:
                    return None
            if xy is None:
                _, self.id, xy, h = min(cand, key=lambda c: c[0])
                self.prefer = None
                again = self.app is not None
                self.app = h if self.app is None else 0.7 * self.app + 0.3 * h
                self.src = "camera"
                self.events.append("refound" if again else "locked")
                print(f"\n>>> {'found again' if again else 'locked on'} person id {self.id} at x={xy[0]:.2f} y={xy[1]:.2f}")
        else:
            # appearance is a tie-breaker: one person in view -> accept unless clearly different (loose cap);
            # several -> only good matches. 2026-11-25 at 1.0 m/s: the followed person's own detections had a
            # median distance 0.44 to their remembered look (motion blur, light), 20 % above the 0.50 default.
            lim = self.reid_loose if len(people) <= 1 else thr
            fresh = now - self.seen < 0.5
            ok = [(tid, p, h) for tid, p, _, _, h in people
                  if (self.app is None or hist_distance(h, self.app) <= lim)
                  and ((not self.veto_tracked and fresh and tid == self.id) or self._shirt_ok(p, top))]
            match = [(p, h) for tid, p, h in ok if tid == self.id]
            near = [] if self.world is None or pose is None else \
                sorted([(hist_distance(h, self.app) if self.app is not None else 0.0, tid, p, h) for tid, p, h in ok
                        if np.hypot(*(to_world(pose, p) - self.world)) < 0.9 + self.near_grow * min(now - self.seen, 2.0)],
                       key=lambda c: c[0])
            if match:
                (xy, h), self.src = match[0], "camera"
                if self.app is not None and hist_distance(h, self.app) < 0.7 * thr:
                    self.app = 0.95 * self.app + 0.05 * h          # follow slow changes (light, turning)
            elif near and now - self.seen < 4.0:
                old, (_, self.id, xy, h) = self.id, near[0]
                self.src = "camera"
                print(f"\n>>> re-locked id {old} -> {self.id} (looks the same)")
            elif self.relock_top and self._top_confirmed(ok) is not None:
                old, (self.id, xy, h) = self.id, self._top_confirmed(ok)
                self.src = "camera"
                print(f"\n>>> re-locked id {old} -> {self.id} (top camera confirms the look)")
            elif self.relock_lone and len(people) == 1 and self._lone_ok(people[0], top, now):
                # the only person in front passes the same checks as a first lock: take them back now instead of
                # waiting 6 s for the id to expire (2026-11-26: 44 % of the lost-while-alone frames)
                old, (self.id, xy, _, _, h) = self.id, people[0]
                self.src = "camera"
                print(f"\n>>> re-locked id {old} -> {self.id} (only person in front)")
            elif top and pose is not None and self.world is not None and now - self.seen < self.top_gap:
                # beyond the head camera (> ~1.8 m): a top-camera person where they should be by now, same shirt
                gap = now - self.seen
                step = self.vel_w * min(gap, 1.5) if self.vel_w is not None else np.zeros(2)
                guess = Follower._to_robot(pose, self.world + step)[0]
                tc = [(np.hypot(*(t["xy"] - guess)), t) for t in top]
                tc = [c for c in tc if c[0] < 0.6 + 0.8 * gap and
                      (self.app_up is None or self._up(c[1]["upper"]) <= self.top_thr)]
                if self.app_up is None and len(tc) > 1:
                    tc = []                                   # no shirt model yet: only when it is unambiguous
                how = "gap"
                if not tc and self.top_cont > 0 and gap < self.top_cont_gap:
                    near = [(np.hypot(*(t["xy"] - guess)), t) for t in top]
                    close = [c for c in near if c[0] < self.top_cont_r]
                    if len(close) == 1 and sum(c[0] < self.top_cont_alone for c in near) == 1 and \
                            (self.app_up is None or self._up(close[0][1]["upper"]) <= self.top_cont):
                        tc, how = close, "cont"
                if not tc and self.top_anywhere and self.app_up is not None:
                    st = sorted([(self._up(t["upper"]), t) for t in top if 0.6 < np.hypot(*t["xy"]) < 6.0],
                                key=lambda c: c[0])
                    if st and st[0][0] <= self.top_relock_thr and (len(st) == 1 or st[1][0] - st[0][0] >= self.top_margin):
                        tc, how = [(0.0, st[0][1])], "anywhere"
                if tc:
                    best = min(tc, key=lambda c: c[0])[1]
                    xy, self.src, self.how = best["xy"], "top", how
                    self.how_info = (gap, float(np.hypot(*(best["xy"] - guess))), self._up(best["upper"]) if self.app_up is not None else None,
                                     len(top))
            elif (pose is not None and self.world is not None and now - self.seen < self.lidar_gap
                  and now - self.cam_seen < self.lidar_secs):
                # search where they should be by now (last position + walking velocity), gate grows with time
                gap = now - self.seen
                step = self.vel_w * min(gap, 1.5) if self.vel_w is not None else np.zeros(2)
                guess_w = self.world + step
                got = self.lidar_find(pts, Follower._to_robot(pose, guess_w)[0])
                if got is not None and np.hypot(*(to_world(pose, got) - guess_w)) < 0.5 + 0.8 * gap:
                    # where the head camera reliably sees people (0.6-1.8 m, +-28 deg) a lidar-only "person" the
                    # camera does not confirm is furniture: 51 % of the losses in the 22:20 run were a chair
                    r_g, b_g = float(np.hypot(*got)), abs(math.degrees(math.atan2(got[1], got[0])))
                    in_view = 0.6 < r_g < 1.8 and b_g < 28
                    if not (in_view and now - self.cam_seen > self.cam_confirm):
                        xy = got
                self.src = "lidar"
            if xy is None:
                self.src = ""
                return None
        if top and self.src == "camera":
            # learn the shirt only when unambiguous: exactly one top-camera person near the head camera's target,
            # and (once learned) looking like the model already - else it drifted toward people standing nearby
            # FROZEN after the first 10 clear views: a slowly adapting model drifted to the person standing next
            # to the followed one (replay 2026-11-25: white shirt 0.43, brown hoodie 0.38 from the same model)
            near_t = [t for t in top if np.hypot(*(t["xy"] - xy)) < 1.0]
            if (self.gallery and self.app_up_n >= 10 and len(near_t) == 1 and len(top) == 1
                    and np.hypot(*(near_t[0]["xy"] - xy)) < 0.6 and len(self.gal) < self.gallery):
                # only person in the top camera's view, at the head camera's target, close enough to the model but
                # a new view of them (> 0.15 from every stored one)
                u = near_t[0]["upper"]
                if self._up(u) <= self.top_thr and all(self.top_dist(u, g) > 0.15 for g in self.gal):
                    self.gal.append(u)
            if self.app_up_n < 10 and len(near_t) == 1 and np.hypot(*(near_t[0]["xy"] - xy)) < 0.6:
                u = near_t[0]["upper"]
                if self.app_up is None or self._up(u) <= self.top_thr:
                    n = self.app_up_n
                    self.app_up = u if self.app_up is None else (n * self.app_up + u) / (n + 1)
                    self.app_up_n += 1
        if pose is not None:
            w = to_world(pose, xy)
            if self.world is not None and 0.02 < now - self.seen < 0.5:
                v = (w - self.world) / (now - self.seen)
                if np.hypot(*v) < 2.5:                            # ignore jumps
                    self.vel_w = v if self.vel_w is None else 0.7 * self.vel_w + 0.3 * v
            self.world = w
        self.seen = now
        if self.src == "camera":
            self.cam_seen = now
        return np.asarray(xy, float)


def sectors(pts):
    """Nearest obstacle (z 0.1-1.6 m) per 90-deg sector: front, left, back, right."""
    o = pts[(pts[:, 2] > 0.1) & (pts[:, 2] < 1.6)]
    if not len(o):
        return [np.inf] * 4
    a = np.degrees(np.arctan2(o[:, 1], o[:, 0]))
    r = np.hypot(o[:, 0], o[:, 1])
    out = []
    for lo, hi in ((-45, 45), (45, 135), (135, 225), (-135, -45)):
        m = ((a >= lo) & (a < hi)) | ((a + 360 >= lo) & (a + 360 < hi))
        out.append(r[m].min() if m.any() else np.inf)
    return out


def orientation_votes(pts, people):
    """Does the nearest lidar return in the camera person's direction match their camera distance, or does
    the one in the opposite direction? (Counting points near the person was fooled by walls behind the robot.)"""
    body = pts[(pts[:, 2] > 0.3) & (pts[:, 2] < 1.5)]
    if not len(body):
        return 0, 0
    ang = np.arctan2(body[:, 1], body[:, 0])
    rng = np.hypot(body[:, 0], body[:, 1])
    fwd = back = 0
    for _, xy, _, _ in people:
        R, b = np.hypot(*xy), math.atan2(xy[1], xy[0])
        hits = []
        for bb in (b, b + math.pi):
            m = np.abs(np.arctan2(np.sin(ang - bb), np.cos(ang - bb))) < math.radians(10)
            hits.append(m.any() and abs(rng[m].min() - R) < 0.3)
        fwd += int(hits[0] and not hits[1])
        back += int(hits[1] and not hits[0])
    return fwd, back


def run_check(lidar, cam, odom, secs):
    print("CHECK mode: nothing is sent to the robot.  Stand 1-2 m in front of the robot, then walk around it.")
    if cam:
        src = cam.pitch_src
        imu = f"{math.degrees(cam.pitch_imu):.1f}" if cam.pitch_imu is not None else "n/a"
        print(f"camera pitch {math.degrees(cam.pitch):.1f} deg down ({src}; IMU {imu}, URDF 47.6)")
    votes = [0, 0]
    t0 = time.time()
    while time.time() - t0 < secs:
        pts = lidar.points() if lidar else np.zeros((0, 3))
        people, cam_age = cam.get() if cam else ([], np.inf)
        cobs = cam.obstacles()[0] if cam else np.zeros((0, 3))
        cf = sectors(cobs)[0] if len(cobs) else np.inf
        f, l, b, r = sectors(pts)
        line = (f"lidar {len(pts):4d} pts age {lidar.age():.2f}s | nearest  front {f:4.2f}  left {l:4.2f}  back {b:4.2f}"
                f"  right {r:4.2f} m | front box {front_blocked(pts):3d}" if lidar else "lidar off")
        if cam:
            ppl = "  ".join(f"id{tid}:({xy[0]:.2f},{xy[1]:+.2f})" for tid, xy, _, _, _ in people) or "nobody"
            line += f" | cam {cam.fps:4.1f} fps, depth obstacles {len(cobs):4d} nearest front {cf:4.2f} m: {ppl}"
            if lidar and people:
                fv, bv = orientation_votes(pts, people)
                votes[0] += fv
                votes[1] += bv
        if odom.pose:
            line += f" | odom ({odom.pose[0]:+.2f},{odom.pose[1]:+.2f}) yaw {math.degrees(odom.pose[2]):+.0f}"
        print(line)
        time.sleep(0.5)
    if cam and lidar:
        fv, bv = votes
        print(f"\nlidar orientation: lidar matched the camera person {fv}x in front, {bv}x behind.")
        if fv + bv < 5:
            print("  not enough data (was somebody in front of the camera?)")
        elif fv > 3 * bv:
            print("  OK: lidar x points forward (default).")
        elif bv > 3 * fv:
            print("  FLIPPED: run with --yaw180.")
        else:
            print("  unclear; repeat with one person standing still 1.5 m in front.")



def stand_height(loco):
    """Current stand height from Unitree's loco service (GetStandHeight, api 7005), None if unknown."""
    try:
        from unitree_sdk2py.g1.loco.g1_loco_api import ROBOT_API_ID_LOCO_GET_STAND_HEIGHT
        code, data = loco._Call(ROBOT_API_ID_LOCO_GET_STAND_HEIGHT, "{}")
        return float(json.loads(data)["data"]) if code == 0 and data else None
    except Exception:  # noqa: BLE001
        return None


def squat_once(loco, lowstate, remote, odom, walk_fsm, stand_fsm, hold=1.0, settle=4.0, log=print):
    """One squat in Unitree's normal mode (no debug mode): stand height to the lowest the loco controller allows
    (LowStand), hold, back to the height it had. Running mode is left for walking mode (501) during the squat and
    restored after. Only from walking / running / locked standing, robot still. Sticks = stop (back up at once).
    Knee angles are logged so the depth is known. From locked standing (4) it goes to walking mode and stays there.
    Returns a short result string."""
    fsm0 = loco.GetFsmId()[1]
    if fsm0 not in walk_fsm and fsm0 != stand_fsm and fsm0 not in SWITCH_TO_RUN:   # 550: seen 2026-11-26 too
        return f"not in walking/standing mode (FSM {fsm0})"
    if odom.age() < 0.3 and (np.hypot(*odom.vel[:2]) > 0.05 or abs(odom.vel[2]) > 0.15):
        return "robot is moving"
    switched = False
    if fsm0 != 501:      # locked standing (4) answers the stand-height call with 7301 (2026-11-26): walking mode
        log(f"squat: FSM {fsm0} -> walking mode 501 for the squat")
        loco.StopMove()
        loco.SetFsmId(501)
        time.sleep(2.0)
        switched = fsm0 in walk_fsm            # from running mode: back to it afterwards; standing / 550: stay walking
        f = loco.GetFsmId()[1]
        if f != 501:
            return f"walking mode not reached (FSM {f})"
    h0 = stand_height(loco)

    def knees():
        q = lowstate.joints()
        return None if q is None else (math.degrees(q[3]), math.degrees(q[9]))

    def settle_wait(secs):
        t0, last, still_t, path = time.time(), knees(), time.time(), []
        while time.time() - t0 < secs:
            if remote is not None and remote.sticks_moved():
                return path, True
            time.sleep(0.1)
            k = knees()
            if k is None:
                continue
            path.append(max(k))
            if last is not None and max(abs(k[0] - last[0]), abs(k[1] - last[1])) > 0.5:
                still_t = time.time()
            last = k
            if time.time() - still_t > 0.6 and time.time() - t0 > 1.0:
                break
        return path, False

    k0 = knees()
    log(f"squat: down (stand height {h0}, knees {k0})")
    loco.StopMove()
    r = loco.LowStand()
    path, stopped = settle_wait(settle)
    kb = knees()
    if not stopped:
        t_h = time.time()
        while time.time() - t_h < hold and not (remote is not None and remote.sticks_moved()):
            time.sleep(0.05)
    log(f"squat: up (LowStand code {r}, knees at the bottom {kb}, deepest {max(path) if path else None:.0f} deg)"
        if path else f"squat: up (LowStand code {r}, no knee data)")
    loco.SetStandHeight(h0) if h0 is not None else loco.HighStand()
    settle_wait(settle)
    if switched:
        loco.SetFsmId(fsm0)
        time.sleep(1.5)
        log(f"squat: back to FSM {loco.GetFsmId()[1]}")
    k1 = knees()
    deep = (max(path) - max(k0)) if path and k0 else None
    return (f"done: knees {k0[0]:.0f}/{k0[1]:.0f} -> {kb[0]:.0f}/{kb[1]:.0f} -> {k1[0]:.0f}/{k1[1]:.0f} deg"
            f" ({'+%.0f deg' % deep if deep is not None else '?'})" + (" - stopped by the sticks" if stopped else "")) \
        if k0 and kb and k1 else "done (no knee data)"


FOLLOW_STOP = "/tmp/g1_follow_stop"


def stop_file_t():
    """when Kala last heard "stop" (hermes_brain._write_cmd): its own file, no later command can overwrite it"""
    try:
        return os.path.getmtime(FOLLOW_STOP)
    except OSError:
        return 0.0


def note_top_cam(ok, following=False):
    """/tmp/g1_topcam.json for tools/hermes/hermes_brain.py: does the top camera send pictures now"""
    try:
        with open("/tmp/g1_topcam.json.tmp", "w") as f:
            json.dump({"t": time.time(), "ok": bool(ok), "following": bool(following)}, f)
        os.replace("/tmp/g1_topcam.json.tmp", "/tmp/g1_topcam.json")
    except OSError:
        pass


def point_check(top_people, det, keys, now, pose, lidar_pts, voice):
    """--point-go: (goal world xy, pointing person world xy) when someone held a point at the floor, else None."""
    from cashier.point_go import goal_blocked, lift
    insta = top_people.cam_meta.get("insta")
    with top_people.lock:
        ppl, stamp, depth = list(top_people.people), top_people.stamp, top_people.depth
    if insta:                                    # Insta360: positions need the lidar (get), 3-D from rays
        ppl = top_people.get(lidar_pts)[0]
    if now - stamp > 0.3 or (depth is None and not insta) or pose is None:
        return None
    ppl = [p for p in ppl if p.get("kp") is not None]
    if insta:
        Ps = [lift(p["kp"], p["kc"], None, dict(top_people.cam_meta, xy=p["xy"], size=p.get("size")), None)
              for p in ppl]
    else:
        Ps = [lift(p["kp"], p["kc"], depth, top_people.cam_meta, top_people.mount) for p in ppl]
    xys = [np.asarray(p["xy"], float) for p in ppl]
    ks = keys(now, xys)
    hit = det.update(now, list(zip(ks, Ps, xys)))
    if hit is None:
        return None
    g, who = np.asarray(hit[1], float), xys[ks.index(hit[0])]
    if np.hypot(*g) < 0.5:               # at the robot itself: hands moving in a talk (2026-12-11, 3 times in 5 s)
        return None
    bad = goal_blocked(lidar_pts, g, who)
    print(f"\n>>> pointed at x={g[0]:.2f} y={g[1]:+.2f} by the person at x={who[0]:.2f} y={who[1]:+.2f}"
          + (f": NOT going ({bad})" if bad else ""))
    if bad:
        voice.say("blocked", force=True)
        return None
    return to_world(pose, g), to_world(pose, who)

# same list as tools/hermes/face_once.NOT_A_NAME: words a misheard sentence makes look like a name
NOT_A_NAME = {"შენ", "მე", "ის", "ეს", "ჩვენ", "თქვენ", "კი", "არა", "ჰო", "დიახ", "აქ", "იქ", "წინ", "უკან",
              "მარჯვნივ", "მარცხნივ", "მარჯვენა", "მარცხენა", "გამარჯობა", "სალამი", "რობი", "კალა", "ახლა", "აბა",
              "კარგი", "მადლობა", "ვინ", "რა", "marjuni", "marjvniv", "marcxniv", "you", "me", "robi", "kala"}


def driven_t():
    """When the robot web page last sent a command of its own (/tmp/g1_driven, tools/fullbody/teach_web.py): for 3 s
    after it this program sends no walking (2026-12-09: follow stays on while Hermes / the page drive the robot)."""
    try:
        return os.path.getmtime("/tmp/g1_driven")
    except OSError:
        return 0.0


def kala_talk_t():
    """When Kala last heard / greeted someone (/tmp/g1_kala_talk, written by Kala - tools/kala_patch.py)."""
    try:
        return os.path.getmtime("/tmp/g1_kala_talk")
    except OSError:
        return 0.0


def tp_n_now(top_people):
    try:
        return len(top_people.get()[0]) if top_people is not None else None
    except Exception:  # noqa: BLE001
        return None


CMD_FILE = "/tmp/g1_cmd.json"      # written by Kala (tools/kala_patch.py): {"cmd": come|stop|register, "name", "t"}


def read_cmd(seen):
    """Kala's newest robot command if it is newer than `seen` and at most 5 s old, else None."""
    try:
        if os.path.getmtime(CMD_FILE) <= seen:
            return None
        with open(CMD_FILE, encoding="utf-8") as f:
            c = json.load(f)
        t = float(c.get("t", 0))
        if t <= seen:
            return None
        if time.time() - t > 5.0:
            c["cmd"] = "old"
        return c
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--live", action="store_true", help="really send velocity commands (dead-man: hold space)")
    ap.add_argument("--check", action="store_true", help="sensor check only, never sends anything")
    ap.add_argument("--secs", type=float, default=30, help="--check duration")
    ap.add_argument("--avoid-profile", choices=("default", "keepup", "careful"), default="default",
                    help="keepup: keeps up better in sim (more walker contacts); careful: fewer walker contacts and "
                         "more clearance, keeps up worse - see robot_config")
    ap.add_argument("--vmax", type=float, default=0.7, help="forward speed cap, m/s")
    ap.add_argument("--wmax", type=float, default=1.5, help="turn rate cap actually sent, rad/s")
    ap.add_argument("--follow-dist", type=float, default=1.15,
                    help="m to the person's camera (torso) point at standstill; their body front is ~0.25 m nearer")
    ap.add_argument("--lag", type=float, default=0.4, help="robot's command-to-motion delay, s (measured 0.2-0.4)")
    ap.add_argument("--stop-time", type=float, default=0.6,
                    help="the hard minimum to the person grows by this many s x speed (delay + braking)")
    ap.add_argument("--search-w", type=float, default=0.65,
                    help="planned turn rate while searching, rad/s (below ~0.5 the robot does not turn in place in FSM 802)")
    ap.add_argument("--turn-comp", type=float, default=1.45,
                    help="send this x the planned turn rate: the robot achieves only ~68 %% of it (measured)")
    ap.add_argument("--person-min", type=float, default=0.45,
                    help="hard stop when the followed person's body is closer than this + lag x speed, m")
    ap.add_argument("--yaw180", action="store_true", help="lidar x points backwards (see --check)")
    ap.add_argument("--no-camera", action="store_true",
                    help="no camera at all: no people and NO OBSTACLES LOW IN FRONT (lidar is blind there)")
    ap.add_argument("--allow-blind-front", action="store_true", help="let --live run with --no-camera")
    ap.add_argument("--goal", metavar="X,Y", help="avoidance test: walk to this spot (m, robot frame at start) "
                    "instead of following a person (camera depth only, no person detection)")
    ap.add_argument("--head-cam", default="243222070967",
                    help="serial of the head RealSense (47 deg down); the top-of-head one is 243622072690")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "yolo11n-pose.pt"))
    ap.add_argument("--params", default=os.path.join(ROOT, "sim", "follow_params.json"))
    ap.add_argument("--hz", type=float, default=15.0, help="control loop rate")
    ap.add_argument("--time-gap", type=float, default=0.2,
                    help="follow distance grows by this many s x current speed (braking room when walking fast)")
    ap.add_argument("--acc", type=float, default=2.0, help="forward acceleration limit, m/s^2")
    ap.add_argument("--max-follow", type=float, default=1.35,
                    help="cap on the speed-dependent follow distance: further back, the 47-deg-down camera loses "
                         "the person (seen only ~40 %% of cycles at 1.0 m/s, median distance 1.55 m)")
    ap.add_argument("--no-voice", action="store_true", help="no spoken status messages")
    ap.add_argument("--lang", choices=("ka", "en"), default="ka", help="voice language (Georgian / English)")
    ap.add_argument("--no-record", action="store_true",
                    help="do not record training data (default: record every live follow session to --record-dir)")
    ap.add_argument("--record-dir", default=os.path.join(ROOT, "out", "recordings"))
    ap.add_argument("--rec-lidar", type=int, default=20000,
                    help="lidar points kept per recorded cycle (~+60 MB/min at 20000; 6000 before 2026-11-27)")
    ap.add_argument("--img-hz", type=float, default=10.0, help="recorded camera images per second")
    ap.add_argument("--no-gestures", action="store_true",
                    help="no arm movements while speaking (cashier/gestures.py; only when standing still)")
    ap.add_argument("--voice-cmd", action="store_true",
                    help="spoken commands while follow mode is on (Georgian / English): stay, stop, follow me, come "
                         "here, back up (cashier/voice_cmd.py, Whisper; NOT tested on the robot yet)")
    ap.add_argument("--mic", default="sd", help="microphone for --voice-cmd: sd (USB / default) or udp:<group>:<port>")
    ap.add_argument("--asr-model", default="small", help="Whisper model for --voice-cmd (small runs on the Jetson)")
    ap.add_argument("--top-follow", action="store_true",
                    help="also use the top-of-head camera to keep / re-find the person 2-5 m away (NOT tested on "
                         "the robot yet; needs config/top_camera.json; ~2x the GPU detection load)")
    ap.add_argument("--gesture-start", action="store_true",
                    help="opt-in: while idle, a person within 3 m holding one hand above the head for 1 s starts follow "
                         "mode on THEM (same checks as F1+A); both hands up for 1 s stops it (cashier/hand_raise.py; "
                         "needs --top-follow; NOT tested on the robot yet)")
    ap.add_argument("--point-go", action="store_true",
                    help="opt-in: while idle, a person pointing at the floor with a straight arm for 1.5 s sends the robot "
                         "there (same planner and hard front stop as --goal; stops within 0.25 m, turns back to them, "
                         "idle again; F1+A or the sticks stop it). cashier/point_go.py; needs --top-follow and --remote; "
                         "NOT tested on the robot yet")
    ap.add_argument("--faces", action="store_true",
                    help="NOT INCLUDED in this public repo (cashier/faces.py left out). Face recognition on the top camera + robot commands from Kala in "
                         "/tmp/g1_cmd.json: 'come' = walk to whoever called (the named / a registered / the closest "
                         "face looking at the robot) and wait 0.75 m in front of them, 'stop' = follow mode off, "
                         "'register NAME' = remember the biggest face in view (out/faces/NAME.npy). Needs --top-follow")
    ap.add_argument("--top-reid", default="osnet_x1_0",
                    help="learned re-ID for the top camera (models/reid/, cashier/reid.py); none = shirt colours")
    ap.add_argument("--gantry-filter", choices=("on", "off"), default="off",
                    help="drop obstacle points that move with the robot (pushed safety gantry posts) before planning (replay 2026-12-01: no gain, the posts did not block the path)")
    ap.add_argument("--top-hz", type=float, default=15.0,
                    help="top-camera person checks per second (2026-12-01: at 8/s, 55 of 68 losses in a 10-min run were "
                         "top-camera tracks, half while turning fast; with TensorRT a check costs ~8 ms CPU)")
    ap.add_argument("--top-cam", default="insta",
                    help="top-of-head camera: 'insta' = the Insta360 X4 360 camera (since 2026-12-09), or the serial "
                         "of the old top RealSense (243622072690), 'none' = not used")
    ap.add_argument("--record-always", action="store_true",
                    help="record the whole time (not only while following); images only while following, moving "
                         "or with a person in view; a new folder every --session-min and at every follow on/off")
    ap.add_argument("--session-min", type=float, default=10.0, help="minutes per recording folder")
    ap.add_argument("--voice-out", choices=("robot", "jbl"), default="robot",
                    help="robot = the G1's own speaker, jbl = Kala's USB speaker (paplay)")
    ap.add_argument("--remote", action="store_true",
                    help="no laptop: wait idle, the Unitree remote's TOGGLE combo starts/stops following, the "
                         "robot moves only while DEADMAN is held (implies --live; sticks moved = remote takes over)")
    ap.add_argument("--toggle", default="F1+A", help="remote combo that turns follow mode on/off (was SELECT+A until 2026-12-01)")
    ap.add_argument("--copy-arms", default="F1+Y",
                    help="remote combo: arms mirror the person in front (top camera, arms only, standing; \"none\" = off)")
    ap.add_argument("--gesture-rec", default="F1+B",
                    help="remote combo WHILE arm copying: start / stop recording the arm motion as a gesture "
                         "(gestures/rec_<time>.json; cashier/arm_gestures.py; \"none\" = off)")
    ap.add_argument("--gesture-play", default="none",
                    help="remote combo that replays --gesture-name while standing idle (e.g. F1+X; default off). The "
                         "file must have passed the body AND MuJoCo checks (python -m cashier.arm_gestures NAME on the PC)")
    ap.add_argument("--gesture-name", default="", help="gesture file to replay (gestures/<name>.json)")
    ap.add_argument("--view-port", type=int, default=8080, help="live camera view in a browser (0 = off)")
    ap.add_argument("--squat", default="none",
                    help="remote combo for one squat via stand height (OFF: this G1 ignores stand height, 2026-11-26; R1+SELECT+X is the trained squat, tools/real_squat/squat_floor.py --release --remote)")
    ap.add_argument("--deadman", default="none",
                    help="remote button to HOLD for the robot to move, e.g. R2 (default none: SELECT+A starts and "
                         "stops following; sticks or L2+B stop it too)")
    ap.add_argument("--run-fsm", type=int, default=0,
                    help="running-mode FSM id (the remote's R2+A); with --remote, SELECT+A switches walking -> "
                         "running before following. 0 = stay in walking mode")
    ap.add_argument("--no-auto-walk", action="store_true",
                    help="with --remote: do not switch standing (FSM 4) to walking mode on SELECT+A")
    ap.add_argument("--dry", action="store_true", help="with --remote: everything except sending motion")
    ap.add_argument("--free-camera", action="store_true",
                    help="switch off Unitree's video_hub_pc4 first (it grabs the D435 after every boot)")
    ap.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 = until q / Ctrl+C)")
    ap.add_argument("--log", default=os.path.join(ROOT, "out", "follow_logs"))
    a = ap.parse_args()
    if a.run_fsm:
        WALK_FSM.add(a.run_fsm)
    goal = np.array([float(v) for v in a.goal.split(",")]) if a.goal else None
    if a.remote:
        a.live = not a.dry
    if a.live and a.no_camera and not a.allow_blind_front:
        sys.exit("--live without the camera: the lidar cannot see low obstacles in front (chair hit 2026-11-25). "
                 "Add --allow-blind-front only if you really mean it.")
    if a.live and a.check:
        sys.exit("--live and --check together makes no sense")
    if a.live and not a.remote and not sys.stdin.isatty():
        sys.exit("--live needs a terminal for the dead-man key (ssh -t)")

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, a.iface)
    odom = Odom()
    # --no-voice silences the follow messages; arm copying still says when it starts / stops (2026-12-01 request)
    voice = Voice(enabled=not a.check, output=a.voice_out, lang=a.lang,
                  only={"arm_on", "arm_off", "here", "come_who", "face_saved", "face_fail", "not_walking", "cant_see",
                        "intro_hi", "intro_nice", "top_off", "follow_off"}
                  if a.no_voice else None)
    listener = None
    if a.voice_cmd and not a.check:
        try:
            from cashier.voice_cmd import Listener
            listener = Listener(source=a.mic, model=a.asr_model)
            _say = voice.say

            def say_and_mute(key, force=False):          # do not hear the robot's own voice as a command
                _say(key, force)
                listener.mute(3.0)
            voice.say = say_and_mute
            print(f"voice commands: on (mic {a.mic}, Whisper {a.asr_model})")
        except Exception as e:  # noqa: BLE001
            print(f"voice commands not available: {e}")
    voice_mode, voice_t = "follow", 0.0          # follow | hold | come | back
    remote = None
    if a.free_camera:
        from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient
        rsc = RobotStateClient()
        rsc.SetTimeout(5.0)
        rsc.Init()
        print("video_hub_pc4 off:", rsc.ServiceSwitch("video_hub_pc4", False))
        time.sleep(1.0)
    from cashier.remote import Remote
    lowstate = Remote()                      # remote buttons + motor angles (arm self-filter) from rt/lowstate
    gest = None
    if not a.no_gestures and not a.no_voice and not a.check and a.live:
        try:
            from cashier.gestures import Gestures
            gest = Gestures(lowstate.joints)
            gest.moving = True                   # until the loop has seen the robot standing still
            voice.on_speak = gest.talk
            print("talking gestures: on (arms move while it speaks, only when standing still)")
        except Exception as e:  # noqa: BLE001
            print(f"talking gestures not available: {e}")
    gest_state, gest_change = None, 0.0
    if a.remote:
        remote = lowstate
        toggle_keys = [k.strip() for k in a.toggle.split("+")]
        squat_keys = [k.strip() for k in a.squat.split("+")] if a.squat.lower() != "none" else []
        dead_key = None if a.deadman.lower() == "none" else a.deadman
    lidar = Mid360(yaw180=a.yaw180, max_points=20000)
    cam = None
    if not a.no_camera:
        from cashier.person_cam import PersonCam
        print("starting camera + YOLO ...")
        cam = PersonCam(model=a.model, detect=goal is None, serial=a.head_cam)
    topcam = insta = None
    no_insta = False                         # not plugged in at the start
    if a.top_cam.lower() == "insta" and not a.no_camera and not a.check:
        try:                                     # 2026-12-09: Insta360 X4 360 camera in place of the top RealSense
            from cashier.insta360 import EqView, InstaCam, find_device
            no_insta = find_device() is None
            insta = InstaCam()
            topcam = EqView(insta)                # live view / hands: the 360 picture, people's pixels match it
            print("top camera: Insta360 X4 (360 picture, distance from the lidar; mount config/insta_mount.json)")
        except Exception as e:  # noqa: BLE001
            print(f"Insta360 not available: {e}")
    elif a.top_cam.lower() != "none" and not a.no_camera and not a.check:
        try:
            from cashier.topcam import TopCam
            topcam = TopCam(serial=a.top_cam)
            print(f"top camera {a.top_cam}: pitch {math.degrees(topcam.pitch or 0):+.1f} deg, "
                  f"roll {math.degrees(topcam.roll or 0):+.1f} deg "
                  f"({'used for following far away' if a.top_follow else 'recorded, not used for following'})")
        except Exception as e:
            print(f"top camera {a.top_cam} not available: {e}")
    top_people = None
    if a.top_follow and topcam is not None:
        try:
            from cashier.top_people import TopPeople
            reid = None
            if a.top_reid != "none":
                try:
                    from cashier.reid import ReID
                    reid = ReID(a.top_reid)
                    if reid.device == "cpu":                 # ~3 s per frame on the CPU: not usable
                        print(f"re-ID {a.top_reid}: no CUDA, using shirt colours instead")
                        reid = None
                except Exception as e:  # noqa: BLE001
                    print(f"re-ID model {a.top_reid} not available ({e}); top camera uses shirt colours")
            if insta is not None:
                from cashier.insta_people import InstaPeople
                top_people = InstaPeople(insta, a.model, reid=reid, max_hz=a.top_hz)
            else:
                top_people = TopPeople(topcam, a.model, reid=reid, max_hz=a.top_hz)
            print("top camera people: on (keeps / re-finds the person 2-5 m away), "
                  + (f"look = {a.top_reid} re-ID ({reid.device})" if reid else "look = shirt colour"))
        except Exception as e:  # noqa: BLE001
            print(f"top camera people not available ({e}); following with the head camera only")
    view = None
    if a.view_port and not a.check:
        try:
            from cashier.live_view import LiveView
            view = LiveView(cam, topcam, port=a.view_port)
            if cam:
                cam.keep_frames = True
            print(f"live view: http://192.168.123.164:{a.view_port}/ (head + top camera, what the robot sees)")
        except Exception as e:  # noqa: BLE001
            print(f"live view not available ({e})")
    arm_copy, copy_keys, copy_was, mv_since = None, [k.strip() for k in a.copy_arms.split("+")], False, None
    copy_on, still_since = False, None           # F1+Y mode; pauses while the robot is driven, resumes when still
    hand_client = None                           # MediaPipe hands for the wrists (started with the first arm copy)
    if a.copy_arms.lower() == "none":
        copy_keys = []
    rec_keys = [k.strip() for k in a.gesture_rec.split("+")] if a.gesture_rec.lower() != "none" else []
    play_keys = [k.strip() for k in a.gesture_play.split("+")] if a.gesture_play.lower() != "none" else []
    rec_was = play_was = False
    t0 = time.time()                 # YOLO/CUDA start-up can starve the lidar thread for a moment
    while lidar.age() > 0.3 and time.time() - t0 < 3.0:
        time.sleep(0.1)
    if lidar.age() > 1:
        sys.exit("no lidar packets on 192.168.123.164:56301 (python3 tools/livox_host.py --set 192.168.123.164)")
    if cam:                          # YOLO's first frames on the GPU take ~5 s; do not start blind
        t0 = time.time()
        while cam.fps < 5 and time.time() - t0 < 20:
            time.sleep(0.2)
        print(f"camera ready ({cam.fps:.0f} fps)." + ("" if goal is not None else
              " Stand 0.8-3 m in front of the robot to be locked on."))
    if a.check:
        try:
            run_check(lidar, cam, odom, a.secs)
        finally:
            lidar.close()
            cam and cam.close()
        top_people is not None and top_people.close()
        topcam is not None and topcam.close()
        insta is not None and insta.close()
        return

    loco = None
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    loco = LocoClient()
    loco.SetTimeout(3.0)
    loco.Init()
    code, fsm = loco.GetFsmId()
    print(f"robot FSM id: {fsm} (code {code})")
    if a.live and not a.remote:
        if fsm not in WALK_FSM:
            sys.exit(f"robot is not in a walking state ({sorted(WALK_FSM)}); put it in walking mode with the remote")
        print(f"\nLIVE: vmax {a.vmax} m/s, wmax {a.wmax} rad/s. HOLD SPACE to move, release = stop, q = quit.")
        if input("Remote in hand, area clear? type yes: ").strip() != "yes":
            sys.exit("aborted")

    cfg = robot_config(a)
    goal_w = None
    if goal is not None:
        cfg.follow_dist = 0.0
        t0 = time.time()
        while odom.pose is None and time.time() - t0 < 2:
            time.sleep(0.05)
        if odom.pose is None:
            sys.exit("no odometry (rt/odommodestate): needed for --goal")
        goal_w = to_world(odom.pose, goal)
        print(f"goal: {goal[0]:.2f} m ahead, {goal[1]:+.2f} m left (world {goal_w[0]:+.2f}, {goal_w[1]:+.2f})")
    cfg.acc = a.acc
    base_follow = cfg.follow_dist
    fol = Follower(cfg)
    if top_people is not None and top_people.reid is not None:
        # learned re-ID thresholds (tools/replay_target.py --reid osnet_x1_0, both recorded days): on the person
        # 2026-11-25 93.0 -> 95.6 % (wrong 0.1 -> 0.2 %), 2026-11-26 68.2 -> 73.6 % (wrong 2.9 -> 1.2 %)
        # top_anywhere (2026-11-27): the tracked person not where expected, but a clear re-ID match (<= 0.45, 0.08 better
        # than anyone else) elsewhere -> them: 2026-11-25 95.6 -> 96.6 % (wrong 0.2 -> 0.2 %), 2026-11-26 73.6 -> 78.4 %
        # (wrong 1.2 -> 1.8 %). gallery (keep 30 views) was worse: drifted to the other person (wrong 19 %).
        # top_cont (2026-12-01): head camera lost them, < 1 s since the last sighting, exactly one top-camera person
        # within 0.5 m of where they should be and nobody else within 2.0 m -> them, if re-ID <= 0.65 (the dark-clothes
        # office of 2026-12-01: the followed person was right where expected (median 0.27 m) but re-ID 0.60 > 0.55,
        # strangers ~0.57 - position, not looks, decides there). Replay (tools/replay_target.py, both cameras):
        # 2026-11-25 right 96.6 -> 97.2 % (wrong 0.2 -> 0.2), 2026-11-26 78.4 -> 80.7 % (wrong 1.8 -> 1.8),
        # 2026-12-01 80.6 -> 88.5 % (wrong 3.3 -> 3.3), lost while alone 8.9 -> 2.8 %. With nobody else within 1.2 m
        # only (the old default) 2026-11-25 wrong rose 0.2 -> 1.3 %.
        target = Target(reid_thr=cam.reid_thr if cam else 0.5, top_metric="emb", top_thr=0.55, top_loose=0.55,
                        top_relock_thr=0.45, top_margin=0.08, top_anywhere=True, top_cont=0.65, top_cont_alone=2.0)
    else:
        target = Target(reid_thr=cam.reid_thr if cam else 0.5)
    if cam and cam.detect:
        print(f"person check: leg keypoints >= {cam.leg_min:.2f}, same-person appearance <= {cam.reid_thr:.2f} "
              f"({cam.reid_src})")
    dead = DeadMan() if (a.live and not a.remote) else None
    active = not a.remote                    # remote mode starts idle
    toggle_was = False
    raise_start = raise_stop = gest_keys = None
    if a.gesture_start:
        if top_people is None or not a.remote:
            print("--gesture-start needs --top-follow, the top camera and --remote: off")
        else:
            from cashier.hand_raise import PosKeys, RaiseHand
            raise_start = RaiseHand(max_dist=3.0)                     # the lock looks at most 3 m ahead
            raise_stop, gest_keys = RaiseHand(max_dist=3.0, want=("both",)), PosKeys()
            print("hand-raise start: on (one hand above the head 1 s = follow me, both hands = stop)")
    point_det = point_keys = pg = None              # --point-go: detector, stable keys, the running command
    if a.point_go:
        if top_people is None or not a.remote or goal is not None:
            print("--point-go needs --top-follow, the top camera and --remote (not --goal): off")
        else:
            from cashier.hand_raise import PosKeys
            from cashier.point_go import PointGo
            point_det, point_keys = PointGo(), PosKeys()
            print("point-to-go: on (point at the floor with a straight arm for 1.5 s = go there)")
    stop_seen = time.time()
    faces, cmd_seen = None, time.time()           # --faces: face recognition + Kala's commands (/tmp/g1_cmd.json)
    if a.faces:
        if top_people is None or not a.remote:
            print("--faces needs --top-follow, the top camera and --remote: off")
        else:
            try:
                from cashier.faces import FaceID
                faces = FaceID(top_people)
                print("faces: on (Kala: 'რობი, მოდი' / 'რობი, გაჩერდი' / 'რობი, დამიმახსოვრე, მე ვარ ...')")
            except Exception as e:  # noqa: BLE001
                print(f"faces not available: {e}")
    prev_state, prev_id = None, None
    last_person = None
    social_t, greeted, seen_name = {}, {}, {}       # hello / bye waves; greeting by name (last time, sightings)
    turning = False                                 # turning to face the person Kala talks with
    intro_n, intro_t, intro_until, intro_asked = 0, 0.0, -1e9, []   # getting to know a lone person

    def play_arm_gesture(kind):
        nonlocal arm_copy, mv_since
        from cashier import arm_gestures as AG
        qh = lowstate.joints()
        if qh is None:
            return False
        if arm_copy is None:
            from cashier.arm_copy import ArmCopy
            arm_copy = ArmCopy(lowstate.joints)
        arm_copy.moving, mv_since = False, None
        traj = {"handshake": AG.handshake, "highfive": AG.high_five, "wave": AG.wave,
                "hello": lambda q: AG.wave(q, waves=2), "bye": lambda q: AG.wave(q, waves=2)}[kind](qh)
        if arm_copy.play(traj):
            arm_copy.play_t0 = time.time() + 0.3             # starts at the current pose: no lead-in
            print(f"\n>>> {kind} ({len(traj) / AG.HZ:.1f} s)")
            return True
        return False

    def name_clip(name):
        return os.path.join(ROOT, "voice", "clips_ka", "names", f"{name}.wav")

    def make_name_clip(name):
        """'გამარჯობა, <name>!' made in the background with Kala's Gemini voice (tools/make_name_clip.py)."""
        if os.path.exists(name_clip(name)):
            return
        import subprocess
        subprocess.Popen(["/usr/bin/python3", os.path.join(ROOT, "tools", "make_name_clip.py"), name],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        print(f"\n>>> making the greeting for {name}")

    if faces is not None:
        for nm in faces.gallery:
            make_name_clip(nm)
    find_then, find_name = "come", None             # Kala "მიპოვე" / no face: what to do once someone is found
    if a.remote:
        hold = f"hold {a.deadman} to move" if dead_key else "follows as soon as it is on"
        print(f"\nREMOTE MODE: {a.toggle} = follow on/off ({hold}), sticks = take over, L2+B = damping. "
              f"vmax {a.vmax} m/s.")
    voice.say("ready", force=True)
    if goal is not None and a.live:
        voice.say("goal_go", force=True)

    record = a.live and not a.no_record and not a.check
    rec = {"r": None}
    rec_meta = {"args": vars(a), "follow_config": cfg.__dict__, "lidar": {"height_m": lidar.height,
                "yaw180": a.yaw180, "frame": "x fwd, y left, z up from floor, origin under the lidar"},
                "front_box": FRONT_BOX, "front_box_per_mps": FRONT_BOX_PER_MPS}

    def rec_start():
        if record and rec["r"] is None:
            from cashier.recorder import Recorder
            if cam:
                cam.keep_frames = True
            # max_lidar 20000 = everything the planner and the person check got (Mid360 max_points); the old 6000
            # subset made replays see 3x fewer points than the robot (2026-11-26: far-person checks failed in replay)
            rec["r"] = Recorder(a.record_dir, cam=cam, img_hz=a.img_hz, meta=rec_meta, max_lidar=a.rec_lidar,
                                extra_cams=({"insta": EqView(insta)} if insta is not None
                                            else {"top": topcam} if topcam is not None else None))
            rec["t0"] = time.time()
            print(f"\n>>> recording to {rec['r'].dir}")

    def rec_stop():
        if rec["r"] is not None:
            d, n, ni = rec["r"].close()
            rec["r"] = None
            if cam:
                cam.keep_frames = view is not None        # the live view needs head frames too
            print(f"\n>>> recording saved: {d} ({n} cycles, {ni} images)")

    if active or a.record_always:
        rec_start()
    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):   # SIGHUP = ssh link lost (cable unplugged)
        signal.signal(sig, lambda *_: stop.update(now=True))
    log, states, last_print, moving = [], [], 0.0, False
    search_t0 = None
    comove = None
    if a.gantry_filter == "on":
        from cashier.comoving import CoMovingFilter
        comove = CoMovingFilter()
    fsm_t, fsm_cur, stuck_since = 0.0, None, None
    squat_was, squat_th = False, None
    cam_note = [0.0, False, False]               # last /tmp/g1_topcam.json write, was the top camera fine then
    clear_t = [0.0]                       # last /tmp/g1_clearance.json write
    dt = 1.0 / a.hz
    t_next = t_start = time.time()
    try:
        while not stop["now"] and not (dead and dead.quit):
            if a.duration and time.time() - t_start > a.duration:
                break
            now = time.time()
            if remote is not None:
                tog = remote.held(*toggle_keys)
                raise_xy, come_next, find_start = None, None, False
                if raise_start is not None and top_people is not None and not copy_on:
                    # hand-raise start / both-hands stop (--gesture-start): same path as pressing the toggle
                    gp, gage = top_people.get()
                    if gage < 0.3:
                        gp = [p for p in gp if p.get("kp") is not None]
                        keys = gest_keys(now, [p["xy"] for p in gp])
                        ppl = [(k, p["kp"], p["kc"], float(np.hypot(*p["xy"]))) for k, p in zip(keys, gp)]
                        det = raise_stop if active else raise_start
                        k = det.update(now, ppl)
                        if k is not None:
                            raise_xy = gp[keys.index(k)]["xy"]
                            print(f"\n>>> hand {'raised' if not active else 'both up'} at x={raise_xy[0]:.2f} y={raise_xy[1]:.2f}: "
                                  f"follow mode {'ON' if not active else 'OFF'}")
                kc = read_cmd(cmd_seen) if faces is not None else None
                vstop = False
                if kc is not None:
                    cmd_seen = kc["t"]
                    print(f"\n>>> Kala: {kc['cmd']}" + (f" ({kc.get('name')})" if kc.get("name") else ""))
                    if kc["cmd"] == "register" and kc.get("name") and kc["name"].lower() in NOT_A_NAME:
                        print("\n>>> Kala: register (%s) ignored - not a name" % kc["name"])
                    elif kc["cmd"] == "register" and kc.get("name"):
                        faces.register(kc["name"])
                    elif kc["cmd"] == "stop":
                        vstop = active
                        if not active and pg is None:
                            print(">>> (not following)")
                    elif kc["cmd"] in ("handshake", "highfive", "wave", "hello", "bye"):
                        # arm gestures (cashier/arm_gestures: right arm only, checked on the G1 model; ArmCopy's
                        # safety: standing only, rate limit, arms back as soon as the robot moves). hello / bye come
                        # from Kala's greeting / goodbye by themselves: only standing idle, at most once a minute
                        auto = kc["cmd"] in ("hello", "bye")
                        spd_h = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 1.0
                        if auto and (active or now - social_t.get(kc["cmd"], 0.0) < 60.0 or spd_h > 0.1):
                            pass
                        elif not a.live or copy_on or (arm_copy is not None and arm_copy.active):
                            print(f">>> {kc['cmd']}: arms busy (arm copy / gesture) or not live")
                        elif active and voice_mode not in ("hold",) and spd_h > 0.1:
                            voice_mode = "hold"                   # stop first; say it again once it stands
                            print(f">>> {kc['cmd']}: stopping first - ask again")
                        else:
                            if active:
                                voice_mode = "hold"
                            social_t[kc["cmd"]] = now
                            play_arm_gesture(kc["cmd"])
                    elif kc["cmd"] in ("come", "follow", "find") and copy_on:
                        print(">>> arm copying is on: F1+Y first")
                    elif kc["cmd"] in ("come", "follow", "find"):
                        # come = walk up to whoever called and wait 0.75 m in front; follow = follow them;
                        # find = turn around until a face is seen, then come. Who called: the named / a registered /
                        # the biggest face looking at the robot; no face: the person followed now, else turn and look
                        then = "follow" if kc["cmd"] == "follow" else "come"
                        cxy, who = faces.caller(kc.get("name")) if kc["cmd"] != "find" or kc.get("name") else (None, None)
                        if kc["cmd"] == "find" and not kc.get("name"):
                            cxy, who = faces.caller(None)
                        if cxy is None and active and last_person is not None and kc["cmd"] != "find":
                            cxy, who = np.asarray(last_person, float), "the person followed now"
                        if cxy is not None and abs(math.atan2(cxy[1], cxy[0])) > 0.5:
                            # off to the side (the lock looks only 35 deg each way): turn to them first
                            print(f">>> {kc['cmd']}: {who} at x={cxy[0]:.2f} y={cxy[1]:.2f}, to the side - turning")
                            cxy = None
                        if cxy is None:
                            print(f">>> {kc['cmd']}: no face in front - turning to look")
                            find_then, find_name = then, kc.get("name")
                            if not active:
                                find_start = True                    # follow mode on, then turn and look (below)
                            else:
                                voice_mode, voice_t = "find", time.time()
                                target.id, target.world, target.app, target.prefer = None, None, None, None
                        else:
                            print(f">>> {kc['cmd']}: {who} at x={cxy[0]:.2f} y={cxy[1]:.2f}")
                            if not active:
                                raise_xy, come_next = cxy, then        # start follow mode on them (below)
                            else:
                                if last_person is None or np.hypot(*(np.asarray(last_person) - cxy)) > 0.8:
                                    target.id, target.world, target.app = None, None, None   # someone else called
                                    target.prefer = (np.asarray(cxy, float), now + 4.0)
                                voice_mode, voice_t = then, time.time()
                if faces is not None and faces.reg_done is not None:
                    if faces.reg_done[1] and now < intro_until + 20.0:
                        voice.say("intro_nice", force=True)        # answered the robot's own "რა გქვია?"
                    else:
                        voice.say("face_saved" if faces.reg_done[1] else "face_fail", force=True)
                    if faces.reg_done[1]:
                        greeted[faces.reg_done[0]] = now           # just met: no "hello <name>" right away
                        make_name_clip(faces.reg_done[0])
                    faces.reg_done = None
                if faces is not None and not copy_on and faces.stamp != getattr(faces, "seen_stamp", None):
                    # greeting by name: a registered face seen 3 times in a row within 3.5 m, at most every 15 min,
                    # not in the middle of a conversation with Kala; standing idle -> also a wave
                    faces.seen_stamp = faces.stamp
                    fl, fage = faces.get()
                    try:                    # who is here now, for Hermes (tools/hermes/g1_mcp.py who_is_here)
                        with open("/tmp/g1_people.json.tmp", "w") as fp_:
                            json.dump({"t": time.time(), "people_in_view": tp_n_now(top_people),
                                       "faces": [{"name": f["name"] or None, "sim": round(float(f["sim"]), 2),
                                                  "dist_m": (round(float(np.hypot(*f["xy"])), 1)
                                                             if f["xy"] is not None else None)}
                                                 for f in (fl if fage < 1.0 else [])]}, fp_)
                        os.replace("/tmp/g1_people.json.tmp", "/tmp/g1_people.json")
                    except (OSError, TypeError, ValueError):
                        pass
                    for f in (fl if fage < 1.0 else []):
                        nm = f["name"]
                        if not nm or f["size"] < 36 or f["xy"] is None or np.hypot(*f["xy"]) > 3.5:
                            continue
                        c = seen_name.get(nm, (0, 0.0))
                        seen_name[nm] = (c[0] + 1 if now - c[1] < 1.5 else 1, now)
                        if seen_name[nm][0] >= 3 and now - greeted.get(nm, -1e9) > 900 and \
                                os.path.exists(name_clip(nm)) and now - kala_talk_t() > 10.0:
                            greeted[nm] = now
                            print(f"\n>>> hello {nm} (face {f['sim']:.2f})")
                            try:            # Hermes (hermes_brain.Watcher) may add something it remembers
                                with open("/tmp/g1_seen.jsonl", "a") as fs_:
                                    fs_.write(json.dumps({"t": now, "name": nm}) + "\n")
                            except OSError:
                                pass
                            voice.say_wav(name_clip(nm))
                            spd_g2 = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 1.0
                            if a.live and not active and spd_g2 < 0.1 and not (arm_copy is not None and arm_copy.active):
                                social_t["hello"] = now
                                play_arm_gesture("hello")
                    # getting to know someone: ONE person in view, an unknown face looking at the robot within 2.5 m
                    # for ~2 s, robot idle, nobody talked to Kala for 30 s -> "გამარჯობა! მე რობი ვარ. შენ რა გქვია?"
                    # (+ a wave). Kala takes the next words as the name (no wake word needed) and the face is saved.
                    # At most every 2 min, never twice for the same face within 30 min.
                    tp_n = len(top_people.get()[0]) if top_people is not None else 0
                    unk = [f for f in (fl if fage < 1.0 else []) if not f["name"] and f["xy"] is not None
                           and f["size"] >= 40 and np.hypot(*f["xy"]) < 2.5]
                    lone = tp_n == 1 and len(unk) == 1 and len(fl) == 1
                    intro_n = intro_n + 1 if lone else 0
                    if intro_n >= 8 and not active and now - intro_t > 120.0 and now - kala_talk_t() > 30.0 \
                            and now - cmd_seen > 30.0 and faces.reg is None:
                        v = unk[0]["vec"]
                        intro_asked[:] = [(t, e) for t, e in intro_asked if now - t < 1800.0]
                        if all(float(e @ v) < 0.40 for _, e in intro_asked):
                            intro_t = intro_until = now
                            intro_asked.append((now, v))
                            print(f"\n>>> introducing myself to the person at x={unk[0]['xy'][0]:.2f} y={unk[0]['xy'][1]:.2f}")
                            voice.say("intro_hi", force=True)
                            try:
                                with open("/tmp/g1_intro", "w") as fi:      # Kala: the next words are the name
                                    fi.write(str(now + 2.5))
                            except OSError:
                                pass
                            spd_i = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 1.0
                            if a.live and spd_i < 0.1 and not (arm_copy is not None and arm_copy.active):
                                social_t["hello"] = now
                                play_arm_gesture("hello")
                        intro_n = 0
                st_t = stop_file_t()
                if st_t > stop_seen:
                    stop_seen = st_t
                    if active:
                        print("\n>>> stop heard")
                        vstop = True
                pgo = None
                if point_det is not None and not active and not copy_on:
                    pgo = point_check(top_people, point_det, point_keys, now, odom.pose, lidar.points(), voice)
                if (tog and not toggle_was) or raise_xy is not None or pgo is not None or vstop or find_start:  # rising edge (or gesture / Kala)
                    if not active:
                        fsm_now = loco.GetFsmId()[1] if a.live else 501
                        if fsm_now == STAND_FSM and a.live and not a.no_auto_walk:
                            # standing (locked) -> walking mode, like R1+X; never from damping / lying down
                            print(f"\n>>> FSM {fsm_now} (standing) -> walking mode")
                            loco.SetFsmId(501)
                            time.sleep(2.0)
                            fsm_now = loco.GetFsmId()[1]
                        if a.run_fsm and a.live and (fsm_now in WALK_FSM or fsm_now in SWITCH_TO_RUN) \
                                and fsm_now != a.run_fsm:
                            # walking -> running mode (the user's R2+A): smoother and faster gait on this robot
                            print(f"\n>>> FSM {fsm_now} (walking) -> running mode {a.run_fsm}")
                            loco.SetFsmId(a.run_fsm)
                            time.sleep(1.5)
                            got = loco.GetFsmId()[1]
                            if got != a.run_fsm:
                                print(f"\n>>> running mode not reached (FSM {got}); following in walking mode")
                            fsm_now = got
                        if fsm_now not in WALK_FSM:
                            print(f"\n>>> not in walking mode (FSM {fsm_now}); not starting")
                            voice.say("not_walking", force=True)
                        else:
                            active = True
                            target.id, target.world, target.app = None, None, None
                            target.prefer = (np.asarray(raise_xy, float), now + 4.0) if raise_xy is not None else None
                            fol.cmd[:] = 0.0
                            rec_stop()                       # new folder for each follow session
                            rec_start()
                            if pgo is not None:              # --point-go: walk to the floor point, not after a person
                                goal_w, pg = pgo[0], dict(by_w=pgo[1], t0=now, phase="go")
                                print("\n>>> POINT-TO-GO: going")
                                voice.say("goal_go", force=True)
                            else:
                                print("\n>>> FOLLOW MODE ON" + (f" ({come_next})" if come_next else "")
                                      + (" (find)" if find_start else ""))
                                voice.say("follow_on", force=True)
                                if come_next:
                                    voice_mode, voice_t = come_next, time.time()
                                elif find_start:
                                    voice_mode, voice_t = "find", time.time()
                    else:
                        active = False
                        voice_mode = "follow"
                        print("\n>>> FOLLOW MODE OFF")
                        rec_stop()
                        if a.record_always:
                            rec_start()
                        voice.say("follow_off", force=True)
                toggle_was = tog
                cp = remote.held(*copy_keys) if copy_keys else False
                if cp and not copy_was and a.live:
                    if copy_on:
                        copy_on = False
                        if arm_copy is not None and arm_copy.active:
                            arm_copy.stop()
                        print("\n>>> ARM COPY OFF (arms back to Unitree's controller)")
                        voice.say("arm_off", force=True)
                    elif active:
                        print(f"\n>>> arm copy: follow mode is on ({a.toggle.upper()} to turn it off first)")
                    elif top_people is None:
                        print("\n>>> arm copy needs the top camera (not available)")
                    else:
                        if arm_copy is None:
                            from cashier.arm_copy import ArmCopy
                            arm_copy = ArmCopy(lowstate.joints)
                        if hand_client is None and os.path.exists(os.path.expanduser("~/hands_venv/bin/python")):
                            try:                      # wrists: MediaPipe hands in their own environment
                                from cashier.hands import HandClient
                                hand_client = HandClient(topcam)
                                print("\n>>> wrists: MediaPipe hands on (tools/hand_server.py)")
                            except Exception as e:  # noqa: BLE001
                                print(f"\n>>> wrists: hands not available ({e})")
                        arm_copy.moving = False
                        copy_on, still_since = True, now
                        if arm_copy.start():
                            voice.say("arm_on", force=True)
                            print("\n>>> ARM COPY ON: the robot mirrors your arms (stand 1-3 m in front of it; "
                                  f"{a.copy_arms.upper()} again = off)")
                copy_was = cp
                # record a gesture while copying (F1+B), replay a checked one while idle (--gesture-play)
                rk = remote.held(*rec_keys) if rec_keys else False
                if rk and not rec_was and a.live and arm_copy is not None:
                    from cashier import arm_gestures as AG
                    if arm_copy.rec is None:
                        if copy_on and arm_copy.active and arm_copy.record_start():
                            print(f"\n>>> GESTURE RECORDING ({a.gesture_rec.upper()} again = stop)")
                    else:
                        gq = arm_copy.record_stop()
                        if gq is None:
                            print("\n>>> gesture too short, not saved")
                        else:
                            ok_b, why = AG.check_body(gq)
                            path = AG.save(f"rec_{time.strftime('%Y%m%d_%H%M%S')}", gq, {"body": ok_b, "mujoco": None})
                            print(f"\n>>> gesture saved: {path} ({len(gq) / AG.HZ:.1f} s; body check: {why}; "
                                  f"run the MuJoCo check on the PC before it may play)")
                rec_was = rk
                pk = remote.held(*play_keys) if play_keys else False
                if pk and not play_was and a.live:
                    from cashier import arm_gestures as AG
                    spd_p = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 1.0
                    if active or copy_on or (arm_copy is not None and arm_copy.active) or spd_p > 0.1:
                        print("\n>>> gesture: only while standing idle (follow and arm copy off)")
                    else:
                        try:
                            gq, chk = AG.load(a.gesture_name)
                        except Exception as e:  # noqa: BLE001
                            gq, chk = None, {}
                            print(f"\n>>> gesture {a.gesture_name!r} not loaded: {e}")
                        if gq is not None and not (chk.get("body") and chk.get("mujoco")):
                            print(f"\n>>> gesture {a.gesture_name!r} refused: not checked (body {chk.get('body')}, "
                                  f"MuJoCo {chk.get('mujoco')})")
                        elif gq is not None:
                            if arm_copy is None:
                                from cashier.arm_copy import ArmCopy
                                arm_copy = ArmCopy(lowstate.joints)
                            arm_copy.moving, mv_since = False, None
                            if arm_copy.play(gq):
                                print(f"\n>>> playing gesture {a.gesture_name} ({len(gq) / AG.HZ:.1f} s)")
                play_was = pk
                if active and copy_on:
                    copy_on = False                   # follow mode on: arm copying off, arms back first
                    if arm_copy is not None and arm_copy.active:
                        arm_copy.stop()
                sq = remote.held(*squat_keys) if squat_keys else False
                if sq and not squat_was and a.live and loco is not None:
                    if active:
                        print("\n>>> squat: follow mode is on (F1+A to turn it off first)")
                    elif squat_th is not None and squat_th.is_alive():
                        print("\n>>> squat: already squatting")
                    else:
                        def _sq():
                            print(f"\n>>> SQUAT ({a.squat.upper()}):", squat_once(loco, lowstate, remote, odom, WALK_FSM, STAND_FSM,
                                                                      log=lambda m: print("\n>>> " + m)))
                        squat_th = threading.Thread(target=_sq, daemon=True)
                        squat_th.start()
                squat_was = sq
            cfg.follow_dist = base_follow if goal is not None else \
                min(base_follow + a.time_gap * max(fol.cmd[0], 0.0), a.max_follow)
            if pg is not None and not active:              # F1+A, the sticks, a stall: point-to-go over
                pg, goal_w = None, None
                print("\n>>> point-to-go stopped")
            if pg is not None:
                cfg.follow_dist = 0.0
            if listener is not None:
                vc = listener.get()
                if vc is not None and active and goal is None:
                    c = vc["cmd"]
                    print(f"\n>>> voice: '{vc['text']}' ({vc['lang']}) -> {c}")
                    if c in ("STAY", "STOP"):
                        voice_mode = "hold"; voice.say("ok_stay", force=True)
                    elif c == "FOLLOW":
                        voice_mode = "follow"; voice.say("ok_follow", force=True)
                    elif c == "COME":
                        voice_mode = "come"; voice_t = time.time(); voice.say("ok_come", force=True)
                    elif c == "BACK":
                        voice_mode = "back"; voice_t = time.time(); voice.say("ok_back", force=True)
                if not active:
                    voice_mode = "follow"
            if not active:
                voice_mode = "follow"                # sticks / stall / F1+A ended the follow: forget come / hold
            if voice_mode == "come":
                cfg.follow_dist = 0.75               # walk up to the person, then wait there
            pts = lidar.points()
            people, cam_age = cam.get() if cam else ([], 0.0)
            if cam:
                cobs, cobs_age = cam.obstacles()
                cam_age = max(cam_age, cobs_age) if goal is None else cobs_age
                if cobs_age < 0.3 and len(cobs):
                    pts = np.vstack([pts, cobs])
            # the robot's own forearms/hands (they swing into the front box in running mode, 2026-11-25)
            motor_q = lowstate.joints()
            if motor_q is not None and len(pts):
                pts = pts[arms_mask(pts, motor_q)]
            pose = odom.pose
            if insta is not None and top_people is not None:
                top_people.lidar_pts = pts           # distance to faces whose feet are not in the picture
                top_people.remember(now, pose, pts)
            if a.top_cam.lower() != "none" and (now - cam_note[0] > 1.0 or cam_note[2] != active):
                cam_note[2] = active
                cam_note[0] = now                    # for the voice side: is the top camera giving pictures?
                top_ok = top_people is not None and now - top_people.stamp < 4.0
                note_top_cam(top_ok, active)
                if cam_note[1] and not top_ok and active:
                    print("\n>>> the top camera stopped sending pictures")
                    voice.say("top_off", force=True)
                cam_note[1] = top_ok
                if insta is None and no_insta and not active and a.remote and now - t_start > 5.0 and now - driven_t() > 3.0:
                    from cashier.insta360 import find_device
                    if find_device() is not None:    # plugged in after the start: follow_autostart.sh starts us again
                        print("\n>>> the Insta360 is here now: starting again with it")
                        break
            top_ppl = None
            if goal_w is not None:
                person = Follower._to_robot(pose, goal_w)[0] if pose is not None else None
                if pg is not None:
                    if pg["phase"] == "go" and person is not None and np.hypot(*person) < 0.25:
                        print("\n>>> point-to-go: there")
                        voice.say("goal_done", force=True)
                        pg.update(phase="turn", t_turn=now)
                    elif pg["phase"] == "go" and now - pg["t0"] > 30.0:
                        print("\n>>> point-to-go: not there after 30 s, stopping")
                        pg.update(phase="turn", t_turn=now)
                elif person is not None and np.hypot(*person) < 0.25:
                    print("\ngoal reached.")
                    voice.say("goal_done", force=True)
                    time.sleep(1.5)
                    break
            else:
                if top_people is not None:
                    if insta is not None:            # kept up to 0.8 s, moved by the odometry
                        top_ppl, top_age = top_people.people_now(now, pose)
                    else:
                        top_ppl, top_age = top_people.get(pts)
                        top_ppl = top_ppl if top_age < 0.3 else []
                    top_ppl = top_ppl if active else []
                person = target.update(people if (cam_age < 0.3 and active) else [], pose, now, pts,
                                       top=top_ppl) if cam else None
                for ev in target.events:              # "locked" / "refound"
                    voice.say(ev, force=True)
                target.events.clear()
                prev_id = target.id
                last_person = person
            # 2026-12-01: in 65 % of the corridor stops the "obstacle" was the shiny floor at 8-9 cm (head-camera floor fit
            # a few cm off). Replay of the 7 runs: plan with points >= 12 cm -> walking when it should 60.1 -> 68.9 %,
            # blocked 4.1 -> 1.0 % (15 cm: 69.1 %). The hard front stop (FRONT_BOX, from 10 cm) still sees everything.
            plan_pts = pts[pts[:, 2] >= PLAN_Z_MIN]
            if comove is not None and pose is not None:
                # the pushed safety gantry's side posts move WITH the robot: never plan around them (cashier/comoving.py);
                # the hard front stop below still uses all points
                plan_pts = plan_pts[comove.update(plan_pts, pose, now)]
            if person is not None and goal_w is None:
                # the camera's torso point sits ~0.25 m behind the body surface the lidar sees: without this the
                # person's own edges blocked the corridor to them ("avoiding" 54 % of the second follow run)
                # 0.9 m: their swinging arms/legs (~0.7 m from the torso point) were taken for someone passing by
                plan_pts = plan_pts[np.hypot(plan_pts[:, 0] - person[0], plan_pts[:, 1] - person[1]) > 0.9]
            v_now = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else max(fol.cmd[0], 0.0)
            plan_person = person
            if person is not None and goal_w is None and a.lag > 0:
                # the robot moves ~0.4 s after a command (measured): plan as if the person were already where
                # they will be relative to us then, so braking starts in time
                r_p = float(np.hypot(*person))
                plan_person = person * max(r_p - v_now * a.lag, 0.05) / max(r_p, 1e-6)
            cmd, state = fol.step(plan_pts, plan_person, now, dt, pose=pose)
            cmd = np.array(cmd, float)
            if pg is not None and pg["phase"] == "turn":
                # at the spot: turn in place to face the person who pointed, then idle again
                b = Follower._to_robot(pose, pg["by_w"])[0] if pose is not None else np.array([1.0, 0.0])
                ang = math.atan2(b[1], b[0])
                cmd[:] = [0.0, 0.0, float(np.clip(1.5 * ang, -cfg.w_max, cfg.w_max))]
                fol.cmd[:] = cmd
                state = "point-to-go: turning back"
                if abs(ang) < 0.2 or now - pg["t_turn"] > 5.0:
                    print("\n>>> point-to-go done: idle")
                    active, pg, goal_w = False, None, None
                    cmd[:] = 0.0; fol.cmd[:] = 0.0
                    rec_stop()
                    if a.record_always:
                        rec_start()
            if state == "searching":              # turning in place forever (33 s by a wall in run 1) is not useful
                search_t0 = search_t0 if search_t0 is not None else now
                if now - search_t0 > 10.0:
                    cmd[:], state = 0.0, "lost (holding)"
                    fol.cmd[:] = 0.0
            else:
                search_t0 = None
            # spoken commands (--voice-cmd); the safety checks below still apply on top
            if voice_mode == "hold":
                cmd[:] = 0.0; fol.cmd[:] = 0.0; state = "voice: staying"
            elif voice_mode == "find":
                fxy, fwho = faces.caller(find_name) if faces is not None else (None, None)
                if fxy is not None and abs(math.atan2(fxy[1], fxy[0])) > 0.4:
                    cmd[:] = [0.0, 0.0, 0.5 * np.sign(fxy[1])]; fol.cmd[:] = 0.0   # seen: turn to face them
                elif fxy is not None:
                    print(f"\n>>> found {fwho} at x={fxy[0]:.2f} y={fxy[1]:.2f}: {find_then}")
                    target.id, target.world, target.app = None, None, None
                    target.prefer = (np.asarray(fxy, float), now + 4.0)
                    voice_mode, voice_t = find_then, time.time()
                    cmd[:] = 0.0; fol.cmd[:] = 0.0
                elif time.time() - voice_t > 16.0:              # ~1.5 turns: nobody
                    print("\n>>> find: nobody seen - waiting")
                    voice_mode = "hold"; voice.say("cant_see", force=True)
                    cmd[:] = 0.0; fol.cmd[:] = 0.0
                else:
                    cmd[:] = [0.0, 0.0, 0.6]; fol.cmd[:] = 0.0   # turn left on the spot, the top camera looks for faces
                state = "voice: looking for you"
            elif voice_mode == "come":
                if person is not None and np.hypot(*person) < 0.9:
                    voice_mode = "hold"; voice.say("here", force=True)
                elif time.time() - voice_t > 15.0 or person is None and time.time() - voice_t > 3.0:
                    voice_mode = "hold"                  # could not reach / see the person: wait
                state += " (voice: coming)"
            elif voice_mode == "back":
                back_clear = sectors(pts)[2] > 0.9   # nothing within 0.9 m behind (lidar)
                if time.time() - voice_t < 3.0 and back_clear:
                    cmd[:] = [-0.15, 0.0, 0.0]; fol.cmd[:] = 0.0; state = "voice: backing up"
                else:
                    voice_mode = "hold"
                    if not back_clear:
                        voice.say("blocked", force=True)
            why = []
            if lidar.age() > 0.3:
                why.append("lidar stale")
            if cam and cam_age > 0.3:
                why.append("camera stale")
            if odom.age() > 0.3:
                why.append("odom stale")
            # box size from the commanded AND the measured speed: the robot keeps moving ~0.4 s after a stop command
            nb = front_count(pts, person if goal_w is None else None, max(fol.cmd[0], v_now), v_now, a)
            if nb >= 5:
                why.append(f"front box {nb}")
            if why:
                cmd[0], cmd[1] = min(cmd[0], 0.0), 0.0
                # 2026-11-26 21:18: a hard stop zeroed only the SENT speed; the planner kept 0.59 m/s and sent it again
                # the moment the box cleared (robot still rolling at 0.62, then 0.20 m from the obstacle). Ramp up from 0.
                fol.cmd[0], fol.cmd[1] = min(fol.cmd[0], 0.0), 0.0
                if any("stale" in w for w in why):
                    cmd[:] = 0.0
            cmd[1] = np.clip(cmd[1], -0.1, 0.1)
            if remote is not None:
                if active and remote.sticks_moved():          # operator took over: follow mode off
                    active = False
                    print("\n>>> sticks moved: FOLLOW MODE OFF (press F1+A to follow again)")
                    rec_stop()
                    voice.say("follow_off", force=True)
                go = active and (dead_key is None or remote.held(dead_key))
            else:
                go = dead.held() if dead else True
            if a.live and loco is not None and now - fsm_t > 1.0:     # mode, once a second (logged)
                try:
                    fsm_cur = loco.GetFsmId()[1]
                    if active and a.run_fsm and fsm_cur in SWITCH_TO_RUN:
                        # the robot dropped from running (802) to 550 by itself during following and then ignored
                        # speed commands (2026-11-25 22:11): put it back into running mode
                        print(f"\n>>> FSM {fsm_cur} while following -> running mode {a.run_fsm}")
                        loco.SetFsmId(a.run_fsm)
                except Exception:
                    pass
                fsm_t = now
            if a.live and go and cmd[0] > 0.3 and v_now < 0.05:        # sent speed (not held by a stop)
                stuck_since = stuck_since if stuck_since is not None else now
                if now - stuck_since > 1.5:              # told to walk, odometry says it is not moving
                    print(f"\n>>> commanded {cmd[0]:.2f} m/s but not moving for 1.5 s (FSM {fsm_cur}); "
                          "follow mode off - check the robot's mode (R2+A = running)")
                    voice.say("not_walking", force=True)
                    if remote is not None:
                        active = False
                        rec_stop()
                    go = False
                    stuck_since = None
            else:
                stuck_since = None
            # turn to face the person Kala is talking with (follow off, standing in walking / running mode, arms free,
            # no stick input): a face within 3 m more than 20 deg to the side -> turn on the spot (<= 0.5 rad/s)
            # until it is within 7 deg
            turn_w = 0.0
            if faces is not None and a.live and not active and not copy_on and now - kala_talk_t() < 12.0 \
                    and (fsm_cur in WALK_FSM or fsm_cur == a.run_fsm) and pg is None \
                    and not (arm_copy is not None and arm_copy.active) \
                    and not (remote is not None and remote.sticks_moved()) and now - driven_t() > 3.0:
                txy, _tw = faces.caller(None)
                if txy is not None and np.hypot(*txy) < 3.0:
                    ang = math.atan2(txy[1], txy[0])
                    if abs(ang) > (0.12 if turning else 0.35):
                        turn_w = float(np.clip(1.2 * ang, -0.5, 0.5))
                        turn_w = math.copysign(max(abs(turn_w), 0.25), turn_w)
            if turn_w and not turning:
                print("\n>>> turning to face the person talking")
            turning = bool(turn_w)
            if a.live:
                if not go and (now - driven_t() < 3.0):
                    moving = False                    # someone else drives the robot: send nothing, not even a stop
                elif not go and turn_w:
                    loco.SetVelocity(0.0, 0.0, turn_w, 0.4)
                    moving = True
                elif go:
                    # the robot turns only ~68 % of the commanded rate (measured 65-71 %, 0.14 s delay): send more
                    w_send = float(np.clip(cmd[2] * a.turn_comp, -a.wmax, a.wmax))
                    loco.SetVelocity(float(cmd[0]), float(cmd[1]), w_send, 0.4)
                    moving = True
                else:
                    fol.cmd[:] = 0.0                  # ramp up again from 0 on the next press
                    if moving:
                        loco.StopMove()
                        moving = False
            if gest is not None:
                # arms swing for balance when walking / running: talking gestures only while standing still, and
                # not right after follow mode or the robot's mode changed (FSM switches)
                gs = (active, fsm_cur)
                if gs != gest_state:
                    gest_state, gest_change = gs, now
                spd_g = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 1.0
                wz_g = abs(float(odom.vel[2])) if odom.age() < 0.3 else 1.0
                gest.moving = bool(now - gest_change < 2.5 or fsm_cur not in WALK_FSM or spd_g > 0.08 or wz_g > 0.2
                                   or (go and (abs(cmd[0]) > 0.03 or abs(cmd[1]) > 0.03 or abs(cmd[2]) > 0.1))
                                   or (remote is not None and remote.sticks_moved()))
            if active and go:
                vk = voice_for_state(state + (" | front box" if nb >= 5 else ""), prev_state)
                if nb >= 5 and vk is None and fol.cmd[0] > 0.1:
                    vk = "slowing"
                if vk and not (goal is not None and vk in ("cant_see", "lost", "holding", "refound", "close")):
                    voice.say(vk)
            prev_state = state
            if copy_on and arm_copy is not None and not arm_copy.active:
                # paused (the robot was driven): resume once it has stood still for 1.5 s
                spd_r = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 1.0
                still = spd_r < 0.25 and not (remote is not None and remote.sticks_moved())
                still_since = (still_since or now) if still else None
                if still_since is not None and now - still_since > 1.5:
                    arm_copy.moving, mv_since = False, None
                    if arm_copy.start():
                        print("\n>>> ARM COPY resumed (robot still again)")
            copying = arm_copy is not None and arm_copy.active
            if top_people is not None:
                top_people.skip_reid = copying               # re-ID only matters for following
            if hand_client is not None and not copying:
                hand_client.set_wrists([])                    # hand model idle (it used a whole core after copying)
            if copying and now - getattr(arm_copy, "rate_t", 0.0) > 10.0:
                arm_copy.rate_t = now
                print(f"\n>>> arm copy: top camera {top_people.fps:.1f} people checks/s"
                      + (f", hands {hand_client.fps:.1f}/s" if hand_client is not None else ""))
            if arm_copy is not None and arm_copy.active:
                spd_a = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 1.0
                wz_a = abs(float(odom.vel[2])) if odom.age() < 0.3 else 1.0
                # 2026-12-01 test: standing in running mode (802) the odometry jumps to ~0.1 m/s for single cycles every
                # few seconds (balance steps) and that alone switched arm copying off within seconds. Walking = moving
                # for 0.5 s on end, or clearly fast, or the sticks.
                # second test: with the arms moving, the balance controller twisted / stepped in place (0.4-0.8 rad/s,
                # up to 0.17 m/s) and that counted as walking. No velocity is commanded in this mode, so: walking =
                # the sticks, or really walking (> 0.25 m/s for 1 s); the balance twisting is ignored.
                mv_now = spd_a > 0.25
                mv_since = (mv_since or now) if mv_now else None
                arm_copy.moving = bool((mv_since is not None and now - mv_since > 1.0)
                                       or (remote is not None and remote.sticks_moved()))
                tp_all, tp_age = top_people.get() if top_people is not None else ([], 9.0)
                fresh_top = top_people is not None and top_people.stamp != getattr(arm_copy, "last_stamp", None)
                arm_copy.last_stamp = top_people.stamp if top_people is not None else None
                # solve only for a NEW top-camera picture (it was solved every 67 ms cycle, ~40 ms each, for nothing)
                cand = [p for p in tp_all if p.get("kp") is not None] if (tp_age < 0.4 and fresh_top) else []
                if arm_copy.play_q is not None:
                    cand = []                         # replaying a gesture: the camera is not used
                if cand:                              # the biggest (nearest) person in the top camera
                    big = max(cand, key=lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]))
                    hands = None
                    if hand_client is not None and hand_client.alive():
                        kpb, kcb = big["kp"], big["kc"]
                        hand_client.set_wrists([(t, kpb[w], kpb[e]) for t, w, e in (("L", 9, 7), ("R", 10, 8))
                                                if kcb[w] > 0.4 and kcb[e] > 0.4])
                        hl, h_age = hand_client.get()
                        hands = hl if h_age < 0.4 else None
                    arm_copy.update(big, top_people.depth, top_people.cam_meta, hands)
                try:
                    with open("/tmp/g1_arms_busy", "w") as fb:      # tools/talk_gestures.py: hands are taken
                        fb.write(str(now))
                except OSError:
                    pass
            if view is not None and view.viewers:
                pd = f"you {np.hypot(*person):.1f} m {np.degrees(np.arctan2(person[1], person[0])):+.0f} deg ({target.src})" \
                    if person is not None else "you: not seen"
                mode = "ARM COPY" if (arm_copy is not None and arm_copy.active) else ("FOLLOW" if active else "idle")
                arms_txt = ""
                if arm_copy is not None and arm_copy.active:
                    arms_txt = "  ".join(f"{k}: pitch {np.degrees(v[0]):+.0f} out {np.degrees(v[1]):.0f} elbow {np.degrees(v[2]):.0f}"
                                         for k, v in sorted(arm_copy.last_angles.items()))
                view.set(status=f"{mode} | {state} | {pd} | speed {odom.vel[0]:+.2f} m/s",
                         head_people=people, top_people=(top_people.get()[0] if top_people is not None else []),
                         target_id=target.id, arms=arms_txt)
            f, l, b, r = sectors(pts)
            if now - clear_t[0] > 0.2 and lidar.age() < 0.5:     # for hermes_brain's robot_quick moves (2026-12-09)
                clear_t[0] = now
                try:
                    with open("/tmp/g1_clearance.json.tmp", "w") as fp_:
                        json.dump({"t": time.time(), "front": round(float(min(f, 99.0)), 2),
                                   "left": round(float(min(l, 99.0)), 2), "back": round(float(min(b, 99.0)), 2),
                                   "right": round(float(min(r, 99.0)), 2)}, fp_)
                    os.replace("/tmp/g1_clearance.json.tmp", "/tmp/g1_clearance.json")
                except (OSError, TypeError, ValueError):
                    pass
            log.append((now, *cmd, person[0] if person is not None else np.nan,
                        person[1] if person is not None else np.nan, f, l, b, r, nb, int(go)))
            if a.record_always and rec["r"] is not None and time.time() - rec.get("t0", time.time()) > 60 * a.session_min:
                rec_stop()
                rec_start()
            if rec["r"] is None and a.record_always and record:
                rec_start()
            if rec["r"] is not None:
                spd = float(np.hypot(*odom.vel[:2])) if odom.age() < 0.3 else 0.0
                rec["r"].images_on = bool(active or spd > 0.05 or people or not a.record_always)
                keys, sticks, _ = remote.state() if remote is not None else (set(), (0, 0, 0, 0), 0)
                rec["r"].cycle({
                    "t": now, "pose": pose, "odom_vel": odom.vel, "cmd": cmd, "sent": bool(a.live and go),
                    "planned": fol.cmd, "state": state, "why": why, "active": active, "go": bool(go),
                    "person": person, "person_src": target.src, "person_id": target.id,
                    "people": [{"id": tid, "xy": xy, "box": box, "conf": cf} for tid, xy, box, cf, _ in people],
                    "target_app_dist": [round(hist_distance(h, target.app), 3) if target.app is not None else None
                                        for _, _, _, _, h in people],
                    "follow_dist": cfg.follow_dist, "near": sectors(pts), "front_box": nb,
                    "remote_keys": keys, "sticks": sticks, "cam_age": cam_age, "lidar_age": lidar.age(),
                    "arm_q": motor_q[15:29] if motor_q is not None else None, "fsm": fsm_cur,
                    "speed": v_now,
                    "top_people": [{"xy": t["xy"], "conf": t["conf"]} for t in (top_ppl or [])],
                    # arm copying (F1+Y): mode, the angles it wants (robot side -> pitch, roll out, elbow), the
                    # filtered joint targets; the joints actually reached are in arm_q
                    "arm_copy": {"on": copy_on, "active": bool(arm_copy is not None and arm_copy.active),
                                 "angles": {k: list(v) for k, v in arm_copy.last_angles.items()},
                                 "goal": {str(j): v for j, v in arm_copy.goal.items()}}
                    if arm_copy is not None else None}, pts)
            mi = getattr(fol, "moving_info", (0, 0.0, 0.0))
            states.append(state + (" | " + " ".join(why) if why else "")
                          + (f" | moving {mi[0]} pts at ({mi[1]:+.2f},{mi[2]:+.2f})" if mi[0] else ""))
            if now - last_print > 0.5:
                last_print = now
                ps = (f"({person[0]:.2f},{person[1]:+.2f}) {target.src[:3]}" if person is not None
                      else "   --         ")
                sent = ("SENT" if go else ("held:no" if active else "idle")) if a.live else \
                    ("dry:" + ("would send" if go else ("held:no" if active else "idle")) if remote else "dry-run")
                print(f"\r{state:22s} person {ps} | front {f:4.2f} L {l:4.2f} R {r:4.2f} m | "
                      f"vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} wz {cmd[2]:+.2f} [{sent}] {' '.join(why):24s}",
                      end="", flush=True)
            t_next += dt
            time.sleep(max(0.0, t_next - time.time()))
    finally:
        if arm_copy is not None and arm_copy.active:      # never leave the arms overridden
            arm_copy.stop()
            t_ac = time.time()
            while arm_copy.active and time.time() - t_ac < 4.0:
                time.sleep(0.05)
        if a.live and loco:
            for _ in range(3):
                loco.StopMove()
                time.sleep(0.05)
        dead and dead.restore()
        rec_stop()
        print("\nstopped.")
        lidar.close()
        cam and cam.close()
        if log:
            os.makedirs(a.log, exist_ok=True)
            fn = os.path.join(a.log, time.strftime("follow_%Y%m%d_%H%M%S.npz"))
            np.savez(fn, data=np.array(log), state=np.array(states), args=json.dumps(vars(a)),
                     columns="t vx vy wz person_x person_y near_front near_left near_back near_right front_box deadman")
            print("log:", fn)


if __name__ == "__main__":
    main()
