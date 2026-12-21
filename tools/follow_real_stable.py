#!/usr/bin/env python3
"""Human following on the REAL G1 - STABLE version (what the robot runs since 2026-11-25 23:09).

Based on 17e6d9b (fewest losses in the live runs: 4-5 per minute) + head-camera serial pin + top-camera
recording and --record-always. Deploy: copy it to ~/g1-cashier/tools/follow_real.py on the robot.
tools/follow_real.py is the newer development version (arm filter, turn compensation, furniture rule ...).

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
import termios
import threading
import time
import tty

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cashier.follow import FollowConfig, Follower  # noqa: E402
from cashier.mid360 import Mid360  # noqa: E402
from cashier.voice import Voice, voice_for_state  # noqa: E402
from cashier.appearance import hist_distance  # noqa: E402

WALK_FSM = {500, 501, 801}          # G1 locomotion states that accept velocity commands (+ --run-fsm)
STAND_FSM = 4                       # locked standing (L2+Up); --remote switches it to walking (501) on SELECT+A
FRONT_BOX = (0.20, 0.55, 0.35, 0.10, 1.60)   # x0, x1 (at standstill), |y|, z0, z1
FRONT_BOX_PER_MPS = 0.5                       # x1 grows by this many m per m/s of forward speed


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


def to_world(pose, xy):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * xy[0] - s * xy[1], y + s * xy[0] + c * xy[1]])


class Target:
    """Who to follow. The camera picks and re-confirms the person; between camera sightings the lidar keeps
    tracking the same body (the head camera looks 47 deg down and loses people beyond ~1.8 m)."""

    def __init__(self, lidar_secs=15.0, reid_thr=0.5, app_keep=30.0, reid_loose=0.75, lidar_gap=1.5):
        self.id, self.world, self.seen, self.cam_seen, self.src = None, None, -1e9, -1e9, ""
        self.lidar_secs = lidar_secs          # max time on lidar alone before giving up
        self.reid_thr = reid_thr              # appearance distance that still counts as the same person (trained)
        self.reid_loose = max(reid_loose, reid_thr)   # with only one person in view: reject only clear mismatches
        self.lidar_gap = lidar_gap            # s without any fix before the lidar track is given up
        self.app = None                       # appearance (legs/shoes colour histogram) of the followed person
        self.app_keep = app_keep              # s to keep waiting for the same-looking person after losing them
        self.events = []                      # "locked" / "refound" for the voice

    @staticmethod
    def lidar_find(pts, guess):
        """Person-like lidar cluster near guess (robot frame): mean-shift, then check it stands alone and is tall."""
        o = pts[(pts[:, 2] > 0.3) & (pts[:, 2] < 1.8)]
        c = np.asarray(guess, float)
        for _ in range(3):
            m = np.hypot(*(o[:, :2] - c).T) < 0.4
            if m.sum() < 15:
                return None
            c = np.median(o[m, :2], axis=0)
        d = np.hypot(*(o[:, :2] - c).T)
        inner, ring = int((d < 0.4).sum()), int(((d > 0.5) & (d < 0.8)).sum())
        if inner < 15 or ring > 1.0 * inner or o[d < 0.4, 2].max() < 0.9:     # 0.5 lost people next to walls
            return None                       # part of a wall / big object, or too low to be a person
        return c

    def update(self, people, pose, now, pts):
        """people: [(id, xy, box, conf, appearance hist)] from cashier/person_cam.py."""
        xy = None
        thr = self.reid_thr
        if self.id is not None and now - self.seen > 6.0:     # lost: wait for THIS person (by appearance) ...
            print(f"\n>>> lost person id {self.id}; waiting for them to come back in front of the robot")
            self.id, self.world = None, None
        if self.app is not None and now - self.seen > self.app_keep:   # ... for app_keep s, then anyone
            print("\n>>> forgot the person's appearance; will lock on whoever stands in front")
            self.app = None
        if self.id is None:                               # lock: someone standing in front
            lim = self.reid_loose if len(people) <= 1 else thr
            cand = [(np.hypot(*p), tid, p, h) for tid, p, _, _, h in people
                    if 0.6 < np.hypot(*p) < 3.0 and abs(math.atan2(p[1], p[0])) < math.radians(35)
                    and (self.app is None or hist_distance(h, self.app) <= lim)]
            if not cand:
                return None
            _, self.id, xy, h = min(cand, key=lambda c: c[0])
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
            ok = [(tid, p, h) for tid, p, _, _, h in people if self.app is None or hist_distance(h, self.app) <= lim]
            match = [(p, h) for tid, p, h in ok if tid == self.id]
            near = [] if self.world is None or pose is None else \
                sorted([(hist_distance(h, self.app) if self.app is not None else 0.0, tid, p, h) for tid, p, h in ok
                        if np.hypot(*(to_world(pose, p) - self.world)) < 0.9], key=lambda c: c[0])
            if match:
                (xy, h), self.src = match[0], "camera"
                if self.app is not None and hist_distance(h, self.app) < 0.7 * thr:
                    self.app = 0.95 * self.app + 0.05 * h          # follow slow changes (light, turning)
            elif near and now - self.seen < 4.0:
                old, (_, self.id, xy, h) = self.id, near[0]
                self.src = "camera"
                print(f"\n>>> re-locked id {old} -> {self.id} (looks the same)")
            elif (pose is not None and self.world is not None and now - self.seen < self.lidar_gap
                  and now - self.cam_seen < self.lidar_secs):
                xy = self.lidar_find(pts, Follower._to_robot(pose, self.world)[0])
                self.src = "lidar"
            if xy is None:
                self.src = ""
                return None
        if pose is not None:
            self.world = to_world(pose, xy)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--live", action="store_true", help="really send velocity commands (dead-man: hold space)")
    ap.add_argument("--check", action="store_true", help="sensor check only, never sends anything")
    ap.add_argument("--secs", type=float, default=30, help="--check duration")
    ap.add_argument("--vmax", type=float, default=0.7, help="forward speed cap, m/s")
    ap.add_argument("--wmax", type=float, default=0.7, help="turn rate cap, rad/s")
    ap.add_argument("--follow-dist", type=float, default=0.9, help="m behind the person")
    ap.add_argument("--yaw180", action="store_true", help="lidar x points backwards (see --check)")
    ap.add_argument("--no-camera", action="store_true",
                    help="no camera at all: no people and NO OBSTACLES LOW IN FRONT (lidar is blind there)")
    ap.add_argument("--allow-blind-front", action="store_true", help="let --live run with --no-camera")
    ap.add_argument("--goal", metavar="X,Y", help="avoidance test: walk to this spot (m, robot frame at start) "
                    "instead of following a person (camera depth only, no person detection)")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "yolo11n-pose.pt"))
    ap.add_argument("--params", default=os.path.join(ROOT, "sim", "follow_params.json"))
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--time-gap", type=float, default=0.6,
                    help="follow distance grows by this many s x current speed (braking room when walking fast)")
    ap.add_argument("--acc", type=float, default=0.9, help="forward acceleration limit, m/s^2")
    ap.add_argument("--max-follow", type=float, default=1.3,
                    help="cap on the speed-dependent follow distance: further back, the 47-deg-down camera loses "
                         "the person (seen only ~40 %% of cycles at 1.0 m/s, median distance 1.55 m)")
    ap.add_argument("--no-voice", action="store_true", help="no spoken status messages")
    ap.add_argument("--lang", choices=("ka", "en"), default="ka", help="voice language (Georgian / English)")
    ap.add_argument("--no-record", action="store_true",
                    help="do not record training data (default: record every live follow session to --record-dir)")
    ap.add_argument("--record-dir", default=os.path.join(ROOT, "out", "recordings"))
    ap.add_argument("--img-hz", type=float, default=10.0, help="recorded camera images per second")
    ap.add_argument("--top-cam", default="243622072690",
                    help="serial of the top-of-head RealSense to record too ('none' = not used)")
    ap.add_argument("--record-always", action="store_true",
                    help="record the whole time (not only while following); images only while following, moving "
                         "or with a person in view; a new folder every --session-min and at every follow on/off")
    ap.add_argument("--session-min", type=float, default=10.0, help="minutes per recording folder")
    ap.add_argument("--voice-out", choices=("robot", "jbl"), default="robot",
                    help="robot = the G1's own speaker, jbl = Kala's USB speaker (paplay)")
    ap.add_argument("--remote", action="store_true",
                    help="no laptop: wait idle, the Unitree remote's TOGGLE combo starts/stops following, the "
                         "robot moves only while DEADMAN is held (implies --live; sticks moved = remote takes over)")
    ap.add_argument("--toggle", default="select+A", help="remote combo that turns follow mode on/off")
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
    voice = Voice(enabled=not a.no_voice and not a.check, output=a.voice_out, lang=a.lang)
    remote = None
    if a.free_camera:
        from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient
        rsc = RobotStateClient()
        rsc.SetTimeout(5.0)
        rsc.Init()
        print("video_hub_pc4 off:", rsc.ServiceSwitch("video_hub_pc4", False))
        time.sleep(1.0)
    if a.remote:
        from cashier.remote import Remote
        remote = Remote()
        toggle_keys = [k.strip() for k in a.toggle.split("+")]
        dead_key = None if a.deadman.lower() == "none" else a.deadman
    lidar = Mid360(yaw180=a.yaw180, max_points=20000)
    cam = None
    if not a.no_camera:
        from cashier.person_cam import PersonCam
        print("starting camera + YOLO ...")
        cam = PersonCam(model=a.model, detect=goal is None, serial="243222070967")   # head camera
    topcam = None
    if a.top_cam.lower() != "none" and not a.no_camera and not a.check:
        try:
            from cashier.topcam import TopCam
            topcam = TopCam(serial=a.top_cam)
            print(f"top camera {a.top_cam}: pitch {math.degrees(topcam.pitch or 0):+.1f} deg, "
                  f"roll {math.degrees(topcam.roll or 0):+.1f} deg (recorded, not used for following yet)")
        except Exception as e:
            print(f"top camera {a.top_cam} not available: {e}")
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
        topcam is not None and topcam.close()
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

    p = json.load(open(a.params)) if os.path.exists(a.params) else {}
    cfg = FollowConfig(**{k: v for k, v in p.items() if k in FollowConfig.__dataclass_fields__})
    cfg.v_max, cfg.w_max, cfg.follow_dist = min(cfg.v_max, a.vmax), min(cfg.w_max, a.wmax), a.follow_dist
    # real Mid-360: every scan hits new spots, so static walls show up to 3 "new" points per cycle at 0.15 m
    # (measured 2026-11-25); a person walking within 1.3 m gives hundreds
    cfg.move_eps, cfg.move_min_pts = 0.25, 15
    # 2026-11-25 live run: a hoist strap 0.22 m behind the head zeroed all forward speed (the sim slows for
    # obstacles in every direction), and it wobbled left/right in front of a box. Box replay (40 s, 10 seeds):
    # stop/slow 0.60/1.50 m -> ~10 turn flips, 31 s; 0.50/1.20 + w_keep 0.3 -> ~4 flips, 20 s; box clearance
    # 0.53 m in both (set by the corridor width, not the stop distance). FRONT_BOX stays the hard stop.
    cfg.stop_dist, cfg.slow_dist = max(cfg.stop_dist, 0.5), max(cfg.slow_dist, 1.2)
    cfg.near_front_only, cfg.w_keep = True, 0.3
    # second live run: yielding 53 % of the held time and slowed by the harness/helper behind and beside it.
    # near_front_only now also limits yielding to movers within +-60 deg ahead (helper 0.5 m behind: 1.6 -> 3.5 m
    # walked in 12 s in a replay). Logged states now say where the "moving" points were.
    # third live run: still yielding 48 %, "moving" points at (+0.65, +-0.93) = the pushed gantry's posts
    cfg.ignore_comoving = True
    # fifth run: still 27 % yielding, movers at (+0.66, +-0.93) = gantry posts at 55 deg when it is pushed while
    # the robot stands/turns. A person stepping into the path comes through +-50 deg.
    cfg.front_cone = 50.0
    # first follow run: median 0.19 m/s (gap-limited), lost the person by a wall, yielded to the person's own
    # steps (camera torso point vs lidar legs differ > 0.4 m). Faster gap closing, wider "this is the person".
    cfg.gap_gain, cfg.person_radius = 1.2, 0.55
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
    target = Target(reid_thr=cam.reid_thr if cam else 0.5)
    if cam and cam.detect:
        print(f"person check: leg keypoints >= {cam.leg_min:.2f}, same-person appearance <= {cam.reid_thr:.2f} "
              f"({cam.reid_src})")
    dead = DeadMan() if (a.live and not a.remote) else None
    active = not a.remote                    # remote mode starts idle
    toggle_was = False
    prev_state, prev_id = None, None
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
            rec["r"] = Recorder(a.record_dir, cam=cam, img_hz=a.img_hz, meta=rec_meta,
                                extra_cams={"top": topcam} if topcam is not None else None)
            rec["t0"] = time.time()
            print(f"\n>>> recording to {rec['r'].dir}")

    def rec_stop():
        if rec["r"] is not None:
            d, n, ni = rec["r"].close()
            rec["r"] = None
            if cam:
                cam.keep_frames = False
            print(f"\n>>> recording saved: {d} ({n} cycles, {ni} images)")

    if active or a.record_always:
        rec_start()
    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):   # SIGHUP = ssh link lost (cable unplugged)
        signal.signal(sig, lambda *_: stop.update(now=True))
    log, states, last_print, moving = [], [], 0.0, False
    search_t0 = None
    dt = 1.0 / a.hz
    t_next = t_start = time.time()
    try:
        while not stop["now"] and not (dead and dead.quit):
            if a.duration and time.time() - t_start > a.duration:
                break
            now = time.time()
            if remote is not None:
                tog = remote.held(*toggle_keys)
                if tog and not toggle_was:           # rising edge
                    if not active:
                        fsm_now = loco.GetFsmId()[1] if a.live else 501
                        if fsm_now == STAND_FSM and a.live and not a.no_auto_walk:
                            # standing (locked) -> walking mode, like R1+X; never from damping / lying down
                            print(f"\n>>> FSM {fsm_now} (standing) -> walking mode")
                            loco.SetFsmId(501)
                            time.sleep(2.0)
                            fsm_now = loco.GetFsmId()[1]
                        if a.run_fsm and a.live and fsm_now in WALK_FSM and fsm_now != a.run_fsm:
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
                            fol.cmd[:] = 0.0
                            print("\n>>> FOLLOW MODE ON")
                            rec_stop()                       # new folder for each follow session
                            rec_start()
                            voice.say("follow_on", force=True)
                    else:
                        active = False
                        print("\n>>> FOLLOW MODE OFF")
                        rec_stop()
                        if a.record_always:
                            rec_start()
                        voice.say("follow_off", force=True)
                toggle_was = tog
            cfg.follow_dist = base_follow if goal is not None else \
                min(base_follow + a.time_gap * max(fol.cmd[0], 0.0), a.max_follow)
            pts = lidar.points()
            people, cam_age = cam.get() if cam else ([], 0.0)
            if cam:
                cobs, cobs_age = cam.obstacles()
                cam_age = max(cam_age, cobs_age) if goal is None else cobs_age
                if cobs_age < 0.3 and len(cobs):
                    pts = np.vstack([pts, cobs])
            pose = odom.pose
            if goal_w is not None:
                person = Follower._to_robot(pose, goal_w)[0] if pose is not None else None
                if person is not None and np.hypot(*person) < 0.25:
                    print("\ngoal reached.")
                    voice.say("goal_done", force=True)
                    time.sleep(1.5)
                    break
            else:
                person = target.update(people if (cam_age < 0.3 and active) else [], pose, now, pts) if cam else None
                for ev in target.events:              # "locked" / "refound"
                    voice.say(ev, force=True)
                target.events.clear()
                prev_id = target.id
            plan_pts = pts
            if person is not None and goal_w is None:
                # the camera's torso point sits ~0.25 m behind the body surface the lidar sees: without this the
                # person's own edges blocked the corridor to them ("avoiding" 54 % of the second follow run)
                plan_pts = pts[np.hypot(pts[:, 0] - person[0], pts[:, 1] - person[1]) > 0.6]
            cmd, state = fol.step(plan_pts, person, now, dt, pose=pose)
            cmd = np.array(cmd, float)
            if state == "searching":              # turning in place forever (33 s by a wall in run 1) is not useful
                search_t0 = search_t0 if search_t0 is not None else now
                if now - search_t0 > 10.0:
                    cmd[:], state = 0.0, "lost (holding)"
                    fol.cmd[:] = 0.0
            else:
                search_t0 = None
            why = []
            if lidar.age() > 0.3:
                why.append("lidar stale")
            if cam and cam_age > 0.3:
                why.append("camera stale")
            if odom.age() > 0.3:
                why.append("odom stale")
            nb = front_blocked(pts, fol.cmd[0])
            if nb >= 5:
                why.append(f"front box {nb}")
            if why:
                cmd[0], cmd[1] = min(cmd[0], 0.0), 0.0
                if any("stale" in w for w in why):
                    cmd[:] = 0.0
            cmd[1] = np.clip(cmd[1], -0.1, 0.1)
            if remote is not None:
                if active and remote.sticks_moved():          # operator took over: follow mode off
                    active = False
                    print("\n>>> sticks moved: FOLLOW MODE OFF (press SELECT+A to follow again)")
                    rec_stop()
                    voice.say("follow_off", force=True)
                go = active and (dead_key is None or remote.held(dead_key))
            else:
                go = dead.held() if dead else True
            if a.live:
                if go:
                    loco.SetVelocity(float(cmd[0]), float(cmd[1]), float(cmd[2]), 0.4)
                    moving = True
                else:
                    fol.cmd[:] = 0.0                  # ramp up again from 0 on the next press
                    if moving:
                        loco.StopMove()
                        moving = False
            if active and go:
                vk = voice_for_state(state + (" | front box" if nb >= 5 else ""), prev_state)
                if nb >= 5 and vk is None and fol.cmd[0] > 0.1:
                    vk = "slowing"
                if vk and not (goal is not None and vk in ("cant_see", "lost", "holding", "refound", "close")):
                    voice.say(vk)
            prev_state = state
            f, l, b, r = sectors(pts)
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
                    "remote_keys": keys, "sticks": sticks, "cam_age": cam_age, "lidar_age": lidar.age()}, pts)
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
