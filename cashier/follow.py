"""Human following + obstacle avoidance (roadmap #2) - the decision part.

Input each cycle (robot frame: x forward, y left, metres):
  * lidar points (N x 3) from the Mid-360 (or any 3-D/2-D scan)
  * the person's position (x, y) from the head camera's person detector, or None when not seen
Output: (vx, vy, wz) walking velocity command for Unitree's LocoClient.Move(vx, vy, wz) - Unitree's own
walking controller does the legs and balance.

How it decides
  1. Lidar points at body height (0.05-1.7 m) -> 2-D obstacle points; points on/around the person are removed.
  2. Goal = a spot FOLLOW_DIST behind the person (or stand still and turn to look for them).
  3. Candidate headings every 5 deg: each is scored by how far it turns away from the goal + how close obstacles
     are along a robot-wide corridor in that direction. Blocked corridors are not allowed.
  4. Speed shrinks as obstacles get close; anything inside STOP_DIST in front = stop (only turning allowed).
  5. Limits on speed and acceleration so the command is smooth.

Simulation test: sim/follow_sim.py. Not run on the real robot yet.
"""
from dataclasses import dataclass, field

import numpy as np


def _nearest(a, b):
    """Distance from each point of a to its nearest point of b (2-D). k-d tree when scipy is there: the all-pairs
    version took ~90 % of a CPU core on the robot (2026-11-26 profile, thousands x tens of thousands of points)."""
    if not len(b):
        return np.full(len(a), np.inf)
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return np.min(np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1]), axis=1)
    return cKDTree(b).query(a, k=1)[0]


@dataclass
class FollowConfig:
    follow_dist: float = 1.0       # m behind the person
    half_width: float = 0.32       # robot half width incl. arms, m
    margin: float = 0.18           # extra side clearance, m
    look_ahead: float = 1.4        # corridor length checked, m
    stop_dist: float = 0.45        # obstacle closer than this in front -> no forward motion
    slow_dist: float = 1.2         # start slowing down below this
    v_max: float = 0.8             # m/s (G1 walks up to ~1-2 m/s; it slows down near obstacles and the person)
    w_max: float = 0.7             # rad/s
    acc: float = 0.6               # m/s^2 speeding up
    brake: float = 1.5             # m/s^2 slowing down
    w_acc: float = 1.5             # rad/s^2
    z_min: float = 0.05
    z_max: float = 1.7
    person_radius: float = 0.40    # lidar points this close to the person are the person, not an obstacle
    gap_gain: float = 0.8          # forward speed per m of gap to the follow distance
    lost_timeout: float = 1.0      # s without a detection -> go to where the person was last seen
    memory: float = 10.0           # s to keep chasing the last-seen position before searching
    map_memory: float = 1.5        # s to remember obstacle points (covers the lidar's blind zone close to the body)
    memory_radius: float = 1.0     # remembered points are used only this close to the robot (the blind zone)
    search_w: float = 0.35         # rad/s turning when searching
    predict: float = 2.5           # s to extrapolate the person's walk after losing them
    lead: float = 0.4              # s to aim ahead of the person while following (keeps up on turns)
    w_free: float = 0.6            # heading cost: obstacles along the corridor
    w_turn: float = 0.15           # heading cost: turning away from straight ahead
    turn_gain: float = 1.8         # turn rate per rad of heading
    yield_dist: float = 1.3        # something MOVING (not the person) this close -> stop and let it pass
    yield_hold: float = 1.0        # s to keep standing after the moving thing is gone
    move_eps: float = 0.15         # a point counts as "new" when no point was this close 0.3-0.6 s ago, m
    move_min_pts: int = 3          # this many new points near the robot = something is moving
    near_front_only: bool = False  # slow down / yield only for things within +-front_cone of straight ahead
    front_cone: float = 60.0       # deg, used with near_front_only
    ignore_comoving: bool = False  # movers that stay put relative to the robot travel WITH it (a pushed safety
                                   # gantry, a helper walking alongside): not a reason to yield
    w_keep: float = 0.0            # heading cost per rad away from the last chosen heading (stops left/right wobble)
    mem_skip_cone: float = 0.0     # deg; > 0: remembered points inside the front camera's current view (x > mem_skip_min,
    mem_skip_min: float = 0.35     # |angle| < cone, < mem_skip_range) are dropped - the live scan already shows that
    mem_skip_range: float = 3.0    # area, old points there are only stale (the person's trail, smear while turning)
    stop_margin: float = -1.0      # side clearance of the straight-ahead STOP check (< 0: same as margin)
    yield_skip_person: float = 0.0 # m; > 0: "moving" points this close to the followed person are their own arms /
                                   # legs, not a reason to yield (the planner and the hard stop still see them)
    min_pts: int = 1               # an obstacle distance is the min_pts-th nearest point (1 = nearest): with 1, a
                                   # single stray point (noise, a flying pixel) stops or slows the robot
    yield_cycles: int = 1          # yield only after this many cycles in a row with something moving (1 = at once):
                                   # lidar noise gives single-cycle "movers", a person walking past keeps moving
    stop_mem_r: float = -1.0       # m; >= 0: remembered points count for the straight-ahead STOP check only this close
                                   # (< 0: same as memory_radius); the path choice and slow-down still use all of them
    mem_skip_tall: float = -1.0    # m; >= 0: remembered points that were HIGHER than this when seen are dropped in the
    mem_skip_tall_min: float = 0.15  # camera cone already from this distance (not mem_skip_min): the lidar sees tall
                                   # things live; low ones (boxes in the blind zone at the feet) stay remembered


@dataclass
class Follower:
    cfg: FollowConfig = field(default_factory=FollowConfig)
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))
    last_person: object = None
    last_seen: float = -1e9
    state: str = "idle"
    track_w: object = None         # person, world frame (needs odometry pose)
    vel_w: object = None
    mem: list = field(default_factory=list)   # [(t, world points)]

    @staticmethod
    def _to_world(pose, xy):
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        xy = np.atleast_2d(xy)
        return np.c_[x + c * xy[:, 0] - s * xy[:, 1], y + s * xy[:, 0] + c * xy[:, 1]]

    @staticmethod
    def _to_robot(pose, xy):
        x, y, yaw = pose
        c, s = np.cos(-yaw), np.sin(-yaw)
        d = np.atleast_2d(xy) - [x, y]
        return np.c_[c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]]

    def obstacles(self, pts, person):
        c = self.cfg
        pts = np.asarray(pts, float).reshape(-1, 3)
        p3 = pts[(pts[:, 2] > c.z_min) & (pts[:, 2] < c.z_max)]
        p3 = p3[np.hypot(p3[:, 0], p3[:, 1]) > 0.15]                 # own body / noise
        if person is not None and len(p3):
            p3 = p3[np.hypot(p3[:, 0] - person[0], p3[:, 1] - person[1]) > c.person_radius]
        self._obs_z = p3[:, 2]
        return p3[:, :2]

    def corridor_free(self, obs, ang, margin=None):
        """Distance free along heading ang in a robot-wide corridor (inf if nothing)."""
        if not len(obs):
            return np.inf
        m = self.cfg.margin if margin is None or margin < 0 else margin
        ca, sa = np.cos(ang), np.sin(ang)
        along = obs[:, 0] * ca + obs[:, 1] * sa
        side = -obs[:, 0] * sa + obs[:, 1] * ca
        hit = (along > 0) & (np.abs(side) < self.cfg.half_width + m)
        k = max(1, self.cfg.min_pts)
        if hit.sum() < k:
            return np.inf
        return along[hit].min() if k == 1 else np.partition(along[hit], k - 1)[k - 1]

    def step(self, pts, person, t, dt, pose=None):
        """pose = (x, y, yaw) odometry (Unitree sport state on the robot). Without it: no memory features."""
        c = self.cfg
        if person is not None:
            self.last_person = np.asarray(person, float)
            if pose is not None:
                w = self._to_world(pose, self.last_person)[0]
                if self.track_w is not None and t - self.last_seen < 0.5:
                    v = (w - self.track_w) / max(t - self.last_seen, 1e-3)
                    self.vel_w = v if self.vel_w is None else 0.8 * self.vel_w + 0.2 * v
                self.track_w = w
            self.last_seen = t
        since = t - self.last_seen
        chasing = False
        if since < c.lost_timeout:
            if pose is None:
                target = self.last_person
            else:
                v = self.vel_w if self.vel_w is not None else np.zeros(2)
                target = self._to_robot(pose, self.track_w + v * c.lead)[0]
        elif pose is not None and self.track_w is not None and since < c.memory:
            v = self.vel_w if self.vel_w is not None else np.zeros(2)
            guess = self.track_w + v * min(since, c.predict)
            target = self._to_robot(pose, guess)[0]
            chasing = True
            self.search_dir = np.sign(np.arctan2(target[1], target[0])) or 1.0
            if np.hypot(*target) < 0.6:           # reached the last-seen spot, nobody there
                target = None
        else:
            target = None
        obs = self.obstacles(pts, None if chasing else target)
        obs_stop = obs
        if pose is not None:                      # short obstacle memory in the world frame
            self.mem = [m for m in self.mem if t - m[0] < c.map_memory]
            if len(obs) and not chasing:
                self.mem.append((t, self._to_world(pose, obs[::2]), pose))
                if c.mem_skip_tall >= 0:
                    self.mem_z = {m[0]: self.mem_z[m[0]] for m in self.mem[:-1] if m[0] in getattr(self, "mem_z", {})}
                    self.mem_z[t] = self._obs_z[::2]
            old = [m[1] for m in self.mem[:-1]]
            if old:
                prev = self._to_robot(pose, np.vstack(old))
                keep = np.hypot(*prev.T) < c.memory_radius
                if c.mem_skip_tall >= 0:
                    zs = np.concatenate([getattr(self, "mem_z", {}).get(m[0], np.zeros(len(m[1]))) for m in self.mem[:-1]])
                    zs = zs[keep]
                prev = prev[keep]
                if c.mem_skip_cone > 0 and len(prev):
                    near_x = c.mem_skip_min if c.mem_skip_tall < 0 else \
                        np.where(zs > c.mem_skip_tall, c.mem_skip_tall_min, c.mem_skip_min)
                    seen = (prev[:, 0] > near_x) & (np.hypot(*prev.T) < c.mem_skip_range) & \
                        (np.abs(np.degrees(np.arctan2(prev[:, 1], prev[:, 0]))) < c.mem_skip_cone)
                    prev = prev[~seen]
                if target is not None and not chasing:
                    prev = prev[np.hypot(*(prev - target).T) > c.person_radius + 0.3]   # the person moved
                ps = prev if c.stop_mem_r < 0 else prev[np.hypot(*prev.T) < c.stop_mem_r]
                obs_stop = np.vstack([obs, ps]) if len(obs) else ps
                obs = np.vstack([obs, prev]) if len(obs) else prev
        # moving obstacles (another person walking past): points near the robot that were not there 0.4 s ago
        moving_near = False
        if pose is not None and len(self.mem) >= 2:
            olds = [m for m in self.mem if 0.3 < t - m[0] < 0.6]
            old = [m[1] for m in olds]
            cur = self.mem[-1][1] if self.mem[-1][0] == t else None
            if old and cur is not None:
                prev_w = np.vstack(old)
                cur_r = self._to_robot(pose, cur)
                close = np.hypot(*cur_r.T) < c.yield_dist
                if c.near_front_only:          # someone walking behind/beside (e.g. with the safety harness) is fine
                    close &= np.abs(np.degrees(np.arctan2(cur_r[:, 1], cur_r[:, 0]))) < c.front_cone
                if close.any():
                    cw = cur[close]
                    dmin = _nearest(cw[:, :2], prev_w[:, :2])
                    mv = dmin > c.move_eps
                    if c.ignore_comoving and mv.any():
                        # where were points in the ROBOT frame 0.3-0.6 s ago? a mover still there moves with us
                        prev_r = np.vstack([self._to_robot(p, w) for _, w, p in olds])
                        cr = cur_r[close][mv]
                        dr = _nearest(cr[:, :2], prev_r[:, :2])
                        mv[np.flatnonzero(mv)[dr < c.move_eps]] = False
                    if c.yield_skip_person > 0 and target is not None and not chasing and mv.any():
                        cr = cur_r[close][mv]
                        mine = np.hypot(cr[:, 0] - target[0], cr[:, 1] - target[1]) < c.yield_skip_person
                        mv[np.flatnonzero(mv)[mine]] = False
                    moving_near = mv.sum() >= c.move_min_pts
                    self.moving_info = (int(mv.sum()), *np.median(cur_r[close][mv], axis=0)) if mv.any() else (0, 0.0, 0.0)
        self.move_run = getattr(self, "move_run", 0) + 1 if moving_near else 0
        if moving_near and self.move_run >= max(1, c.yield_cycles):
            self.yield_until = t + c.yield_hold
        yielding = t < getattr(self, "yield_until", -1)
        front = self.corridor_free(obs_stop, 0.0, c.stop_margin)
        ahead = obs[np.abs(np.degrees(np.arctan2(obs[:, 1], obs[:, 0]))) < c.front_cone] \
            if (c.near_front_only and len(obs)) else obs
        k = max(1, c.min_pts)
        near = (np.partition(np.hypot(ahead[:, 0], ahead[:, 1]), k - 1)[k - 1] if k > 1 else
                np.hypot(ahead[:, 0], ahead[:, 1]).min()) if len(ahead) >= k else np.inf

        if target is None:
            self.state = "searching"
            # turn toward the side the person was heading to (not a random side)
            want = np.array([0.0, 0.0, c.search_w * getattr(self, "search_dir", 1.0)])
        else:
            dist = np.hypot(*target)
            goal_ang = np.arctan2(target[1], target[0])
            gap = dist - (0.0 if chasing else c.follow_dist)
            if gap < 0.05:
                self.state = "close"           # at follow distance: just face the person
                want = np.array([0.0, 0.0, np.clip(1.5 * goal_ang, -c.w_max, c.w_max)])
            else:
                best, best_cost, best_free = None, np.inf, 0
                for a in np.radians(np.arange(-90, 91, 5)):
                    free = self.corridor_free(obs, a)
                    need = min(gap, c.look_ahead)
                    if free < min(need, c.stop_dist + 0.25):
                        continue
                    cost = abs(np.arctan2(np.sin(a - goal_ang), np.cos(a - goal_ang))) \
                        + c.w_free * max(0.0, 1.0 - free / c.look_ahead) + c.w_turn * abs(a)
                    if c.w_keep and getattr(self, "last_best_w", None) is not None:
                        prev = self.last_best_w - (pose[2] if pose is not None else 0.0)
                        cost += c.w_keep * abs(np.arctan2(np.sin(a - prev), np.cos(a - prev)))
                    if cost < best_cost:
                        best, best_cost, best_free = a, cost, free
                if best is None:
                    self.state = "blocked"
                    want = np.array([0.0, 0.0, np.clip(goal_ang, -c.w_max, c.w_max) * 0.5])
                else:
                    self.last_best_w = best + (pose[2] if pose is not None else 0.0)   # world-frame heading
                    self.state = ("chasing last seen" if chasing else "following") if abs(best - goal_ang) < 0.1 else "avoiding"
                    v_obs = c.v_max * np.clip((min(best_free, near + 0.3) - c.stop_dist) / (c.slow_dist - c.stop_dist), 0, 1)
                    v = min(c.v_max, c.gap_gain * gap, v_obs)
                    self.limits = dict(gap=c.gap_gain * gap, obs=v_obs, free=best_free, near=near, head=best)
                    # walk mostly forward, turn toward the chosen heading; small sideways step for fine avoidance
                    w = np.clip(c.turn_gain * best, -c.w_max, c.w_max)
                    vx = v * max(np.cos(best), 0.0)
                    vy = np.clip(0.4 * v * np.sin(best), -0.15, 0.15)
                    want = np.array([vx, vy, w])
        if yielding:
            want = np.array([0.0, 0.0, 0.0])
            self.state = "yielding"
        stop_d = c.stop_dist + self.cmd[0] ** 2 / (2 * c.brake)     # room needed to stop from the current speed
        if front < stop_d and want[0] > 0:
            want[0] = 0.0
            self.state += "+stop"
        # acceleration limits
        lo = np.where(np.abs(want[:2]) < np.abs(self.cmd[:2]), c.brake, c.acc) * dt
        dv = np.clip(want[:2] - self.cmd[:2], -lo, lo)
        dw = np.clip(want[2] - self.cmd[2], -c.w_acc * dt, c.w_acc * dt)
        self.cmd = np.array([self.cmd[0] + dv[0], self.cmd[1] + dv[1], self.cmd[2] + dw])
        return self.cmd.copy(), self.state
