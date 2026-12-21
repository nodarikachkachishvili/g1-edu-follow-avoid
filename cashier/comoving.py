"""Gantry filter: drop obstacle points that move WITH the robot (the pushed safety gantry's posts) before planning.

2026-11-26 / 2026-12-01 follow runs: with the gantry pushed along, its two side posts sat at x 0.4-1.0 m, y +-0.8..1.2
m in 50-70 % of the cycles where the robot avoided / yielded / stopped with the person > 1.4 m away. They never get
out of the way, so the planner kept steering around them ("avoiding" 25-36 % of the time) and slowed down.
Rule: a 10 cm cell BESIDE the robot (|y| >= 0.45 m, within 1.6 m) that is occupied in >= 80 % of the scans of the
last 3 s while the robot itself travelled >= 0.5 m (or turned the equivalent) is co-moving -> its points (and the
neighbouring cells) are dropped for planning. The robot's own path (|y| < 0.45) is never filtered and the hard front
stop always sees all points. A person walking past never holds still relative to the robot; a wall beside it does
not move with it once the robot walks. The co-moving set is kept while the robot stands (the gantry stays put
relative to it) and forgotten after `keep` s without being confirmed.
    f = CoMovingFilter()
    keep = f.update(pts, pose, t)          # pts N x 3 robot frame, pose (x, y, yaw) odometry; bool mask
"""
import collections
import math

import numpy as np


class CoMovingFilter:
    def __init__(self, cell=0.1, secs=3.0, min_travel=0.5, min_share=0.8, min_abs_y=0.45, max_r=1.6,
                 z_min=0.1, keep=20.0):
        self.cell, self.secs, self.min_travel, self.min_share = cell, secs, min_travel, min_share
        self.min_abs_y, self.max_r, self.z_min, self.keep = min_abs_y, max_r, z_min, keep
        self.hist = collections.deque()      # (t, pose, frozenset of cells)
        self.comoving, self.confirmed_t = set(), -1e9
        self.n_dropped = 0

    def _cells(self, pts):
        m = (np.abs(pts[:, 1]) >= self.min_abs_y) & (np.hypot(pts[:, 0], pts[:, 1]) < self.max_r) & \
            (pts[:, 2] > self.z_min)
        q = np.floor(pts[m, :2] / self.cell).astype(np.int32)
        return frozenset(map(tuple, q)) if len(q) else frozenset()

    def _travel(self):
        d = 0.0
        prev = None
        for _, pose, _ in self.hist:
            if prev is not None:
                d += math.hypot(pose[0] - prev[0], pose[1] - prev[1])
                d += 0.6 * abs(math.atan2(math.sin(pose[2] - prev[2]), math.cos(pose[2] - prev[2])))
            prev = pose
        return d

    def update(self, pts, pose, t):
        keep = np.ones(len(pts), bool)
        if pose is None or not len(pts):
            return keep
        if self.hist and t - self.hist[-1][0] > 1.0:     # gap (follow mode off, restart): start over
            self.hist.clear()
        self.hist.append((t, tuple(pose), self._cells(pts)))
        while self.hist and t - self.hist[0][0] > self.secs:
            self.hist.popleft()
        span = self.hist[-1][0] - self.hist[0][0]
        if span >= 0.8 * self.secs and self._travel() >= self.min_travel:
            cnt = collections.Counter()
            for _, _, cells in self.hist:
                cnt.update(cells)
            need = self.min_share * len(self.hist)
            core = {c for c, k in cnt.items() if k >= need}
            if core:
                self.comoving = {(cx + dx, cy + dy) for cx, cy in core for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
                self.confirmed_t = t
        if self.comoving and t - self.confirmed_t > self.keep:
            self.comoving = set()
        if self.comoving:
            side = (np.abs(pts[:, 1]) >= self.min_abs_y) & (np.hypot(pts[:, 0], pts[:, 1]) < self.max_r)
            idx = np.flatnonzero(side)
            if len(idx):
                q = np.floor(pts[idx, :2] / self.cell).astype(np.int32)
                drop = np.fromiter(((a, b) in self.comoving for a, b in q), bool, len(q))
                keep[idx[drop]] = False
        self.n_dropped = int((~keep).sum())
        return keep
