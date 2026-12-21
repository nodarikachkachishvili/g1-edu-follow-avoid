"""Collision checking for planned arm motions: robot + counter/shelf/bag + perceived items as boxes.

Uses sim/assets/planning_scene.xml (built by sim/build_scene.py). Perceived objects other than the
one being grasped become obstacle boxes, padded by `pad`. Checks robot arm/hand links against
furniture, obstacles and the robot's own torso/legs.
"""
from pathlib import Path

import mujoco
import numpy as np

from .kinematics import ARM_JOINTS, named_pose

PLAN_MODEL = Path(__file__).resolve().parent.parent / "sim/assets/planning_scene.xml"
ARM_LINK_WORDS = ("shoulder_yaw", "elbow", "wrist", "hand")


class CollisionChecker:
    def __init__(self, model_path=PLAN_MODEL, default_pose=None):
        self.m = mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)
        m = self.m
        if default_pose:
            for name, v in default_pose.items():
                self.d.qpos[m.joint(name + "_joint").qposadr[0]] = v
        self.qadr = {s: np.array([m.joint(j).qposadr[0] for j in js]) for s, js in ARM_JOINTS.items()}
        # both arms start hanging DOWN (not the model's zero pose, which reaches over the counter)
        for s in ("left", "right"):
            self.d.qpos[self.qadr[s]] = named_pose("down", s)
        self.last_hits = []
        self.obs = [m.body(f"obs_{i}").id for i in range(10)]
        self.obs_geom = [m.geom(f"obs_{i}").id for i in range(10)]
        body_name = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        self.arm_geom = {s: {g for g in range(m.ngeom)
                             if body_name[g].startswith(s) and any(w in body_name[g] for w in ARM_LINK_WORDS)}
                         for s in ("left", "right")}
        self.hand_geom = {s: {g for g in range(m.ngeom) if body_name[g].startswith(f"{s}_hand")} for s in ("left", "right")}
        # fingertips grazing the counter top is fine (the grasp bench lifts 6/6 that way) - allow up to 6 mm
        self.counter_geom = {m.geom("counter_top").id}
        self.graze = 0.006

    def set_obstacles(self, objs, pad=0.012):
        self._objs, self._pad = list(objs), pad
        for i, b in enumerate(self.obs[:-1]):   # last slot is reserved for the grasp target
            g = self.obs_geom[i]
            if i < len(objs):
                o = objs[i]
                cx, cy = o["center"]
                half_l = o["ext_long"] / 2 + pad
                half_s = o["ext_short"] / 2 + pad
                h = o["height"]
                size = np.array([half_l, half_s, h / 2 + pad / 2])
                self.m.geom_size[g] = size
                # MuJoCo's broad/mid-phase use these precomputed bounds - they must follow the new size,
                # otherwise an enlarged obstacle can be missed entirely
                self.m.geom_rbound[g] = float(np.linalg.norm(size))
                self.m.geom_aabb[g] = np.concatenate([np.zeros(3), size])
                self.m.body_pos[b] = (cx, cy, o["top_z"] - h / 2)
                a = o["yaw_long"]
                self.m.body_quat[b] = (np.cos(a / 2), 0, 0, np.sin(a / 2))
            else:
                self.m.body_pos[b] = (5, i, -5)

    def set_target(self, obj, pad=0.015):
        """The item about to be grasped, kept in the last obstacle slot. It counts as an obstacle while the arm
        travels TO the pregrasp (a tall bag can be knocked over from above), not during the approach itself."""
        self._target = obj
        self._target_pad = pad
        self.target_on(False)

    def target_on(self, on):
        i = len(self.obs) - 1
        b, g = self.obs[i], self.obs_geom[i]
        o = getattr(self, "_target", None)
        if not on or o is None:
            self.m.body_pos[b] = (5, i, -5)
            return
        pad = self._target_pad
        size = np.array([o["ext_long"] / 2 + pad, o["ext_short"] / 2 + pad, o["height"] / 2 + pad / 2])
        self.m.geom_size[g] = size
        self.m.geom_rbound[g] = float(np.linalg.norm(size))
        self.m.geom_aabb[g] = np.concatenate([np.zeros(3), size])
        self.m.body_pos[b] = (o["center"][0], o["center"][1], o["top_z"] - o["height"] / 2)
        a = o["yaw_long"]
        self.m.body_quat[b] = (np.cos(a / 2), 0, 0, np.sin(a / 2))

    def collisions(self, side, q, other_q=None, ignore_hand_vs=()):
        d, m = self.d, self.m
        d.qpos[self.qadr[side]] = q
        if other_q is not None:
            d.qpos[self.qadr["left" if side == "right" else "right"]] = other_q
        mujoco.mj_forward(m, d)
        hits = []
        arm = self.arm_geom[side]
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if c.dist > -0.001:
                continue
            if g1 in arm or g2 in arm:
                other = g2 if g1 in arm else g1
                if other in arm:
                    continue
                if other in ignore_hand_vs and (g1 in self.hand_geom[side] or g2 in self.hand_geom[side]):
                    continue
                if other in self.counter_geom and (g1 in self.hand_geom[side] or g2 in self.hand_geom[side]) \
                        and c.dist > -self.graze:
                    continue
                hits.append((m.body(m.geom_bodyid[g1]).name, m.body(m.geom_bodyid[g2]).name))
        return hits

    def grasp_clear(self, side, q, pad=0.03):
        """At the grasp pose the closing fingers/thumb sweep outward: require `pad` clearance to OTHER items
        (furniture/self unchanged). In the sim a thumb ~2 cm from a neighbouring can knocked it over."""
        objs, old = getattr(self, "_objs", []), getattr(self, "_pad", 0.012)
        if not objs:
            return True
        self.set_obstacles(objs, pad)
        try:
            hits = [h for h in self.collisions(side, q)
                    if any(n.startswith("obs_") for n in h) and any(n.startswith(f"{side}_hand") for n in h)]
        finally:
            self.set_obstacles(objs, old)
        if hits:
            self.last_hits = hits
        return not hits

    def path_free(self, side, qs, steps_per_seg=12, **kw):
        """True if every interpolated configuration along the joint path is collision free."""
        for a, b in zip(qs[:-1], qs[1:]):
            for t in np.linspace(0, 1, steps_per_seg):
                h = self.collisions(side, (1 - t) * np.asarray(a) + t * np.asarray(b), **kw)
                if h:
                    self.last_hits = h
                    return False, h
        return True, []
