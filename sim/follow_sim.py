#!/usr/bin/env python3
"""Test cashier/follow.py (human following + lidar obstacle avoidance) in MuJoCo. SIMULATION ONLY.

    python sim/follow_sim.py --seeds 0-9                    # metrics over 10 random rooms
    python sim/follow_sim.py --seeds 3 --video out/videos/follow.mp4

The room has random boxes/pillars; a "person" walks a winding path through it. The G1 is moved kinematically by the
velocity command (on the real robot Unitree's walking controller turns (vx, vy, wz) into steps); legs swing for show.
Lidar = Mid-360-like rays from the head (360 deg x 6 rings, 10 Hz, +-2 cm noise). Person detector = head camera
(87 deg field of view, 6 m range, line of sight, 5 cm noise, 10 % random misses).
"""
import argparse, os
from pathlib import Path

import numpy as np
import mujoco

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cashier.follow import Follower, FollowConfig  # noqa: E402
import json

G1 = ROOT / "sim/third_party/unitree_mujoco/unitree_robots/g1/g1_29dof.xml"
LIDAR_H = 1.20
RINGS = np.radians([-52, -44, -36, -28, -20, -12, -5, 3])   # Mid-360 on the G1 head looks downward
AZ = np.radians(np.arange(0, 360, 3))
ROBOT_R = 0.30


def make_world(seed):
    rng = np.random.default_rng(seed)
    # person path: winding waypoints across a 12 x 8 m room
    wps = [np.array([0.0, 0.0])]
    for i in range(6):
        wps.append(wps[-1] + np.array([rng.uniform(1.5, 2.5), rng.uniform(-2.0, 2.0)]))
        wps[-1][1] = np.clip(wps[-1][1], -3.0, 3.0)
    wps = [np.array([1.2, 0.0])] + wps[1:]
    obstacles = []
    tries = 0
    while len(obstacles) < 14 and tries < 2000:
        tries += 1
        c = np.array([rng.uniform(0.5, 13.0), rng.uniform(-3.8, 3.8)])
        kind = "box" if rng.random() < 0.6 else "cyl"
        size = np.array([rng.uniform(0.15, 0.5), rng.uniform(0.15, 0.5)]) if kind == "box" else np.array([rng.uniform(0.12, 0.3)] * 2)
        r = np.hypot(*size) if kind == "box" else size[0]
        # keep the person's path walkable (0.45 m), keep the start free, do not overlap other obstacles
        dpath = min(seg_dist(c, a, b) for a, b in zip(wps[:-1], wps[1:]))
        if dpath < r + 0.45 or np.hypot(*c) < 1.2 or any(np.hypot(*(c - o[1])) < r + o[3] + 0.3 for o in obstacles):
            continue
        obstacles.append((kind, c, size, r, rng.uniform(0, np.pi)))
    # hard part: a pillar on the inside of every corner - a robot that cuts the corner hits it
    for a, b, c2 in zip(wps[:-2], wps[1:-1], wps[2:]):
        u, v = (a - b) / np.hypot(*(a - b)), (c2 - b) / np.hypot(*(c2 - b))
        bis = u + v
        if np.hypot(*bis) < 0.3:
            continue                                     # nearly straight, no inside
        r = 0.18
        cpos = b + bis / np.hypot(*bis) * (r + 0.42)
        if min(seg_dist(cpos, a1, b1) for a1, b1 in zip(wps[:-1], wps[1:])) >= r + 0.3:
            obstacles.append(("cyl", cpos, np.array([r, r]), r, 0.0))
    return wps, obstacles


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return np.hypot(*(p - (a + t * ab)))


def build(wps, obstacles):
    spec = mujoco.MjSpec.from_file(str(G1))
    for g in spec.geoms:
        g.group = 4                                       # robot geoms invisible to the lidar rays
    spec.option.gravity = [0, 0, 0]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.quality.offsamples = 4
    wb = spec.worldbody
    wb.add_light(pos=[6, 0, 6], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.25, 0.3, 0.35], rgb2=[0.2, 0.24, 0.28], width=300, height=300)
    mat = spec.add_material(name="grid", texrepeat=[12, 12], reflectance=0.1)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], pos=[6, 0, 0], material="grid", group=0)
    for i, (kind, c, size, r, yaw) in enumerate(obstacles):
        b = wb.add_body(name=f"obs{i}", pos=[c[0], c[1], 0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        h = 0.5 + 0.5 * (i % 3)
        if kind == "box":
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[size[0], size[1], h / 2], pos=[0, 0, h / 2], rgba=[0.75, 0.45, 0.2, 1])
        else:
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[size[0], h / 2, 0], pos=[0, 0, h / 2], rgba=[0.6, 0.6, 0.65, 1])
    for w in wps:
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.08, 0.002, 0], pos=[w[0], w[1], 0.002],
                    rgba=[0.3, 0.8, 0.3, 0.6], contype=0, conaffinity=0, group=2)
    pb = wb.add_body(name="person", mocap=True, pos=[1.2, 0, 0])
    pb.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.18, 0.55, 0], pos=[0, 0, 0.8], rgba=[0.2, 0.45, 0.9, 1])
    pb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.12, 0, 0], pos=[0, 0, 1.62], rgba=[0.95, 0.8, 0.65, 1])
    cb = wb.add_body(name="crosser", mocap=True, pos=[0, -6, 0])
    cb.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.18, 0.55, 0], pos=[0, 0, 0.8], rgba=[0.85, 0.2, 0.6, 1])
    cb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.12, 0, 0], pos=[0, 0, 1.62], rgba=[0.95, 0.8, 0.65, 1])
    m = spec.compile()
    return m


def obstacle_clearance(p, obstacles):
    best = np.inf
    for kind, c, size, r, yaw in obstacles:
        d = p - c
        if kind == "cyl":
            best = min(best, np.hypot(*d) - size[0])
        else:
            cy, sy = np.cos(-yaw), np.sin(-yaw)
            q = np.abs([cy * d[0] - sy * d[1], sy * d[0] + cy * d[1]]) - size
            best = min(best, np.hypot(*np.maximum(q, 0)) + min(max(q[0], q[1]), 0))
    return best


def person_path(wps, speed=0.55, pause_every=2, pause=2.0):
    """time -> position along the waypoints, with short pauses."""
    segs, t = [], 0.0
    for i, (a, b) in enumerate(zip(wps[:-1], wps[1:])):
        dur = np.hypot(*(b - a)) / speed
        segs.append((t, t + dur, a, b)); t += dur
        if (i + 1) % pause_every == 0:
            segs.append((t, t + pause, b, b)); t += pause
    def pos(tt):
        for t0, t1, a, b in segs:
            if tt <= t1:
                return a + (b - a) * np.clip((tt - t0) / max(t1 - t0, 1e-9), 0, 1)
        return wps[-1]
    return pos, t


def run(seed, video=None, fps=20, cfg=None, lag=0.0):
    """lag: s between a command and the robot moving by it (real G1: 0.2-0.4 s measured; default 0 = instant)."""
    wps, obstacles = make_world(seed)
    m = build(wps, obstacles)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1000 + seed)
    qadr = {m.joint(i).name: m.jnt_qposadr[i] for i in range(m.njnt)}
    pid = m.body("person").id
    pmocap = m.body_mocapid[pid]
    cmocap = m.body_mocapid[m.body("crosser").id]
    cross_t0 = 12.0                                         # crosses between person and robot every 20 s
    ppos, T = person_path(wps)
    T += 8.0
    fol = Follower(cfg) if cfg is not None else Follower()
    x, y, yaw = -0.2, 0.0, 0.0
    dt = 0.1
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    nray = len(RINGS) * len(AZ)
    geomid = np.zeros(nray, np.int32)
    dist = np.zeros(nray)
    st = dict(collisions=0, min_clear=np.inf, person_min=np.inf, follow_err=[], lost=0, steps=0, states={})
    frames, renderer = ([], mujoco.Renderer(m, 480, 720)) if video else (None, None)
    cam = mujoco.MjvCamera()
    vopt = mujoco.MjvOption()
    vopt.geomgroup[4] = 1                                   # show the robot (hidden from the lidar only)
    phase = 0.0
    person_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == pid}
    hits_w = np.zeros((0, 3))
    for k in range(int(T / dt)):
        t = k * dt
        p = ppos(t)
        d.mocap_pos[pmocap] = [p[0], p[1], 0]
        # crosser: walks sideways across the robot's path, 1.0 m ahead of the robot, at 0.8 m/s
        tc = (t - cross_t0) % 20.0
        if t >= cross_t0 and tc < 9.0:
            if tc < dt:
                cross_base = np.array([x, y]) + 1.6 * np.array([np.cos(yaw), np.sin(yaw)])
                cross_dir = np.array([-np.sin(yaw), np.cos(yaw)])
            cp = cross_base + cross_dir * (-3.6 + 0.8 * tc)
        else:
            cp = np.array([x, y - 8.0])
        d.mocap_pos[cmocap] = [cp[0], cp[1], 0]
        nxt = ppos(t + 0.3)
        hd = np.arctan2(*(nxt - p)[::-1]) if np.hypot(*(nxt - p)) > 1e-3 else None
        if hd is not None:
            d.mocap_quat[pmocap] = [np.cos(hd / 2), 0, 0, np.sin(hd / 2)]
        # robot pose + walking animation
        d.qpos[qadr["floating_base_joint"]:qadr["floating_base_joint"] + 7] = [x, y, 0.79, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        sp = np.hypot(*fol.cmd[:2]) + 0.3 * abs(fol.cmd[2])
        phase += dt * 2 * np.pi * 1.6 * min(sp / 0.3, 1.0)
        a = 0.35 * min(sp / 0.3, 1.0)
        for side, sg in (("left", 1), ("right", -1)):
            s = np.sin(phase) * sg
            d.qpos[qadr[f"{side}_hip_pitch_joint"]] = -0.1 - a * s
            d.qpos[qadr[f"{side}_knee_joint"]] = 0.3 + a * max(s, 0) * 1.5
            d.qpos[qadr[f"{side}_ankle_pitch_joint"]] = -0.2
            d.qpos[qadr[f"{side}_shoulder_pitch_joint"]] = 0.2 + 0.6 * a * s
            d.qpos[qadr[f"{side}_elbow_joint"]] = 1.0
        mujoco.mj_forward(m, d)
        # lidar
        origin = np.array([x, y, LIDAR_H])
        vec = np.array([[np.cos(e) * np.cos(az + yaw), np.cos(e) * np.sin(az + yaw), np.sin(e)] for e in RINGS for az in AZ])
        mujoco.mj_multiRay(m, d, origin, vec.ravel(), groups, 1, -1, geomid, dist, None, nray, 12.0)
        ok = (dist > 0) & (dist < 12.0)
        dn = dist[ok] + rng.normal(0, 0.02, ok.sum())
        hits_w = origin + vec[ok] * dn[:, None]
        rel = hits_w[:, :2] - [x, y]
        c, s_ = np.cos(-yaw), np.sin(-yaw)
        pts = np.c_[c * rel[:, 0] - s_ * rel[:, 1], s_ * rel[:, 0] + c * rel[:, 1], hits_w[:, 2]]
        # person detector (head camera)
        prel = p - [x, y]
        prob = np.array([c * prel[0] - s_ * prel[1], s_ * prel[0] + c * prel[1]])
        dist_p = np.hypot(*prob)
        seen = None
        if dist_p < 6.0 and abs(np.arctan2(prob[1], prob[0])) < np.radians(43) and rng.random() > 0.1:
            to = np.array([p[0], p[1], 1.2]) - origin
            gid = np.zeros(1, np.int32)
            dd = mujoco.mj_ray(m, d, origin, to / np.linalg.norm(to), groups, 1, -1, gid)
            if gid[0] in person_geoms:
                seen = prob + rng.normal(0, 0.05, 2)
        cmd, state = fol.step(pts, seen, t, dt, pose=(x, y, yaw))
        if lag > 0:                                     # the robot executes the command from lag s ago
            queue = st.setdefault("_q", [])
            queue.append(np.array(cmd, float))
            cmd = queue.pop(0) if len(queue) > int(round(lag / dt)) else np.zeros(3)
        # integrate (robot frame velocities -> world)
        x += (np.cos(yaw) * cmd[0] - np.sin(yaw) * cmd[1]) * dt
        y += (np.sin(yaw) * cmd[0] + np.cos(yaw) * cmd[1]) * dt
        yaw += cmd[2] * dt
        clear_static = obstacle_clearance(np.array([x, y]), obstacles) - ROBOT_R
        clear = min(clear_static + ROBOT_R, np.hypot(*(cp - [x, y])) - 0.18) - ROBOT_R
        st["min_clear"] = min(st["min_clear"], clear)
        st["min_clear_static"] = min(st.get("min_clear_static", np.inf), clear_static)
        moving = np.hypot(*cmd[:2]) > 0.05
        if (clear < 0) and moving:                      # robot walked into something (being bumped while stopped is not counted)
            st["collisions"] += 1
            st.setdefault("hit", set()).add("walker" if np.hypot(*(cp - [x, y])) - 0.18 - ROBOT_R < 0 else "obstacle")
        st["person_min"] = min(st["person_min"], dist_p)
        if t > 5:
            st["follow_err"].append(dist_p)
        st["lost"] += seen is None
        st["steps"] += 1
        key = state.split("+")[0]
        st["states"][key] = st["states"].get(key, 0) + 1
        if renderer is not None:
            cam.lookat[:] = [x + 1.0 * np.cos(yaw), y + 1.0 * np.sin(yaw), 0.6]
            cam.distance, cam.elevation = 4.5, -32
            cam.azimuth = np.degrees(yaw) + 20
            renderer.update_scene(d, cam, vopt)
            scn = renderer.scene
            for h in hits_w[hits_w[:, 2] > 0.06][::2]:
                if scn.ngeom >= scn.maxgeom:
                    break
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], h,
                                    np.eye(3).ravel(), np.array([1, 0.15, 0.15, 0.9], np.float32))
                scn.ngeom += 1
            img = renderer.render().copy()
            frames.append((img, f"t={t:4.1f}s  {state}  v={cmd[0]:.2f} m/s  turn={cmd[2]:+.2f}  "
                                f"person {dist_p:.1f} m  clearance {clear:.2f} m"))
    st["final_dist"] = float(np.hypot(*(ppos(T) - [x, y])))
    st["follow_mean"] = float(np.mean(st["follow_err"])) if st["follow_err"] else np.nan
    st["lost_frac"] = st["lost"] / st["steps"]
    del st["follow_err"]
    if video:
        import cv2
        tmp = str(Path(video).with_suffix(".raw.mp4"))
        w = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), int(1 / dt), (720, 480))
        for img, txt in frames:
            f = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.rectangle(f, (0, 0), (720, 30), (0, 0, 0), -1)
            cv2.putText(f, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            w.write(f)
        w.release()
        os.system(f"ffmpeg -loglevel error -y -i {tmp} -c:v libx264 -pix_fmt yuv420p {video} && rm {tmp}")
    return st


TUNE = {  # name: (low, high)
    "follow_dist": (0.8, 1.4), "margin": (0.08, 0.3), "look_ahead": (0.8, 2.0), "slow_dist": (0.7, 1.8),
    "v_max": (0.5, 1.0), "w_max": (0.5, 1.2), "predict": (0.5, 5.0), "lead": (0.0, 1.0),
    "w_free": (0.0, 1.5), "w_turn": (0.0, 0.5), "turn_gain": (0.8, 3.0), "search_w": (0.2, 0.8),
}
PARAMS = ROOT / "sim/follow_params.json"


def load_cfg(path=PARAMS):
    cfg = FollowConfig()
    if Path(path).exists():
        for k, v in json.load(open(path)).items():
            setattr(cfg, k, v)
    return cfg


def score(st):
    """Higher is better: never touch anything, stay with the person, keep them in view."""
    return (-10.0 * min(st["collisions"], 5) - 2.0 * max(st["final_dist"] - 1.5, 0) - 1.0 * abs(st["follow_mean"] - 1.4)
            - 3.0 * st["lost_frac"] + 1.0 * min(st["min_clear"], 0.2))


def _eval(args):
    x, seed = args
    cfg = FollowConfig()
    for k, v in zip(TUNE, x):
        setattr(cfg, k, float(v))
    return score(run(seed, cfg=cfg))


def train(iters, pop, train_seeds, workers):
    from multiprocessing import Pool
    lo = np.array([v[0] for v in TUNE.values()]); hi = np.array([v[1] for v in TUNE.values()])
    base = FollowConfig()
    mu = np.array([getattr(base, k) for k in TUNE]); sd = (hi - lo) * 0.25
    rng = np.random.default_rng(0)
    best, best_r = mu.copy(), -1e9
    with Pool(workers) as pool:
        for it in range(iters):
            X = np.clip(mu + sd * rng.standard_normal((pop, len(mu))), lo, hi)
            X[0] = best
            R = np.array(pool.map(_eval, [(x, s) for x in X for s in train_seeds])).reshape(pop, -1).mean(1)
            el = np.argsort(R)[-max(3, pop // 5):]
            mu, sd = X[el].mean(0), np.maximum(X[el].std(0), (hi - lo) * 0.03)
            if R.max() > best_r:
                best_r, best = R.max(), X[R.argmax()].copy()
            print(f"iter {it:2d}: best {R.max():7.3f}  mean {R.mean():7.3f}  (default settings {R[0] if it == 0 else float('nan'):7.3f})", flush=True)
    json.dump({k: round(float(v), 4) for k, v in zip(TUNE, best)}, open(PARAMS, "w"), indent=1)
    print("saved", PARAMS, json.load(open(PARAMS)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--train-seeds", default="100-111")
    ap.add_argument("--defaults", action="store_true", help="ignore sim/follow_params.json")
    ap.add_argument("--video", default="")
    a = ap.parse_args()
    if a.train:
        l2, _, h2 = a.train_seeds.partition("-")
        train(a.iters, a.pop, list(range(int(l2), int(h2 or l2) + 1)), max(1, (os.cpu_count() or 2) - 2))
        return
    cfg = None if a.defaults else load_cfg()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    tot = dict(coll=0, ok=0)
    for s in seeds:
        st = run(s, a.video if a.video and len(seeds) == 1 else None, cfg=cfg)
        reached = st["final_dist"] < 2.0
        tot["coll"] += st["collisions"] > 0
        tot["ok"] += reached and st["collisions"] == 0
        print(f"seed {s}: collisions {st['collisions']:3d}  min clearance {st['min_clear']:5.2f} m  closest to person "
              f"{st['person_min']:.2f} m  mean follow dist {st['follow_mean']:.2f} m  person lost {st['lost_frac'] * 100:4.1f}%  "
              f"end gap {st['final_dist']:.2f} m  hit {sorted(st.get('hit', []))}  states {st['states']}", flush=True)
    n = len(seeds)
    print(f"SUMMARY: {tot['ok']}/{n} rooms followed to the end without touching anything; rooms with a collision: {tot['coll']}/{n}")


if __name__ == "__main__":
    main()
