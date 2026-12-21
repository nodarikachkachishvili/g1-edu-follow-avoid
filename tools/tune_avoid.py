#!/usr/bin/env python3
"""Tune the real robot's avoidance settings (tools/follow_real.py robot_config) on ALL CPU cores.

    python tools/tune_avoid.py [--iters 8] [--pop 12]       -> out/tune_avoid.json (best + every candidate)
    python tools/tune_avoid.py --check out/tune_avoid.json  -> current vs best on 240 held-out rooms + replay

Each candidate is scored on two things together:
  * replay (tools/replay_avoid.py) of all recorded sessions: share of the cycles in which the person was tracked and
    beyond the follow distance that the planner lets it walk (open loop: the recorded inputs)
  * MuJoCo follow_sim (sim/follow_sim.py), 80 random rooms, closed loop, with the real robot's 0.4 s command delay
    and the same delay compensation as follow_real.py: touching a box / pillar = rejected; static clearance and
    keeping up with the person count; a contact with the scripted crossing walker costs a lot
    (W_WALKER) and a candidate with more walker-contact rooms than the current settings is pushed out
Only the robot's settings change; cashier/follow.py defaults (the simulator's tuning) stay.
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "sim")):
    sys.path.insert(0, p)
os.environ.setdefault("MUJOCO_GL", "egl")

# name: (low, high, integer)
SPACE = {"slow_dist": (0.6, 1.2, False), "stop_dist": (0.40, 0.55, False), "front_cone": (20.0, 45.0, False),
         "w_free": (0.5, 2.0, False), "look_ahead": (1.0, 2.2, False), "margin": (0.12, 0.25, False),
         "min_pts": (2, 6, True), "yield_dist": (1.0, 2.0, False), "yield_hold": (0.3, 1.2, False),
         "gap_gain": (1.0, 2.5, False), "w_turn": (0.0, 0.4, False)}
if os.environ.get("TUNE_SPACE") == "walk":   # 2026-11-27: what keeps it from walking (replay_avoid breakdown)
    SPACE.update({"acc": (0.6, 1.6, False), "move_min_pts": (15, 60, True), "yield_cycles": (1, 4, True),
                  "yield_skip_person": (1.0, 1.6, False), "stop_mem_r": (0.2, 1.0, False),
                  "stop_margin": (0.0, 0.12, False), "map_memory": (0.6, 1.0, False)})
# front_cone <= 45: the pushed gantry's posts sit at ~55 deg (live runs 2026-11-25)
LAG = 0.4
FOCUS = os.environ.get("TUNE_FOCUS", "").split()     # these sessions count as much as all the others together
ROOMS = list(range(200, 200 + int(os.environ.get("TUNE_ROOMS", "120"))))
OUT = os.environ.get("TUNE_OUT", "tune_avoid")   # search rooms (held-out 1000+ never)
HELD_OUT = list(range(int(os.environ.get("TUNE_HELD_START", "1000")), int(os.environ.get("TUNE_HELD_START", "1000")) + int(os.environ.get("TUNE_HELD", "240"))))   # --check: never used in the search (480: walker counts are noisy at 240)
W_WALKER = float(os.environ.get("TUNE_WALKER", "3.0"))
W_END, W_LOST, W_CLEAR = (float(v) for v in os.environ.get("TUNE_W", "0.3,0.5,0.5").split(","))  # score weights                          # score per share of rooms with a walker contact (1 room of 120 = -2.5 % walk)


def make_cfg(params):
    import follow_real as FR
    import replay_avoid as RA
    cfg = FR.robot_config(RA.ARGS)
    for k, v in params.items():
        setattr(cfg, k, int(round(v)) if SPACE.get(k, (0, 0, False))[2] else float(v))
    return cfg


def task(arg):
    kind, ci, params, item = arg
    import warnings
    warnings.filterwarnings("ignore")
    if kind == "replay":
        import replay_avoid as RA
        r, n, _ = RA.replay([item], dict(cfg={k: (int(round(v)) if SPACE.get(k, (0, 0, False))[2] else v) for k, v in params.items()}))
        return kind, ci, dict(walk=r["walking"], n=n, focus=os.path.basename(item) in FOCUS)
    import follow_sim as FS
    import follow_real as FR
    from cashier.follow import Follower

    class LagFollower(Follower):                 # follow_real.py: plan with the person where they will be after LAG
        def step(self, pts, person, t, dt, pose=None):
            pts = np.asarray(pts).reshape(-1, 3)
            pts = pts[pts[:, 2] >= FR.PLAN_Z_MIN]              # the robot plans without points below 12 cm
            if person is not None:
                r = float(np.hypot(*person))
                person = np.asarray(person) * max(r - max(self.cmd[0], 0.0) * LAG, 0.05) / max(r, 1e-6)
            return super().step(pts, person, t, dt, pose)
    FS.Follower = LagFollower
    st = FS.run(item, cfg=make_cfg(params), lag=LAG)
    hit = st.get("hit", set())
    return kind, ci, dict(obstacle_hit="obstacle" in hit, walker_hit="walker" in hit,
                          clear=float(st.get("min_clear_static", 9)), end_ok=bool(st["final_dist"] < 2.0),
                          lost=float(st["lost_frac"]))


def evaluate(pool, cands, sessions, rooms=ROOMS, walker_cap=None):
    jobs = [("replay", i, c, s) for i, c in enumerate(cands) for s in sessions] + \
           [("sim", i, c, r) for i, c in enumerate(cands) for r in rooms]
    out = [dict(walk=0, n=0, fw=0, fn=0, sims=[]) for _ in cands]
    for kind, ci, r in pool.imap_unordered(task, jobs, chunksize=2):
        if kind == "replay":
            k = ("fw", "fn") if r["focus"] else ("walk", "n")
            out[ci][k[0]] += r["walk"]; out[ci][k[1]] += r["n"]
        else:
            out[ci]["sims"].append(r)
    res = []
    for o in out:
        S = o["sims"]
        old, new = o["walk"] / max(o["n"], 1), o["fw"] / max(o["fn"], 1)
        m = dict(walk=new if not o["n"] else old if not o["fn"] else 0.5 * old + 0.5 * new, walk_old=old, walk_new=new,
                 obstacle_rooms=sum(s["obstacle_hit"] for s in S),
                 walker_rooms=sum(s["walker_hit"] for s in S), end_ok=np.mean([s["end_ok"] for s in S]),
                 clear_p10=float(np.percentile([s["clear"] for s in S], 10)), lost=np.mean([s["lost"] for s in S]))
        m["score"] = (m["walk"] + W_END * m["end_ok"] - W_LOST * m["lost"] + W_CLEAR * min(m["clear_p10"], 0.15)
                      - 1.0 * m["obstacle_rooms"] - W_WALKER * m["walker_rooms"] / max(len(S), 1))
        if walker_cap is not None and m["walker_rooms"] > walker_cap:      # never worse than the robot's settings
            m["score"] -= 1.0 + 0.1 * (m["walker_rooms"] - walker_cap)
        res.append(m)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--check", default=None, help="json file with params: compare to the current settings on the "
                    "held-out rooms + replay")
    ap.add_argument("--data", default=os.path.join(ROOT, "recordings"), help="folder with the sessions "
                    "(tools/follow_train_data.py: out/follow_train/recordings)")
    ap.add_argument("--hold", nargs="*", default=[], help="sessions never used in the search; --check scores only these")
    ap.add_argument("--out", default=None, help="json to write (default out/tune_avoid*.json)")
    a = ap.parse_args()
    import follow_real as FR
    import replay_avoid as RA
    sessions = sorted(glob.glob(os.path.join(a.data, "2*")))
    held = [s for s in sessions if os.path.basename(s) in a.hold]
    sessions = held if a.check and held else [s for s in sessions if s not in held]
    print(f"{len(sessions)} sessions, {len(held)} held out, {a.workers} workers", flush=True)
    base_cfg = FR.robot_config(RA.ARGS)
    base = {k: float(getattr(base_cfg, k)) for k in SPACE}
    if base.get("stop_mem_r", 0) < 0:
        base["stop_mem_r"] = float(base_cfg.memory_radius)      # same behaviour, inside the search range
    lo = np.array([SPACE[k][0] for k in SPACE]); hi = np.array([SPACE[k][1] for k in SPACE])
    mu = np.array([base[k] for k in SPACE]); sd = (hi - lo) * 0.25
    rng = np.random.default_rng(0)
    hist = []
    t0 = time.time()
    if a.check:
        cand = json.load(open(a.check))
        cand = cand.get("best", cand).get("params", cand)
        with Pool(a.workers) as pool:
            R = evaluate(pool, [base, cand], sessions, HELD_OUT)
        for name, r in zip(("current", "candidate"), R):
            print(f"{name:10s} walk {r['walk'] * 100:.1f}%  obstacle rooms {r['obstacle_rooms']}  walker rooms "
                  f"{r['walker_rooms']}/{len(HELD_OUT)}  end ok {r['end_ok'] * 100:.1f}%  clear p10 {r['clear_p10']:.3f}"
                  f"  lost {r['lost'] * 100:.1f}%")
        print(json.dumps(cand, indent=1))
        return
    with Pool(a.workers) as pool:
        r0 = evaluate(pool, [base], sessions)[0]
        hist.append(dict(params=base, **r0))
        print(f"current robot settings: {json.dumps({k: round(v, 3) for k, v in base.items()})}\n  -> {r0}", flush=True)
        best = hist[0]
        for it in range(a.iters):
            X = np.clip(mu + sd * rng.standard_normal((a.pop, len(SPACE))), lo, hi)
            X[0] = mu
            cands = [{k: float(x) for k, x in zip(SPACE, row)} for row in X]
            R = evaluate(pool, cands, sessions, walker_cap=r0["walker_rooms"])
            for c, r in zip(cands, R):
                hist.append(dict(params=c, **r))
            order = np.argsort([-r["score"] for r in R])
            el = X[order[:4]]
            mu = 0.7 * el.mean(0) + 0.3 * mu
            sd = np.maximum(0.7 * el.std(0) + 0.3 * sd * 0.7, (hi - lo) * 0.03)
            ib = order[0]
            if R[ib]["score"] > best["score"]:
                best = dict(params=cands[ib], **R[ib])
            print(f"iter {it + 1}: best of gen walk {R[ib]['walk'] * 100:.1f}% obstacle rooms {R[ib]['obstacle_rooms']} "
                  f"clear p10 {R[ib]['clear_p10']:.2f} end ok {R[ib]['end_ok'] * 100:.0f}% lost {R[ib]['lost'] * 100:.0f}% "
                  f"| overall best score {best['score']:.3f} ({time.time() - t0:.0f} s)", flush=True)
            json.dump(dict(best=best, current=hist[0], history=hist), open(a.out or os.path.join(ROOT, "out", OUT + ".json"), "w"),
                      indent=1, default=float)
    print("BEST", json.dumps(best, default=float, indent=1))


if __name__ == "__main__":
    main()
