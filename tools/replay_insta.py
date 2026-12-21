#!/usr/bin/env python3
"""Replay the person tracker (tools/follow_real.py Target) on follow recordings with the Insta360 camera and score it.

    python tools/replay_insta.py recordings/20261211_212122 [...] [--sheet out/insta_gt.jpg]

1. The robot's pose model + re-ID on every stored 360 picture (cached in out/insta_det/<session>.pkl).
2. Who was followed: the person in front at the start, then the 360 detections that look like them (re-ID) - check
   the sheet (green = the followed person).
3. Target runs on the recorded head-camera people, lidar and odometry, with the 360 people arriving as on the robot:
   --period s between results, --lat s old when they arrive. "right" = within 0.6 m of the followed person.
Measured on the robot 2026-12-11 while following: 3.5-4.3 results/s and only 26 % of the cycles had one, because results
older than 0.3 s are thrown away. "now" is that rule, "motion" keeps them up to 0.8 s moved by the odometry.
"""
import argparse
import bisect
import contextlib
import glob
import io
import math
import os
import pickle
import sys
import threading

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
os.environ["YOLO_OFFLINE"] = "True"
import follow_real as FR  # noqa: E402
from cashier.insta_people import InstaPeople  # noqa: E402
from cashier.recording import Recording  # noqa: E402


def detect(sessions, reid="osnet_x1_0"):
    """{session: [(t, [person dict + emb])]}"""
    out, ip, rid = {}, None, None
    os.makedirs(os.path.join(ROOT, "out", "insta_det"), exist_ok=True)
    for s in sessions:
        name = os.path.basename(s.rstrip("/"))
        pk = os.path.join(ROOT, "out", "insta_det", name + ".pkl")
        if os.path.exists(pk):
            out[name] = pickle.load(open(pk, "rb"))
            continue
        import cv2
        from cashier.reid import ReID
        if ip is None:
            ip = InstaPeople(type("C", (), {"eq_frame": lambda s: None})(), os.path.join(ROOT, "models", "yolo11n-pose.pt"))
            ip.imgsz = (384, 1280)
            rid = ReID(reid)
        D = []
        for f in sorted(glob.glob(os.path.join(s, "images", "*_ic.jpg"))):
            im = cv2.imread(f)
            if im is None:
                continue
            P = ip.detect(im)
            for p, e in zip(P, rid.embed(im, [p["box"] for p in P]) if P else []):
                p["emb"] = p["upper"] = e
            D.append((int(os.path.basename(f).split("_")[0]) / 1000.0, P))
        pickle.dump(D, open(pk, "wb"))
        out[name] = D
        print(name, len(D), "pictures", flush=True)
    return out


def truth(D, cyc, R, thr=0.45):
    """per picture: index of the followed person or None. Look = mean re-ID vector, learned from the person the robot
    had at the start and refined twice over the session."""
    loc = InstaPeople.__new__(InstaPeople)
    T = [c["t"] for c in cyc]
    ref = []
    for t, P in D:
        c = cyc[min(bisect.bisect_left(T, t), len(cyc) - 1)]
        pts = R.lidar(c["t"])
        for p in P:
            p["xy_l"], p["src_l"] = loc.locate(p, pts) if len(pts) else (p["xy"], p["src"])
        if c["person"] and c["person_src"] == "camera" and len(ref) < 20:
            q = [p for p in P if p["xy_l"] is not None and np.hypot(*(p["xy_l"] - np.array(c["person"]))) < 0.5]
            if len(q) == 1:
                ref.append(q[0]["emb"])
    m = np.mean(ref, 0)
    for _ in range(2):
        got = []
        for _, P in D:
            d = [FR.emb_distance(p["emb"], m) for p in P]
            if d and min(d) < thr:
                got.append(P[int(np.argmin(d))]["emb"])
        m = np.mean(got, 0)
    gt = []
    for _, P in D:
        d = sorted((FR.emb_distance(p["emb"], m), i) for i, p in enumerate(P))
        gt.append(d[0][1] if d and d[0][0] < 0.5 else None)
    return gt


def replay(D, gt, cyc, R, mode, period, lat, track=None, **kw):
    FR.hist_distance = lambda h, a: h if np.isscalar(h) else 0.0           # the recorded distance to the live model
    T = FR.Target(reid_thr=0.535, top_metric="emb", **dict(dict(top_thr=0.55, top_loose=0.55, top_relock_thr=0.45,
                  top_margin=0.08, top_anywhere=True, top_cont=0.65, top_cont_alone=2.0), **kw))
    Td = [t for t, _ in D]
    t_next, cur = 0.0, None
    ip = InstaPeople.__new__(InstaPeople)
    ip.lock, ip.past, ip.lidar_pts = threading.Lock(), [], None
    n = dict(right=0, wrong=0, none=0, gt=0, fresh=0, cyc=0)
    gone, longest = 0.0, 0.0
    first = True
    for c in cyc:
        t, pose = c["t"], c["pose"]
        if not c["active"] or pose is None:
            continue
        while t - lat >= t_next:                            # the detector takes the newest picture every `period`
            i = bisect.bisect_right(Td, max(t_next, t - lat - period)) - 1
            if i >= 0:
                cur = i
            t_next = max(t_next + period, t - lat - period + 1e-3)
        pts, top = R.lidar(t), []
        ip.remember(t, pose, pts)
        if cur is not None:
            age = t - Td[cur]
            n["age"] = n.get("age", 0.0) + age
            if mode == "now":
                top = [dict(p, xy=np.asarray(p["xy_l"], float)) for p in D[cur][1] if p["xy_l"] is not None] if age < 0.3 else []
            else:                                           # the robot's own code
                ip.people, ip.stamp = D[cur][1], Td[cur]
                top = ip.people_now(t, pose)[0]
        n["fresh"] += bool(top); n["cyc"] += 1
        ppl = [(p["id"], np.array(p["xy"], float), p.get("box"), p.get("conf"), d if d is not None else 0.0)
               for p, d in zip(c["people"], c["target_app_dist"] or [0.0] * len(c["people"]))]
        j = min(bisect.bisect_left(Td, t), len(Td) - 1)
        g = None
        if gt[j] is not None and abs(Td[j] - t) < 0.15 and D[j][1][gt[j]]["xy_l"] is not None:
            g = np.asarray(D[j][1][gt[j]]["xy_l"], float)
        if first and g is not None:
            T.prefer, first = (g, t + 4.0), False
        with contextlib.redirect_stdout(io.StringIO()):
            xy = T.update(ppl, pose, t, pts, top=top)
        T.events.clear()
        if track is not None:
            track[t] = None if xy is None else [round(float(v), 4) for v in xy]
        if g is None:
            continue
        n["gt"] += 1
        k = "none" if xy is None else "right" if np.hypot(*(xy - g)) < (0.6 if np.hypot(*g) < 2 else 0.9) else "wrong"
        n[k] += 1
        gone = 0.0 if k == "right" else gone + 1 / 15.0
        longest = max(longest, gone)
    n["longest_s"] = longest
    return n


def sheet(sessions, DD, GT, path):
    import cv2
    T = []
    for s in sessions:
        name = os.path.basename(s.rstrip("/"))
        for i in np.linspace(3, len(DD[name]) - 3, 20).astype(int):
            t, P = DD[name][i]
            im = cv2.imread(os.path.join(s, "images", "%d_ic.jpg" % round(t * 1000)))
            if im is None:
                continue
            for k, p in enumerate(P):
                b = p["box"].astype(int)
                cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 230, 0) if k == GT[name][i] else (0, 0, 255), 8)
            T.append(cv2.resize(im[300:1250, 680:2200], (384, 240)))
    T += [np.zeros_like(T[0])] * (-len(T) % 5)
    cv2.imwrite(path, np.vstack([np.hstack(T[i:i + 5]) for i in range(0, len(T), 5)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--sheet")
    ap.add_argument("--period", type=float, default=0.26)
    ap.add_argument("--lat", type=float, default=0.22)
    a = ap.parse_args()
    DD, GT = detect(a.sessions), {}
    for s in a.sessions:
        name = os.path.basename(s.rstrip("/"))
        R = Recording(s)
        cyc = list(R.cycles())
        GT[name] = truth(DD[name], cyc, R)
        print("== %s: followed person in %d of %d pictures" % (name, sum(g is not None for g in GT[name]), len(GT[name])))
        for label, mode, per, lat in (("now", "now", a.period, a.lat), ("motion", "motion", a.period, a.lat),
                                      ("now, 10/s", "now", 0.1, 0.12), ("motion, 10/s", "motion", 0.1, 0.12)):
            r = replay(DD[name], GT[name], cyc, R, mode, per, lat)
            f = 100.0 / max(1, r["gt"])
            print("  %-13s 360 result in %3.0f %% of cycles | right %5.1f %%  wrong %4.1f %%  nobody %4.1f %% | longest without "
                  "%.1f s" % (label, 100 * r["fresh"] / r["cyc"], f * r["right"], f * r["wrong"], f * r["none"], r["longest_s"]))
        live = [c for c in cyc if c["active"]]
        print("  live on the robot: 360 result in %.0f %%, nobody %.0f %%" % (
            100 * np.mean([bool(c["top_people"]) for c in live]), 100 * np.mean([c["person"] is None for c in live])))
    if a.sheet:
        sheet(a.sessions, DD, GT, a.sheet)


if __name__ == "__main__":
    main()
