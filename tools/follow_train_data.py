#!/usr/bin/env python3
"""Training data for following from Insta360 follow recordings.

    python tools/follow_train_data.py recordings/20261211_212122 recordings/20261211_212457 [--old DAYS ...]

out/follow_train/recordings/<session>/   cycles.jsonl + lidar only (no pictures). For the new sessions "person" is what
    today's tracker gives (tools/replay_insta.py "motion"), not the losses of the old code, so the walking settings are
    tuned on the person the robot will really see: tools/replay_avoid.py, tools/tune_avoid.py --data out/follow_train/recordings
out/follow_train/reid.pkl                crops for tools/train_reid.py --crops: the followed person is ONE identity over
    each session (not cut in many tracks), everyone else in the same picture a sure negative
"""
import argparse
import collections
import glob
import json
import os
import pickle
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import replay_insta as RI  # noqa: E402
from cashier.recording import Recording  # noqa: E402

OUT = os.path.join(ROOT, "out", "follow_train")


def write_session(src, cyc):
    d = os.path.join(OUT, "recordings", os.path.basename(src.rstrip("/")))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "cycles.jsonl"), "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in cyc)
    shutil.copy(os.path.join(src, "meta.json"), d)
    for z in glob.glob(os.path.join(src, "lidar_*.npz")):
        shutil.copy(z, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new", nargs="+")
    ap.add_argument("--old", nargs="*", default=[], help="older session patterns with their recorded person, e.g. 20261201*")
    ap.add_argument("--min-cycles", type=int, default=150, help="old sessions: following cycles needed")
    a = ap.parse_args()
    import cv2
    from cashier.reid import crops
    DD = RI.detect(a.new)
    X, key, T, S, neg = [], [], [], [], set()
    for s in a.new:
        name = os.path.basename(s.rstrip("/"))
        R, D = Recording(s), DD[name]
        cyc = list(R.cycles())
        gt = RI.truth(D, cyc, R)
        tr = {}
        RI.replay(D, gt, cyc, R, "motion", 0.26, 0.22, track=tr)
        had = sum(c["person"] is not None for c in cyc if c["active"])
        for c in cyc:
            if c["t"] in tr:
                c["person_live"], c["person"] = c["person"], tr[c["t"]]
        write_session(s, cyc)
        print("%s: person in %d -> %d of %d following cycles" % (
            name, had, sum(c["person"] is not None for c in cyc if c["active"]), sum(c["active"] for c in cyc)))
        # others: boxes linked by overlap
        tracks, nxt = [], 0
        for (t, P), g in zip(D, gt):
            if not P:
                continue
            ids = []
            for i, p in enumerate(P):
                if i == g:
                    ids.append("followed"); continue
                best = [(RI_iou(p["box"], b), k) for b, k, tk in tracks if t - tk < 0.6 and k not in ids]
                v, k = max(best) if best else (0, None)
                if v < 0.3:
                    k, nxt = "other%d" % nxt, nxt + 1
                ids.append(k)
            tracks = [q for q in tracks if t - q[2] < 0.6 and q[1] not in ids] + \
                     [(p["box"], k, t) for p, k in zip(P, ids) if k != "followed"]
            if g is None and len(P) > 0:
                continue                                    # the followed person may be among them: no sure labels
            im = cv2.imread(os.path.join(s, "images", "%d_ic.jpg" % round(t * 1000)))
            for c, k in zip(crops(im, [p["box"] for p in P], pad=0.10), ids):
                X.append(c); key.append((name, k)); T.append(t); S.append(name)
            for i in ids:
                for j in ids:
                    if i != j:
                        neg.add(((name, i), (name, j)))
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(X=X, key=key, T=np.array(T), neg=neg, sessions=S), open(os.path.join(OUT, "reid.pkl"), "wb"))
    n = collections.Counter(k for _, k in key)
    print("re-ID: %d crops, %d of the followed person, %d of others in %d tracks, %d sure pairs" % (
        len(X), n["followed"], len(X) - n["followed"], len(n) - 1, len(neg) // 2))
    for pat in a.old:
        for s in sorted(glob.glob(os.path.join(ROOT, "recordings", pat))):
            if not os.path.exists(os.path.join(s, "cycles.jsonl")) or os.path.basename(s) in DD:
                continue
            try:
                cyc = list(Recording(s).cycles())
            except (OSError, ValueError):
                continue
            if sum(bool(c.get("active") and c.get("go") and c.get("person")) for c in cyc) >= a.min_cycles:
                write_session(s, cyc)


def RI_iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(0.0, w) * max(0.0, h)
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


if __name__ == "__main__":
    main()
