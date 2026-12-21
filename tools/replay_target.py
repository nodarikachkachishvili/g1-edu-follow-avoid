#!/usr/bin/env python3
"""Replay the robot's person tracker (tools/follow_real.py Target) on cached two-camera recordings and score it.

    python tools/fusion_cache.py recordings/2026...  (-> out/fusion/dets.pkl; copy it, e.g. dets_1126.pkl)
    python tools/replay_target.py --dets out/fusion/dets_1126.pkl [--variant name=value ...]

Who is who: tools/eval_fusion.py make_labels (upper-body brightness of top-camera tracks; check out/fusion/labels.jpg).
The followed person = majority label of the first 30 tracked frames per session. Per frame in which the followed
person is seen by either camera: right / wrong / nobody, by distance. "lost while in view" = frames with nobody
tracked although the head camera saw exactly one person (the followed one) - the robot stopped and searched there.
Variants: any Target(...) keyword, e.g. --variant veto_min=1.3 top_veto=False
"""
import argparse
import contextlib
import io
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import eval_fusion as E  # noqa: E402
import follow_real as FR  # noqa: E402
from cashier.fusion import lidar_ok, load_top_mount  # noqa: E402

BINS = ((0, 1.2, "< 1.2 m"), (1.2, 1.8, "1.2-1.8 m"), (1.8, 3.0, "1.8-3 m"), (3.0, 6.0, "3-6 m"))


def run(F, reid_thr, kw, lidar_min=3, rule="blocked", dump=None):
    res = {b[2]: dict(right=0, wrong=0, none=0) for b in BINS}
    lost_in_view, one_in_view, switches = 0, 0, 0
    for s in sorted({f["session"] for f in F}):
        fr = sorted([f for f in F if f["session"] == s and "pose" in f], key=lambda f: f["t"])
        T = FR.Target(reid_thr=reid_thr, **{k: v for k, v in kw.items() if not k.startswith("_")})
        rt = E.RobotTracker(reid_thr)
        locked, first, prev = None, [], None
        for f in fr:
            head = [h for h in f["head"] if h["ok"]]
            if kw.get("_head_confirm"):                  # failed the head checks, but top camera + lidar see a person there
                from cashier.fusion import lidar_support
                head += [h for h in f["head"] if not h["ok"] and any(
                    np.hypot(*(t["xy"] - h["xy"])) < 0.5 and (lidar_support(f["lidar"], t["xy"]) or 0) >= 3 for t in f["top"])]
            out = rt.step(f["t"], head, [], pose=f["pose"] if kw.get("_world_ids") else None)
            people = [(i, np.asarray(xy), p["h"]["box"], p["h"]["conf"], p["h"]["legs"]) for i, xy, p in out]
            up = "emb" if kw.get("top_metric") == "emb" else "upper_lab"
            if rule == "blocked":
                top = [dict(xy=t["xy"], upper=t[up]) for t in f["top"] if lidar_ok(f["lidar"], t["xy"])]
            else:
                top = [dict(xy=t["xy"], upper=t[up]) for t in f["top"] if (t.get("lidar_n") or 0) >= lidar_min]
            with contextlib.redirect_stdout(io.StringIO()):
                xy = T.update(people, f["pose"], f["t"], np.asarray(f["lidar"], np.float64), top=top)
            truth = [(t["xy"], t.get("gt")) for t in f["top"] if t.get("gt") is not None] + \
                    [(h["xy"], h.get("gt")) for h in head if h.get("gt") is not None]
            lab = None
            if xy is not None and truth:
                d = [np.hypot(*(np.asarray(p) - xy)) for p, _ in truth]
                if min(d) < 0.7:
                    lab = truth[int(np.argmin(d))][1]
            if locked is None:
                if lab is not None:
                    first.append(lab)
                if len(first) >= 30:
                    locked = max(set(first), key=first.count)
                continue
            if lab is not None and prev is not None and lab != prev:
                switches += 1
            if lab is not None:
                prev = lab
            mine = [p for p, g in truth if g == locked]
            if not mine:
                continue
            if len(head) == 1 and head[0].get("gt") == locked:
                one_in_view += 1
                lost_in_view += xy is None
            r = min(np.hypot(*p) for p in mine)
            b = next((name for lo, hi, name in BINS if lo <= r < hi), None)
            if b is None:
                continue
            res[b]["right" if lab == locked else ("wrong" if lab is not None else "none")] += 1
            if dump is not None and lab is not None:
                cand = [t for t in f["top"] if np.hypot(*(t["xy"] - xy)) < 0.7]
                ref = [t for t in f["top"] if t.get("gt") == locked]
                if cand:
                    dump.append((lab == locked, b, f["session"], cand[0]["crop"], ref[0]["crop"] if ref else None, f["t"], T.src + ("/" + T.how if T.src == "top" else ""), getattr(T, "how_info", None) if T.src == "top" else None))
    return res, lost_in_view, one_in_view, switches


def report(name, out):
    res, lost, one, sw = out
    tot = dict(right=0, wrong=0, none=0)
    print(f"\n{name}")
    for b, r in res.items():
        n = max(sum(r.values()), 1)
        for k in tot:
            tot[k] += r[k]
        print(f"  person {b:10s}: right {r['right'] / n * 100:5.1f}%  wrong {r['wrong'] / n * 100:5.1f}%  "
              f"nobody {r['none'] / n * 100:5.1f}%   ({n} frames)")
    n = max(sum(tot.values()), 1)
    print(f"  all            : right {tot['right'] / n * 100:5.1f}%  wrong {tot['wrong'] / n * 100:5.1f}%  "
          f"nobody {tot['none'] / n * 100:5.1f}%  | lost while alone in the head camera {lost}/{one} "
          f"({lost / max(one, 1) * 100:.1f}%) | person switches {sw}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", nargs="+", default=[os.path.join(ROOT, "out", "fusion", "dets.pkl")])
    ap.add_argument("--mount", help="yaw,x,y of the top camera for these recordings (default config/top_camera.json)")
    ap.add_argument("--lidar-min", type=int, default=3, help="variant: lidar points a top-camera person needs (0 = no check)")
    ap.add_argument("--blocked-rule", action="store_true", help="variant: cashier/fusion.lidar_ok (glass in front) instead")
    ap.add_argument("--reid", help="attach learned re-ID vectors (tools/eval_reid_models.py cache) as det['emb']")
    ap.add_argument("--dump", help="sheet of 'wrong' frames (jpg): tracked crop | followed person's crop")
    ap.add_argument("--variant", nargs="*", default=[], help="Target keyword=value (several = one variant)")
    ap.add_argument("--sessions", nargs="*", help="only these sessions (e.g. held out of re-ID training)")
    ap.add_argument("--ids", help="person labels from tools/label_people.py (days with many people) instead of the "
                    "2-way shirt brightness")
    a = ap.parse_args()
    import json
    thr = json.load(open(os.path.join(ROOT, "config", "follow_reid.json")))["reid_threshold"]
    for path in a.dets:
        F = pickle.load(open(path, "rb"))
        if a.reid:
            F = sorted(F, key=lambda f: (f["session"], f["t"]))        # the order eval_reid_models.py embedded in
            from eval_reid_models import embed_all
            tag = a.reid.replace("@", "_").replace("/", "_").replace(".pth", "")
            H, Tp = embed_all(F, a.reid, os.path.join(ROOT, "out", "reid", f"emb_{os.path.basename(path)[:-4]}_{tag}.npz"))
            k = 0
            for f in F:
                for t in f["top"]:
                    t["emb"] = Tp[k]; k += 1
        if a.sessions:                                    # after the vectors: their cache covers the whole file
            F = [f for f in F if f["session"] in a.sessions]
        with contextlib.redirect_stdout(io.StringIO()):
            mount = load_top_mount()
            if a.mount:
                mount = dict(zip(("yaw", "x", "y"), map(float, a.mount.split(","))))
            E.make_labels(F, mount)
        if a.ids:
            from label_people import apply_ids
            apply_ids(F, json.load(open(a.ids)))
        E.poses(F)
        report(f"{os.path.basename(path)}: robot code now", run(F, thr, {}))
        if a.lidar_min != 3:
            report(f"{os.path.basename(path)}: no glass/lidar check" if a.lidar_min == 0 else f"lidar_min {a.lidar_min}",
                   run(F, thr, {}, a.lidar_min, rule="support"))
        if a.blocked_rule:
            report(f"{os.path.basename(path)}: reject only with something solid in front (lidar_ok)",
                   run(F, thr, {}, rule="blocked"))
        if a.variant:
            kw = {k: eval(v) for k, v in (x.split("=", 1) for x in a.variant)}
            D = [] if a.dump else None
            report(f"{os.path.basename(path)}: {kw}", run(F, thr, kw, dump=D))
            if D:
                import cv2
                W = [d for d in D if not d[0]]
                W = W[::max(1, len(W) // 30)][:30]
                rows = [np.hstack([w[3], w[4] if w[4] is not None else np.zeros_like(w[3])]) for w in W]
                cv2.imwrite(a.dump, np.vstack([np.hstack(rows[i:i + 6] + [np.zeros_like(rows[0])] * (6 - len(rows[i:i + 6])))
                                               for i in range(0, len(rows), 6)]))
                print(f"  {len(W)} 'wrong' frames -> {a.dump} (pairs: tracked | the followed person in that frame)")
                pickle.dump([d[:3] + d[5:] for d in D], open(os.path.splitext(a.dump)[0] + ".pkl", "wb"))


if __name__ == "__main__":
    main()
