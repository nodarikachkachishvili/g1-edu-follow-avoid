#!/usr/bin/env python3
"""Run the robot's pose model on BOTH cameras of every top-camera recording once and cache the detections
(out/fusion/dets.pkl) for tools/calib_topcam.py and tools/eval_fusion.py.

Head boxes: the robot's checks (leg keypoints >= config/follow_reid.json, cashier/person_check.py), floor position
as on the robot, legs histogram. Top boxes: conf >= 0.5, box >= 80 px tall, torso point (depth at the shoulder / hip keypoints) in the levelled camera
frame (mount not applied: that is what calib_topcam fits), upper / lower body histograms, the crop for sheets.
"""
import glob
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cashier.appearance import LEG_KPTS, appearance_hist, body_hist, body_lab  # noqa: E402
from cashier.fusion import head_xy, top_point_level  # noqa: E402
from cashier.person_check import PersonCheck  # noqa: E402
from cashier.recording import Recording  # noqa: E402


def main():
    os.environ["YOLO_OFFLINE"] = "True"
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics import YOLO
    sessions = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "recordings", "2*")))
    model = YOLO(os.path.join(ROOT, "models", "yolo11n-pose.pt"))
    pc = PersonCheck()
    leg_min = json.load(open(os.path.join(ROOT, "config", "follow_reid.json")))["leg_kpt_min"]
    pool = ThreadPoolExecutor(os.cpu_count() or 4)
    out, t0 = [], time.time()
    for s in sessions:
        R = Recording(s)
        if not R._top_t:
            continue
        cam, tcam = R.meta["camera"], R.meta["top_camera"]
        cyc = {round(c["t"], 1): c for c in R.cycles()}
        frames = []
        for i in range(0, len(R._top_t), 32):
            ts = R._top_t[i:i + 32]
            got = list(pool.map(lambda t: (R.image_near(t, 0.06, "head"), R.image_near(t, 0.0, "top")), ts))
            got = [(t, h, tp) for t, (h, tp) in zip(ts, got) if h is not None and tp is not None
                   and h[1] is not None and tp[1] is not None and h[2] is not None and tp[2] is not None]
            if not got:
                continue
            rh = model.predict([h[1] for _, h, _ in got], classes=[0], conf=0.3, verbose=False, device="cuda:0")
            rt = model.predict([tp[1] for _, _, tp in got], classes=[0], conf=0.5, verbose=False, device="cuda:0")
            for (t, h, tp), r1, r2 in zip(got, rh, rt):
                fr = dict(session=os.path.basename(s), t=t, head=[], top=[], cycle=cyc.get(round(t, 1)))
                if len(r1.boxes):
                    B = r1.boxes.xyxy.cpu().numpy(); K = r1.keypoints.conf.cpu().numpy()
                    pr = pc.prob(h[1], B)
                    for j, b in enumerate(B):
                        leg = float(np.sort(K[j][LEG_KPTS])[-2])
                        xy = head_xy(h[2], b, cam)
                        if xy is None:
                            continue
                        x0, y0, x1, y1 = [int(v) for v in b]
                        fr["head"].append(dict(box=b, conf=float(r1.boxes.conf[j]), leg=leg, check=float(pr[j]),
                                               ok=bool(leg >= leg_min and pr[j] >= pc.threshold), xy=xy,
                                               legs=appearance_hist(h[1], b),
                                               crop=cv2.resize(h[1][max(y0, 0):y1, max(x0, 0):x1], (48, 64))))
                if len(r2.boxes):
                    KX, KC = r2.keypoints.xy.cpu().numpy(), r2.keypoints.conf.cpu().numpy()
                    for j, b in enumerate(r2.boxes.xyxy.cpu().numpy()):
                        if b[3] - b[1] < 80:
                            continue
                        p = top_point_level(tp[2], b, tcam, KX[j], KC[j])
                        if p is None:
                            continue
                        x0, y0, x1, y1 = [int(v) for v in b]
                        fr["top"].append(dict(box=b, conf=float(r2.boxes.conf[j]), lvl=p, kxy=KX[j], kconf=KC[j],
                                              upper=body_hist(tp[1], b, "upper"), lower=body_hist(tp[1], b, "lower"),
                                              upper_lab=body_lab(tp[1], b, "upper"),
                                              crop=cv2.resize(tp[1][max(y0, 0):y1, max(x0, 0):x1], (48, 96))))
                frames.append(fr)
        out += frames
        print(f"{os.path.basename(s)}: {len(frames)} frames, head {sum(len(f['head']) for f in frames)}, "
              f"top {sum(len(f['top']) for f in frames)} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.join(ROOT, "out", "fusion"), exist_ok=True)
    pickle.dump(out, open(os.path.join(ROOT, "out", "fusion", "dets.pkl"), "wb"))


if __name__ == "__main__":
    main()
