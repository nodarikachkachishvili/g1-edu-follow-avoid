"""People from the top-of-head camera, for following people further away (2-5 m) than the head camera sees.

A thread takes the newest TopCam frame (cashier/topcam.py), runs the pose model (same yolo11n-pose as the head camera)
and gives each person: floor position in the robot frame (torso depth from the pose keypoints, camera mount from
config/top_camera.json: tools/calib_topcam.py), upper body Lab colour histogram (cashier/appearance.body_lab: equal-error 7 % vs 13 % for HSV, recordings) and
lower body HSV histogram (cashier/appearance.py) to
tell the followed person from others. People only this camera sees must have lidar points at their range
(fusion.lidar_support): reflections in glass do not (2026-11-25 recordings).

    tp = TopPeople(topcam, model_path)
    people, age = tp.get(lidar_pts)      # [dict(xy, box, conf, upper, lower, kp, kc)], seconds since that frame
"""
import threading
import time

import numpy as np

from cashier.appearance import body_hist, body_lab
from cashier.fusion import lidar_ok, load_top_mount, top_point_level


class TopPeople:
    def __init__(self, topcam, model_path, conf=0.5, min_px=80, device=None, mount=None, max_hz=8.0, reid=None):
        from ultralytics import YOLO
        self.cam, self.conf, self.min_px = topcam, conf, min_px
        self.min_dt = 1.0 / max_hz           # follow_real --top-hz (15 since 2026-12-01; TensorRT ~8 ms CPU per check)
        from cashier.trt_model import load_pose
        self.model, self.imgsz = load_pose(model_path, "top")     # TensorRT engine if built, else the .pt
        self.device = device
        self.mount = mount or load_top_mount()
        if self.mount is None:
            raise RuntimeError("config/top_camera.json missing (tools/calib_topcam.py)")
        meta = topcam.meta()
        self.cam_meta = dict(fx=meta["fx"], fy=meta["fy"], ppx=meta["ppx"], ppy=meta["ppy"],
                             pitch_rad=meta["pitch_rad"] or 0.0, roll_rad=meta["roll_rad"] or 0.0)
        c, s = np.cos(self.mount["yaw"]), np.sin(self.mount["yaw"])
        self.R = np.array([[c, -s], [s, c]]); self.t = np.array([self.mount["x"], self.mount["y"]])
        # learned re-ID (cashier/reid.py ReID): "upper" is then its vector instead of the colour histogram
        # (Target(top_metric="emb")); the histogram stays in "upper_lab"
        self.reid = reid
        self.lock = threading.Lock()
        self.people, self.stamp, self.fps, self.running = [], 0.0, 0.0, True
        self.depth = None                       # depth (mm) of the frame the people came from (arm copying)
        self.color = None                       # colour image of that frame (cashier/faces.py)
        self.skip_reid = False                  # arm copying: no re-ID needed, more frames per second
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def detect(self, color, depth):
        kw = {"imgsz": self.imgsz} if self.imgsz else {"device": self.device}
        r = self.model.predict(color, classes=[0], conf=self.conf, verbose=False, **kw)[0]
        out = []
        if r.boxes is None or not len(r.boxes):
            return out
        B = r.boxes.xyxy.cpu().numpy(); C = r.boxes.conf.cpu().numpy()
        KX, KC = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()
        for j, b in enumerate(B):
            if b[3] - b[1] < self.min_px:
                continue
            p = top_point_level(depth, b, self.cam_meta, KX[j], KC[j])
            if p is None:
                continue
            xy = self.R @ p[:2] + self.t
            lab = body_lab(color, b, "upper")
            out.append(dict(xy=xy, box=b, conf=float(C[j]), upper=lab, upper_lab=lab,
                            lower=body_hist(color, b, "lower"), kp=KX[j], kc=KC[j]))   # 17 COCO points (pixels)
        if self.reid is not None and out and not self.skip_reid:
            for p, e in zip(out, self.reid.embed(color, [p["box"] for p in out])):
                p["upper"] = e
        return out

    def _run(self):
        last, n, t_fps = None, 0, time.time()
        while self.running:
            fr = self.cam.frame()
            if fr is None or fr[0] == last:
                time.sleep(0.01)
                continue
            last = fr[0]
            t_det = time.time()
            try:
                ppl = self.detect(fr[1], fr[2])
            except Exception as e:  # noqa: BLE001
                print("top people:", e)
                time.sleep(0.2)
                continue
            with self.lock:
                self.people, self.stamp, self.depth, self.color = ppl, fr[0], fr[2], fr[1]
            n += 1
            time.sleep(max(0.0, self.min_dt - (time.time() - t_det)))
            if time.time() - t_fps > 2.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def get(self, lidar_pts=None, min_lidar=3):
        with self.lock:
            ppl, stamp = list(self.people), self.stamp
        if lidar_pts is not None and len(lidar_pts):
            # reflection check: lidar points at the person, or (beyond 1.8 m, where the lidar is sparse at body
            # height) nothing solid in front of them - replay 2026-11-26: on the person 57.3 -> 68.2 %
            # (1.8-3 m: 23 -> 57 %), 2026-11-25 glass room unchanged (93.0 %, wrong 0.1 %)
            ppl = [p for p in ppl if lidar_ok(lidar_pts, p["xy"], min_lidar)]
        return ppl, time.time() - stamp

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
