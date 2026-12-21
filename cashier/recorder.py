"""Session recorder for follow mode: everything needed to train / tune at home.

One folder per follow session: out/recordings/<YYYYmmdd_HHMMSS>/
  meta.json           settings, follow.py config, camera intrinsics + pitch, sensor mounts, frames
  cycles.jsonl        one JSON line per control cycle (10 Hz): time, odometry pose/velocity, planned and sent
                      command, state, stop reasons, tracked person (x, y, source, id), all detections, remote
                      buttons/sticks, dead-man/active, follow distance, nearest obstacle per sector, front-box count
  lidar_NNNNN.npz     lidar points per cycle, robot frame (x fwd, y left, z up from floor), float16:
                      t (n_cycles), counts (n_cycles), pts (sum counts x 3)
  images/<t_ms>_c.jpg colour 640x480 (JPEG q90) and <t_ms>_d.png depth aligned to colour (uint16, mm), img_hz
  images/<t_ms>_tc.jpg / _td.png  same from the top-of-head camera (extra_cams={"top": TopCam}, 848x480), meta "top_camera"
  images/<t_ms>_ic.jpg  the Insta360's 360 picture (extra_cams={"insta": EqView(cam)}, 2880x1440, no
                      depth; since 2026-12-09), meta "insta_camera"
Images are only written while `images_on` is True (the caller sets it: following, moving or a person in view).
Read it back with cashier/recording.py. Disk guard: stops writing images below min_free_gb.
"""
import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return [round(float(v), 4) for v in x.ravel()]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, set):
        return sorted(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


class Recorder:
    def __init__(self, root, cam=None, img_hz=10.0, meta=None, max_lidar=6000, chunk=100, min_free_gb=20.0,
                 extra_cams=None):
        import cv2
        self.cv2 = cv2
        self.dir = Path(root) / time.strftime("%Y%m%d_%H%M%S")
        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        self.cam, self.img_hz, self.max_lidar, self.chunk = cam, img_hz, max_lidar, chunk
        self.min_free = min_free_gb * 1e9
        m = dict(meta or {})
        m["started"] = time.time()
        if cam is not None:
            i = cam.intr
            m["camera"] = {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
                           "pitch_rad": cam.pitch, "pitch_source": cam.pitch_src, "depth_unit_m": 0.001}
        self.extra = dict(extra_cams or {})
        for name, c in self.extra.items():
            m[f"{name}_camera"] = c.meta()
        (self.dir / "meta.json").write_text(json.dumps(_jsonable(m), indent=1))
        self.images_on = True
        self.cycles = open(self.dir / "cycles.jsonl", "w")
        self.lt, self.lc, self.lp, self.n_chunk = [], [], [], 0
        self.n_cycles = self.n_images = 0
        self.images_ok = True
        self.q = queue.Queue(maxsize=40)
        self.running = True
        self.threads = [threading.Thread(target=self._writer, daemon=True)]
        if cam is not None:
            self.threads.append(threading.Thread(target=self._grabber, args=(cam, ""), daemon=True))
        for name, c in self.extra.items():
            self.threads.append(threading.Thread(target=self._grabber, args=(c, name[0]), daemon=True))
        for th in self.threads:
            th.start()

    # control loop side (cheap: no disk I/O except the JSON line) ---------------------------------------------
    def cycle(self, rec, pts):
        self.cycles.write(json.dumps(_jsonable(rec)) + "\n")
        p = np.asarray(pts, np.float32)
        if len(p) > self.max_lidar:
            p = p[np.random.choice(len(p), self.max_lidar, replace=False)]
        self.lt.append(rec.get("t", time.time()))
        self.lc.append(len(p))
        self.lp.append(p.astype(np.float16))
        self.n_cycles += 1
        if len(self.lt) >= self.chunk:
            self._flush_lidar()

    def _flush_lidar(self):
        if not self.lt:
            return
        item = ("lidar", self.n_chunk, np.array(self.lt), np.array(self.lc, np.int32),
                np.vstack(self.lp) if self.lp else np.zeros((0, 3), np.float16))
        self.lt, self.lc, self.lp = [], [], []
        self.n_chunk += 1
        self.q.put(item)

    # background ------------------------------------------------------------------------------------------------
    def _grabber(self, cam, tag):
        last = 0.0
        while self.running:
            t0 = time.time()
            j = cam.jpeg() if hasattr(cam, "jpeg") else None      # Insta360: its own JPEG, written as is (2026-12-10:
            f = None if j is not None else cam.frame()             # no 2880x1440 decode + q90 re-encode per image)
            if j is not None and j[0] != last and self.images_ok and self.images_on:
                last = j[0]
                try:
                    self.q.put_nowait(("jpg", tag, j[0], j[1]))
                except queue.Full:
                    pass
            elif f is not None and f[0] != last and self.images_ok and self.images_on:
                last = f[0]
                try:
                    self.q.put_nowait(("img", tag, *f))
                except queue.Full:            # disk slower than the cameras: drop a frame, never block
                    pass
            time.sleep(max(0.0, 1.0 / self.img_hz - (time.time() - t0)))

    def _writer(self):
        while self.running or not self.q.empty():
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if item[0] == "lidar":
                    _, n, t, c, p = item
                    np.savez(self.dir / f"lidar_{n:05d}.npz", t=t, counts=c, pts=p)
                elif item[0] == "jpg":
                    _, tag, t, data = item
                    if shutil.disk_usage(self.dir).free < self.min_free:
                        self.images_ok = False
                        print("\n[recorder] disk almost full: no more images")
                        continue
                    with open(self.dir / "images" / f"{int(t * 1000)}_{tag}c.jpg", "wb") as fh:
                        fh.write(data)
                    self.n_images += 1
                else:
                    _, tag, t, color, depth_mm = item
                    if shutil.disk_usage(self.dir).free < self.min_free:
                        self.images_ok = False
                        print("\n[recorder] disk almost full: no more images")
                        continue
                    ms = int(t * 1000)
                    self.cv2.imwrite(str(self.dir / "images" / f"{ms}_{tag}c.jpg"), color,
                                     [self.cv2.IMWRITE_JPEG_QUALITY, 90])
                    if depth_mm is not None:      # the Insta360 (tag "i", 360 picture) has no depth
                        self.cv2.imwrite(str(self.dir / "images" / f"{ms}_{tag}d.png"), depth_mm)
                    self.n_images += 1
            except Exception as e:
                print(f"\n[recorder] {e}")

    def close(self):
        self._flush_lidar()
        self.running = False
        for th in self.threads:
            th.join(timeout=5)
        self.cycles.close()
        return self.dir, self.n_cycles, self.n_images
