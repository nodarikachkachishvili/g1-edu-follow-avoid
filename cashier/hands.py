"""Client for tools/hand_server.py (MediaPipe hands in ~/hands_venv): sends the top camera's newest picture about
10 times a second from a thread, as square crops around the copied person's wrists (set_wrists), and keeps the
newest hands (each with tag "L"/"R" = the person's side).
    hc = HandClient(topcam)            # starts the server process; .get() -> (hands list, age in s)
"""
import json
import os
import subprocess
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PY = os.path.expanduser("~/hands_venv/bin/python")


class HandClient:
    def __init__(self, cam, hz=10.0):
        import cv2
        self.cv2, self.cam, self.dt = cv2, cam, 1.0 / hz
        self.p = subprocess.Popen([VENV_PY, os.path.join(ROOT, "tools", "hand_server.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lock = threading.Lock()
        self.hands, self.stamp, self.running = [], 0.0, True
        self.wrists = []              # [(tag "L"/"R", wrist xy, elbow xy)] of the person being copied (pixels)
        self.fps, self.n, self.t_fps = 0.0, 0, time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = None
        while self.running and self.p.poll() is None:
            t0 = time.time()
            f = self.cam.frame()
            if f is None or f[0] == last:
                time.sleep(0.01)
                continue
            last = f[0]
            with self.lock:
                wrists = list(self.wrists)
            if not wrists:
                time.sleep(0.05)
                continue
            H, W = f[1].shape[:2]
            crops = []
            for tag, wr, el in wrists:
                wr, el = np.asarray(wr, float), np.asarray(el, float)
                fore = wr - el
                c = wr + 0.5 * fore                       # the hand lies beyond the wrist, along the forearm
                size = int(np.clip(2.2 * np.linalg.norm(fore), 130, min(320, H)))   # 2026-12-01 test: x2.2 + 0.25 -> ~50 % of wrists
                x0 = int(np.clip(c[0] - size / 2, 0, W - size)); y0 = int(np.clip(c[1] - size / 2, 0, H - size))
                crops.append([x0, y0, size, tag])         # square and inside the picture (no stretching)
            hdr = json.dumps({"crops": crops}).encode()
            ok, jpg = self.cv2.imencode(".jpg", f[1], [self.cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            try:
                self.p.stdin.write(len(hdr).to_bytes(4, "little") + hdr + len(jpg).to_bytes(4, "little") + jpg.tobytes())
                self.p.stdin.flush()
                line = self.p.stdout.readline()
            except (BrokenPipeError, OSError):
                break
            if not line:
                break
            hands = json.loads(line).get("hands", [])
            for h in hands:
                h["img"] = np.array(h["img"])
                h["world"] = None if h.get("world") is None else np.array(h["world"])
            with self.lock:
                self.hands, self.stamp = hands, f[0]
            self.n += 1
            if time.time() - self.t_fps > 2.0:
                self.fps, self.n, self.t_fps = self.n / (time.time() - self.t_fps), 0, time.time()
            time.sleep(max(0.0, self.dt - (time.time() - t0)))

    def set_wrists(self, wrists):
        with self.lock:
            self.wrists = wrists

    def get(self):
        with self.lock:
            return list(self.hands), time.time() - self.stamp if self.stamp else 9.0

    def alive(self):
        return self.p.poll() is None

    def close(self):
        self.running = False
        try:
            self.p.kill()
        except Exception:  # noqa: BLE001
            pass
