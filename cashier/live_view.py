"""Live view of what the robot sees, in a browser on the laptop: http://192.168.123.164:8080/

Head camera (left) and top-of-head camera (right) side by side, about 5 frames/s (JPEG, MJPEG stream), with:
  * the people the head camera found (green box = the person it follows, grey = others),
  * the top camera's people with their pose skeleton (yellow),
  * a status line from the follow program (mode, state, where the person is, speed),
  * the arm angles being copied when arm copying is on.
Runs inside tools/follow_real.py (--view-port, 0 = off); costs ~2 JPEG encodes per frame, only while a browser
watches.
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>G1 cameras</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif}img{width:100%;max-width:1280px;display:block;margin:auto}
p{text-align:center;font-size:13px;margin:6px}</style></head><body>
<img src="/stream"><p>left: head camera (47&deg; down) &middot; right: top-of-head camera &middot; green = the person it follows</p>
</body></html>"""
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


class LiveView:
    def __init__(self, head_cam=None, top_cam=None, port=8080, fps=5.0):
        import cv2
        self.cv2, self.head, self.top, self.fps = cv2, head_cam, top_cam, fps
        self.lock = threading.Lock()
        self.status, self.head_people, self.top_people, self.target_id, self.arms = "", [], [], None, ""
        self.viewers = 0
        view = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/frame/"):
                    # one plain JPEG (640 wide, no drawings) newer than ?after=N, the way the robot web page
                    # (tools/fullbody/teach_web.py) serves /frame/*: while follow runs it holds both cameras, and the
                    # page, face recognition, Hermes's look and the workout counter read them through here (2026-12-09)
                    cam = self.path.split("?")[0][len("/frame/"):].replace("_raw", "")
                    src = view.head if cam == "head" else view.top if cam == "top" else None
                    # Insta360 (EqView over InstaCam): the flat front view, as the page itself serves without follow.
                    # 2026-12-16: the whole 360 picture at 640x320 made the person tiny and bent (and the helmet a
                    # "person"), so the workout counter almost never saw a whole body and counted nothing
                    flat = getattr(getattr(src, "cam", None), "frame", None) if cam == "top" else None
                    if flat is not None:
                        src = getattr(src, "cam")
                    try:
                        after = int(self.path.partition("after=")[2].split("&")[0] or -1)
                    except ValueError:
                        after = -1
                    t_end, f = time.time() + 1.5, None
                    while src is not None and time.time() < t_end:
                        f = src.frame()
                        if f is not None and int(f[0] * 1000) != after:
                            break
                        f = None
                        time.sleep(0.01)
                    if f is None:
                        self.send_response(204 if src is not None else 404)
                        self.send_header("X-Seq", str(after)); self.send_header("Content-Length", "0"); self.end_headers()
                        return
                    img = f[1]
                    # /frame/top_raw (the workout counter) full size: it recognizes faces in it (2026-12-16)
                    if img.shape[1] != 640 and not (cam == "top" and "_raw" in self.path):
                        img = view.cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
                    jpg = view.cv2.imencode(".jpg", img, [view.cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg"); self.send_header("X-Seq", str(int(f[0] * 1000)))
                    self.send_header("Content-Length", str(len(jpg))); self.send_header("Cache-Control", "no-store")
                    self.end_headers(); self.wfile.write(jpg)
                    return
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    view.viewers += 1
                    try:
                        while True:
                            jpg = view.compose()
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                            time.sleep(1.0 / view.fps)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        view.viewers -= 1
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(PAGE)

        self.server = ThreadingHTTPServer(("0.0.0.0", port), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def set(self, status=None, head_people=None, top_people=None, target_id=None, arms=None):
        with self.lock:
            if status is not None:
                self.status = status
            if head_people is not None:
                self.head_people = head_people
            if top_people is not None:
                self.top_people = top_people
            self.target_id = target_id if target_id is not None else self.target_id
            if arms is not None:
                self.arms = arms

    def compose(self):
        cv2 = self.cv2
        canvas = np.zeros((540, 1280, 3), np.uint8)
        with self.lock:
            status, hp, tp, tid, arms = self.status, list(self.head_people), list(self.top_people), self.target_id, \
                self.arms
        f = self.head.frame() if self.head is not None else None
        if f is not None:
            img = f[1].copy()
            for p in hp:                         # (id, xy, box, conf, hist) from PersonCam.get()
                pid, box = p[0], p[2]
                col = (0, 220, 0) if pid == tid else (150, 150, 150)
                x0, y0, x1, y1 = [int(v) for v in box]
                cv2.rectangle(img, (x0, y0), (x1, y1), col, 3 if pid == tid else 1)
            canvas[60:540, :640] = cv2.resize(img, (640, 480))
        g = self.top.frame() if self.top is not None else None
        if g is not None:
            img = g[1].copy()
            for p in tp:
                x0, y0, x1, y1 = [int(v) for v in p["box"]]
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 200, 255), 2)
                kp, kc = p.get("kp"), p.get("kc")
                if kp is not None:
                    for a, b in SKELETON:
                        if kc[a] > 0.5 and kc[b] > 0.5:
                            cv2.line(img, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), (0, 255, 255), 2)
            r = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
            y = 60 + (480 - r.shape[0]) // 2
            canvas[y:y + r.shape[0], 640:] = r
        else:
            cv2.putText(canvas, "top camera: no picture", (760, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(canvas, status[:110], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        if arms:
            cv2.putText(canvas, arms[:110], (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
