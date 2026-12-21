"""Insta360 X4 on top of the head (replaced the top RealSense 2026-12-09), USB webcam mode.

The camera sends the stitched 360 picture (equirectangular 2880x1440 MJPG, 30 fps). Two ways to use it:
  * eq_frame() -> (time, equirect BGR 2880x1440): people all around the robot (cashier/insta_people.py), faces,
    hands; pixel -> direction in cashier/insta_geom.py;
  * frame()    -> (time, flat view BGR, depth zeros): a pinhole view looking forward (yaw 0 = the middle of the 360
    picture, the view the user picked 2026-12-09), same interface as cashier/topcam.TopCam for the site.
The camera has no depth: frame()'s depth is all zeros, meta()["has_depth"] is False. 3-D body points come from
cashier/lift3d.py instead (rays + bone lengths; distance from the lidar when there is one).
EqView(cam) wraps it so code written for TopCam.frame() (hands, live view) gets the 360 picture.
"""
import glob
import math
import os
import threading
import time

import numpy as np


def find_device():
    """/dev/videoN of the Insta360's picture stream (index0), None if it is not plugged in."""
    for p in sorted(glob.glob("/dev/v4l/by-id/*Insta360*-video-index0")):
        return os.path.realpath(p)
    return None


def pinhole_maps(src_w, src_h, yaw_deg=0.0, pitch_deg=0.0, hfov_deg=120.0, w=960, h=600):
    """cv2.remap maps: equirectangular src -> pinhole view looking at yaw (+ = right) / pitch (+ = down)."""
    fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    x, y = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    d = np.stack([x, y, np.full_like(x, fx)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    p = math.radians(pitch_deg)                                   # tilt about the camera x axis
    dy = d[..., 1] * math.cos(p) + d[..., 2] * math.sin(p)
    dz = -d[..., 1] * math.sin(p) + d[..., 2] * math.cos(p)
    lon = np.arctan2(d[..., 0], dz) + math.radians(yaw_deg)
    lat = np.arcsin(np.clip(dy, -1, 1))
    u = ((lon / (2 * math.pi) + 0.5) % 1.0) * src_w
    v = np.clip((lat / math.pi + 0.5) * src_h, 0, src_h - 1)
    return u.astype(np.float32), v.astype(np.float32), fx


class InstaCam:
    def __init__(self, device=None, yaw_deg=0.0, pitch_deg=0.0, hfov_deg=120.0, width=960, height=600, fps=15,
                 open_tries=5):
        import cv2
        self.cv2 = cv2
        self.device = device or find_device()
        if self.device is None:
            raise RuntimeError("Insta360 not found (/dev/v4l/by-id/*Insta360*) - plugged in and in USB webcam mode?")
        f = self._open(open_tries)
        if f is None:
            raise RuntimeError(f"Insta360 at {self.device} sends no frames (busy?)")
        self.src_w, self.src_h = f.shape[1], f.shape[0]
        self.w, self.h, self.hfov, self.yaw, self.pitch_view = width, height, hfov_deg, yaw_deg, pitch_deg
        # the flat view samples ~4.8 px/degree at its centre: the half-size 360 picture (4 px/degree) is enough and
        # decodes in half the time (Jetson 2026-12-10: 11 ms vs 21 ms full)
        self.mx, self.my, self.fx = pinhole_maps(self.src_w // 2, self.src_h // 2, yaw_deg, pitch_deg, hfov_deg,
                                                 width, height)
        # keep the camera's JPEG bytes and decode only what a reader asks for (raw mode), when OpenCV allows it
        self.raw = bool(self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0))
        if self.raw:
            ok, r = self.cap.read()
            self.raw = ok and r is not None and r.dtype == np.uint8 and r.size < self.src_w * self.src_h
            if not self.raw:
                self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
        self._full, self._half = (None, None), (None, None)      # (time, decoded) caches, one decode per frame
        self._t_served_full = self._t_served_half = 0.0
        self.dec_lock = threading.Lock()
        self.depth = np.zeros((height, width), np.uint16)
        self.pitch, self.roll = None, None                       # no IMU read here (mount: config/insta_mount.json)
        self.min_dt = 1.0 / fps if fps else 0.0
        self.lock = threading.Lock()
        self._eq, self._view, self.fps, self.running = None, None, 0.0, True
        self.reopens, self.stall_s = 0, 3.0                       # reopen after 3 s without a frame
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        n, t_fps, t_last, t_ok = 0, time.time(), 0.0, time.time()
        while self.running:
            if time.time() - t_ok > self.stall_s:                # nothing for 3 s: the camera hung or was unplugged
                print(f"Insta360: no frames for {self.stall_s:.0f} s - reopening", flush=True)
                self.fps = 0.0
                if not self._reopen():
                    break
                t_ok = time.time(); continue
            try:
                got = self.cap.grab()                            # keeps the USB queue empty
            except Exception:  # noqa: BLE001
                got = False
            if not got:
                time.sleep(0.01); continue
            t_ok = t_grab = time.time()
            # time from grab to grab: the camera sends 30 fps, so 15 fps = every 2nd frame (2026-12-10: timing from
            # after the decode skipped two of three frames -> 10 fps); 0.8 = slack for USB jitter
            if not self.raw and t_grab - t_last < 0.8 * self.min_dt:
                continue                                         # raw mode keeps every frame (bytes only, ~1 ms);
                                                                 # the fps limit is applied when one is decoded
            ok, f = self.cap.retrieve()
            if not ok:
                continue
            t_last = t_grab
            with self.lock:
                self._eq = (t_last, f)                           # JPEG bytes in raw mode, else the decoded picture
            n += 1
            if time.time() - t_fps > 2.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def _decoded(self, half):
        """(time, picture) of the newest frame: full 2880x1440 or half 1440x720, decoded once per frame"""
        with self.lock:
            eq = self._eq
        if eq is None:
            return None
        with self.dec_lock:
            cache = self._half if half else self._full
            served = self._t_served_half if half else self._t_served_full
            t_req = time.time()                                  # the fps limit counts from here, before decoding
            limit = self.min_dt > 1.0 / 29.0                     # at the camera's own 30 fps: every new frame
            if cache[0] == eq[0] or (limit and cache[0] is not None and t_req - served < 0.9 * self.min_dt):
                return cache                                     # same frame, or too soon for the fps asked
            # (wall clock since the last frame handed out, not frame time: in a busy process frames are grabbed late
            # and frame-time spacing threw good frames away -> 9 fps, 2026-12-10)
            if not self.raw:
                img = eq[1] if not half else self.cv2.resize(eq[1], (self.src_w // 2, self.src_h // 2),
                                                             interpolation=self.cv2.INTER_AREA)
            else:
                t_dec = time.time()
                img = self.cv2.imdecode(eq[1].reshape(-1), self.cv2.IMREAD_REDUCED_COLOR_2 if half
                                        else self.cv2.IMREAD_COLOR)
                self.dec_ms = 0.9 * getattr(self, "dec_ms", 0.0) + 0.1 * 1000 * (time.time() - t_dec)
                if img is None:
                    return cache if cache[0] is not None else None
            out = (eq[0], img)
            if half:
                self._half, self._t_served_half = out, t_req
            else:
                self._full, self._t_served_full = out, t_req
            return out

    def eq_frame(self):
        """(time, 360 picture BGR 2880x1440)"""
        return self._decoded(False)

    def jpeg(self):
        """(time, the camera's own JPEG bytes) in raw mode - for recorders that only store; None otherwise"""
        with self.lock:
            eq = self._eq
        return (eq[0], eq[1].reshape(-1).tobytes()) if eq is not None and self.raw else None

    def frame(self):
        """flat forward view, made from the newest 360 frame (once per frame)"""
        with self.lock:
            view = self._view
        eq = self._decoded(True)
        if eq is None:
            return None
        if view is None or view[0] != eq[0]:
            img = self.cv2.remap(eq[1], self.mx, self.my, self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_WRAP)
            view = (eq[0], img, self.depth)
            with self.lock:
                self._view = view
        return view

    def _open(self, tries=5):
        """open the camera (MJPG 2880x1440): its first frame, or None (self.cap released)"""
        cv2 = self.cv2
        for _ in range(tries):                                   # another program may be letting it go
            self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2880)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1440)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(30):
                ok, f = self.cap.read()
                if ok:
                    return f
            self.cap.release(); time.sleep(1.0)
        return None

    def _reopen(self):
        """2026-12-10: the camera stopped sending (USB hiccup, replugged, switched off and on): open it again, by
        its by-id name (the /dev/videoN number can change after a replug); tried every 2 s until it works"""
        try:
            self.cap.release()
        except Exception:  # noqa: BLE001
            pass
        while self.running:
            self.device = find_device() or self.device
            if os.path.exists(self.device) and self._open(1) is not None:
                if self.raw and not self.cap.set(self.cv2.CAP_PROP_CONVERT_RGB, 0):
                    self.cap.release(); time.sleep(2.0); continue    # must give JPEG bytes as before
                self.reopens += 1
                print(f"Insta360: frames again after reopening {self.device} ({self.reopens} reopen(s))", flush=True)
                return True
            time.sleep(2.0)
        return False

    def meta(self):
        return {"serial": "insta360-x4", "device": self.device, "width": self.w, "height": self.h,
                "fx": self.fx, "fy": self.fx, "ppx": (self.w - 1) / 2, "ppy": (self.h - 1) / 2,
                "pitch_rad": None, "roll_rad": None, "pitch_source": "unknown", "depth_unit_m": 0.001,
                "has_depth": False, "eq_size": [self.src_w, self.src_h],
                "view": {"yaw_deg": self.yaw, "pitch_deg": self.pitch_view, "hfov_deg": self.hfov},
                "mount": "Insta360 X4, top of head, 2026-12-09 (config/insta_mount.json)"}

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()


class EqView:
    """TopCam-like wrapper whose frame() is the 360 picture: for code that takes pixels from people's keypoints
    (cashier/hands.py, cashier/live_view.py) - keypoints of cashier/insta_people.py are 360-picture pixels."""

    def __init__(self, cam, width=None):
        self.cam, self.width, self._last = cam, width, None

    def frame(self):
        e = self.cam.eq_frame()
        if e is None:
            return None
        if self.width is None or e[1].shape[1] == self.width:
            return (e[0], e[1], None)
        if self._last is None or self._last[0] != e[0]:          # smaller copy (recorder), once per frame
            self._last = (e[0], self.cam.cv2.resize(e[1], (self.width, self.width // 2),
                                                    interpolation=self.cam.cv2.INTER_AREA), None)
        return self._last

    def jpeg(self):
        """(time, camera JPEG bytes) of the full picture, for recorders (no decode + re-encode); None if not available"""
        return self.cam.jpeg() if self.width is None else None

    def meta(self):
        return self.cam.meta()

    def close(self):
        pass
