"""The second RealSense, on top of the head (added 2026-11-25, temporary mount): colour + aligned depth, for recording.

Serial 243622072690 (D435i, "K38179-111" label). Measured on the temporary mount: level (pitch -6 deg = looking slightly
UP), roll +3 deg; sees people full-body far beyond the head camera's ~2.4 m. No detection here (the robot's GPU runs
the head camera's YOLO); the frames are recorded for training at home (cashier/recorder.py extra_cams).
frame() -> (time, colour BGR 848x480, depth uint16 mm aligned to colour) like PersonCam.frame().
"""
import math
import threading
import time

import numpy as np

TOP_SERIAL = "243622072690"


def connected(serial):
    """is this RealSense on USB? (~0.15 s). Ask before pipeline.start(): for a camera that is not there start() waits
    15 s while holding Python's GIL, so EVERY thread of the program stands still. 2026-12-11: with the Insta360 off,
    teach_web's retries froze the site ~60 s out of every 65 (voice "stand up", status, stop and damp all timed out)."""
    import pyrealsense2 as rs
    for d in rs.context().query_devices():
        try:
            if d.get_info(rs.camera_info.serial_number) == str(serial):
                return True
        except RuntimeError:                     # a device just leaving / joining USB
            continue
    return False


def hardware_reset(serial, wait=8.0):
    """Power-cycle one RealSense over USB (2026-12-01: the top camera was on USB but sent no frames - "Frame didn't
    arrive within 1000" - and slowed the head camera to 6 fps; a reset brought it back at full rate)."""
    import pyrealsense2 as rs
    for d in rs.context().query_devices():
        if d.get_info(rs.camera_info.serial_number) == str(serial):
            d.hardware_reset()
            time.sleep(wait)
            return True
    return False


class TopCam:
    def __init__(self, serial=TOP_SERIAL, width=848, height=480, fps=15, retry=True):
        if not connected(serial):
            raise RuntimeError("No device connected")
        try:
            self._open(serial, width, height, fps)
        except RuntimeError as e:
            if not retry:
                raise
            print(f"top camera: {e} -> USB reset and one more try", flush=True)
            try:
                self.pipe.stop()
            except Exception:  # noqa: BLE001
                pass
            hardware_reset(serial)
            if not connected(serial):            # did not come back after the reset
                raise RuntimeError("No device connected (after a USB reset)") from e
            self._open(serial, width, height, fps)

    def _open(self, serial, width, height, fps):
        import pyrealsense2 as rs
        self.rs = rs
        self.serial = str(serial)
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.has_imu = True
        try:
            cfg.enable_stream(rs.stream.accel)
            prof = self.pipe.start(cfg)
        except RuntimeError:
            self.has_imu = False
            cfg.disable_stream(rs.stream.accel)
            prof = self.pipe.start(cfg)
        self.depth_scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.pitch, self.roll = self._tilt() if self.has_imu else (None, None)
        self.pipe.wait_for_frames(3000)         # raises if the camera is on USB but sends nothing (-> reset above)
        self.pitch_src = "camera IMU" if self.pitch is not None else "unknown"
        self.lock = threading.Lock()
        self._frame, self.fps, self.running = None, 0.0, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _tilt(self, secs=1.0):
        acc, t0 = [], time.time()
        while time.time() - t0 < secs:
            for f in self.pipe.wait_for_frames(1000):
                if f.is_motion_frame():
                    d = f.as_motion_frame().get_motion_data()
                    acc.append((d.x, d.y, d.z))
        if not acc:
            return None, None
        a = np.mean(acc, axis=0)
        return math.atan2(-a[2], -a[1]), math.atan2(a[0], -a[1])     # + pitch = looking down

    def _run(self):
        n, t_fps = 0, time.time()
        while self.running:
            try:
                fs = self.align.process(self.pipe.wait_for_frames(1000))
            except RuntimeError:
                continue
            cf, df = fs.get_color_frame(), fs.get_depth_frame()
            if not cf or not df:
                continue
            raw = np.asanyarray(df.get_data())
            mm = raw if abs(self.depth_scale - 0.001) < 1e-6 else (raw * self.depth_scale * 1000).astype(np.uint16)
            with self.lock:
                self._frame = (time.time(), np.asanyarray(cf.get_data()).copy(), mm.copy())
            n += 1
            if time.time() - t_fps > 2.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def frame(self):
        with self.lock:
            return self._frame

    def meta(self):
        i = self.intr
        return {"serial": self.serial, "width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy,
                "ppx": i.ppx, "ppy": i.ppy, "pitch_rad": self.pitch, "roll_rad": self.roll,
                "pitch_source": self.pitch_src, "depth_unit_m": 0.001,
                "mount": "temporary, top of head, 2026-11-25 (pose not calibrated yet)"}

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.pipe.stop()
