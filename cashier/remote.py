"""Unitree wireless remote and the motor angles, read from rt/lowstate (unitree_hg LowState_.wireless_remote, 40 bytes).

Layout (Unitree's xRockerBtnDataStruct): bytes 2-3 = button bits, then floats lx, rx, ry, L2 (analog), ly.
Check it with: python tools/remote_probe.py --iface <nic>   (prints the buttons you press).
"""
import struct
import threading
import time

BITS = ["R1", "L1", "start", "select", "R2", "L2", "F1", "F2",
        "A", "B", "X", "Y", "up", "right", "down", "left"]


class Remote:
    def __init__(self, hz=25.0):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        self.lock = threading.Lock()
        self.keys, self.sticks, self.stamp = set(), (0.0, 0.0, 0.0, 0.0), 0.0
        self.motor_q, self.q_stamp = None, 0.0           # all motor angles (arm self-filter, cashier/arms.py)
        # rt/lowstate comes at ~1 kHz: a per-message Python callback starved the camera thread (15 -> 4 fps).
        # No handler = the reader keeps only the newest sample; poll it at `hz`.
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init()
        self.running = True
        threading.Thread(target=self._poll, args=(hz,), daemon=True).start()

    def _poll(self, hz):
        while self.running:
            try:
                m = self.sub.Read(0.2)
            except Exception:
                m = None
            if m is not None:
                self._cb(m)
            time.sleep(1.0 / hz)

    def _cb(self, m):
        q = [float(m.motor_state[i].q) for i in range(min(29, len(m.motor_state)))]
        with self.lock:
            self.motor_q, self.q_stamp = q, time.time()
        raw = bytes(m.wireless_remote)
        if len(raw) < 24:
            return
        btn = struct.unpack_from("<H", raw, 2)[0]
        lx, rx, ry, _l2, ly = struct.unpack_from("<5f", raw, 4)
        with self.lock:
            self.keys = {name for i, name in enumerate(BITS) if btn >> i & 1}
            self.sticks = (lx, ly, rx, ry)
            self.stamp = time.time()

    def state(self):
        """(set of pressed buttons, (lx, ly, rx, ry), age in s)."""
        with self.lock:
            return set(self.keys), self.sticks, (time.time() - self.stamp if self.stamp else float("inf"))

    def joints(self, max_age=0.3):
        """Motor angles (list of 29) if fresh, else None."""
        with self.lock:
            return self.motor_q if self.motor_q is not None and time.time() - self.q_stamp < max_age else None

    def held(self, *names):
        k, _, age = self.state()
        return age < 0.3 and all(n in k for n in names)

    def sticks_moved(self, dead=0.15):
        _, s, age = self.state()
        return age < 0.3 and max(abs(v) for v in s) > dead
