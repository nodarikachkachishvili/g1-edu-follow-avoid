"""Read a follow-mode recording (see cashier/recorder.py) for training / analysis at home.

    from cashier.recording import Recording
    r = Recording("recordings/20261125_191500")
    for c in r.cycles():            # dicts, 10 Hz
        pts = r.lidar(c["t"])       # N x 3 float32, robot frame
        img = r.image_near(c["t"])  # (t, colour BGR uint8, depth uint16 mm) or None
"""
import bisect
import json
from pathlib import Path

import numpy as np


class Recording:
    def __init__(self, path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self._lidar = {}
        t, c, files = [], [], []
        for f in sorted(self.dir.glob("lidar_*.npz")):
            try:
                z = np.load(f)
                z["t"]
            except Exception:  # noqa: BLE001 - cut off while saving (20261201_215203 ends with empty files)
                continue
            t.extend(z["t"].tolist())
            files.extend([(f, i) for i in range(len(z["t"]))])
        self._lt, self._lfiles = t, files
        self._img_t = sorted(int(p.name.split("_")[0]) / 1000 for p in (self.dir / "images").glob("*_c.jpg"))
        self._top_t = sorted(int(p.name.split("_")[0]) / 1000 for p in (self.dir / "images").glob("*_tc.jpg"))

    def cycles(self):
        with open(self.dir / "cycles.jsonl") as f:
            for line in f:
                try:
                    c = json.loads(line)
                except ValueError:          # last line cut off / zeroed while saving
                    continue
                yield c

    def lidar(self, t):
        """Points of the cycle at (or just before) time t."""
        if not self._lt:
            return np.zeros((0, 3), np.float32)
        i = max(0, bisect.bisect_right(self._lt, t) - 1)
        f, k = self._lfiles[i]
        if f not in self._lidar:
            z = np.load(f)
            starts = np.r_[0, np.cumsum(z["counts"])]
            self._lidar = {f: (z["pts"], starts)}
        pts, starts = self._lidar[f]
        return pts[starts[k]:starts[k + 1]].astype(np.float32)

    def image_near(self, t, max_dt=0.15, cam="head"):
        """(time, colour BGR, depth uint16 mm) nearest to t; cam="head" (47 deg down) or "top" (top of head)."""
        import cv2
        ts, tag = (self._img_t, "") if cam == "head" else (self._top_t, "t")
        if not ts:
            return None
        i = bisect.bisect_left(ts, t)
        best = min((j for j in (i - 1, i) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - t))
        if abs(ts[best] - t) > max_dt:
            return None
        ms = int(round(ts[best] * 1000))
        c = cv2.imread(str(self.dir / "images" / f"{ms}_{tag}c.jpg"))
        d = cv2.imread(str(self.dir / "images" / f"{ms}_{tag}d.png"), cv2.IMREAD_UNCHANGED)
        return ts[best], c, d
