"""Is this head-camera "person" box really a person? Tiny CNN on the box crop (trained in tools/train_person_check.py).

Why: the robot's pose model (yolo11n-pose) takes the harness frame's black bars, chairs and shiny-floor reflections
for people, and they get knee/ankle keypoints too (bars up to 0.88), so the leg-keypoint threshold cannot reject
them. A 10x bigger detector (yolo11m) almost never makes that mistake; it labelled every recorded detection and this
small network learned from those labels. Cost: ~1 ms for a batch of boxes on the Jetson GPU, a few ms on CPU.

    from cashier.person_check import PersonCheck
    pc = PersonCheck()                       # loads config/person_check.npz; pc.ok is False if it is missing
    p = pc.prob(color_bgr, [box, ...])       # probability per box that it is a real person
    keep = p >= pc.threshold
"""
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "config", "person_check.npz")
W, H = 48, 96                                # crop size fed to the network (people are tall boxes)


def crop(color_bgr, box):
    """Box crop (5 % margin) resized to W x H, RGB float in [0, 1], channels first."""
    h, w = color_bgr.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1, y1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros((3, H, W), np.float32)
    c = cv2.resize(color_bgr[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_AREA)
    return c[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0


def build_net():
    import torch.nn as nn

    def blk(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
    return nn.Sequential(*blk(3, 16), *blk(16, 32), *blk(32, 64), *blk(64, 96),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, 1))


def save(net, path, meta):
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    np.savez_compressed(path, __meta__=np.array(json.dumps(meta)), **sd)


class PersonCheck:
    def __init__(self, path=WEIGHTS, device=None):
        self.ok, self.threshold, self.meta = False, 0.5, {}
        if not os.path.exists(path):
            return
        import torch
        z = np.load(path)
        self.meta = json.loads(str(z["__meta__"]))
        self.threshold = float(self.meta.get("threshold", 0.5))
        self.net = build_net()
        self.net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files if k != "__meta__"})
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device).eval()
        self.torch = torch
        self.ok = True

    def prob(self, color_bgr, boxes):
        if not self.ok or not len(boxes):
            return np.ones(len(boxes), np.float32)            # no model: check nothing (old behaviour)
        x = self.torch.from_numpy(np.stack([crop(color_bgr, b) for b in boxes])).to(self.device)
        with self.torch.no_grad():
            return self.torch.sigmoid(self.net(x)).squeeze(1).float().cpu().numpy()
