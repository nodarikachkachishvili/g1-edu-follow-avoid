"""Learned person re-identification: image crop of a person -> 512-d unit vector; distance = 1 - cosine.

    from cashier.reid import ReID
    r = ReID("osnet_x0_25")                 # weights from models/reid/ (cashier/osnet.py header says where from)
    E = r.embed(image_bgr, [box, ...])      # N x 512, L2-normalised
    d = reid_distance(E[0], E[1])           # 0 = same look, ~1 = unrelated

OSNet trained on MSMT17 (4,101 people, 15 cameras) - a whole-body appearance model, much less sensitive to light and
pose than the colour histograms in cashier/appearance.py. Fine-tuned weights (tools/train_reid.py) are used when
models/reid/<name>_g1.pth exists.
"""
import glob
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "models", "reid")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build(name):
    if name.startswith("osnet_ain"):
        from cashier import osnet_ain as M
    else:
        from cashier import osnet as M
    return getattr(M, name)(num_classes=1, pretrained=False, loss="softmax")


def load_weights(net, name, finetuned=True, path=None):
    import torch
    ft = os.path.join(WEIGHTS, f"{name}_g1.pth")
    path = path or (ft if finetuned and os.path.exists(ft) else glob.glob(os.path.join(WEIGHTS, f"{name}_msmt17*.pth"))[0])
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:                                    # older torch on the Jetson: no weights_only (file is ours, in git)
        sd = torch.load(path, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not [m for m in missing if not m.startswith("classifier.")] and not unexpected, (missing, unexpected)
    return path


def crops(img, boxes, size=(128, 256), pad=0.05):
    out = []
    H, W = img.shape[:2]
    for b in boxes:
        x0, y0, x1, y1 = [float(v) for v in b[:4]]
        px, py = (x1 - x0) * pad, (y1 - y0) * pad
        x0, y0, x1, y1 = int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(W, x1 + px)), int(min(H, y1 + py))
        c = img[y0:y1, x0:x1] if x1 > x0 + 2 and y1 > y0 + 2 else np.zeros((8, 4, 3), np.uint8)
        out.append(cv2.resize(c, size, interpolation=cv2.INTER_LINEAR))
    return out


def to_tensor(crops_bgr):
    a = np.stack([c[:, :, ::-1] for c in crops_bgr]).astype(np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(0, 3, 1, 2).copy()


class ReID:
    def __init__(self, name="osnet_x0_25", device=None, finetuned=True, weights=None):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build(name)
        self.path = load_weights(self.net, name, finetuned, weights)
        self.net.eval().to(self.device)
        self.half = self.device != "cpu"                 # fp16 on the GPU (Jetson): same vectors to ~1e-3, ~2x faster
        if self.half:
            self.net.half()
        self.name = name

    def embed_crops(self, crops_bgr, batch=64):
        if not len(crops_bgr):
            return np.zeros((0, 512), np.float32)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(crops_bgr), batch):
                x = self.torch.from_numpy(to_tensor(crops_bgr[i:i + batch])).to(self.device)
                f = self.net(x.half() if self.half else x).float()
                out.append(self.torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(out)

    def embed(self, img, boxes):
        return self.embed_crops(crops(img, boxes))


def reid_distance(a, b):
    return float(1.0 - np.dot(a, b))
