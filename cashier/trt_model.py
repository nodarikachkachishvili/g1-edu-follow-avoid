"""YOLO pose on TensorRT (FP16 engine) on the Jetson, with a fallback to the normal .pt model.

Why: YOLO on the GPU through PyTorch still cost ~0.5 CPU core per camera at 10 frames/s on the G1's Orin NX
(2026-11-26). A TensorRT engine does the whole network in one GPU call.
Engines: models/trt/pose_<name>.engine, built ON THE ROBOT (TensorRT 8.5 there) by tools/build_trt.sh from ONNX files
exported on a PC (ultralytics, opset 17), with an Ultralytics metadata header so ultralytics loads them as pose models.
Robot quirks handled here:
  * system TensorRT (python3.8 dist-packages) is not in the venv: its directory is added to sys.path;
  * ultralytics on a Jetson with Python <= 3.8.10 wants numpy 1.23.5 and would pip-downgrade it: YOLO_AUTOINSTALL off;
  * TensorRT 8.5 uses np.bool, gone in numpy 1.24: alias it.
    model, imgsz = load_pose(pt_path, "head")      # imgsz: pass to model.predict(..., imgsz=imgsz)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRT_DIR = os.path.join(ROOT, "models", "trt")
SIZES = {"head": (480, 640), "top": (384, 640), "insta": (384, 1280)}  # engine input (h, w): 640x480 head,
# 848x480 top letterboxed, Insta360 360 band 1280x356 letterboxed (cashier/insta360.py)


def load_pose(pt_path, name, use_trt=True):
    """(YOLO model, imgsz for predict) - the TensorRT engine if it loads and runs, else the .pt model."""
    from ultralytics import YOLO
    eng = os.path.join(TRT_DIR, f"pose_{name}.engine")
    if use_trt and os.path.exists(eng):
        try:
            os.environ["YOLO_AUTOINSTALL"] = "false"
            import ultralytics.utils as uu
            uu.AUTOINSTALL = False
            try:
                import ultralytics.utils.checks as uc
                uc.AUTOINSTALL = False
            except Exception:  # noqa: BLE001
                pass
            import numpy as np
            if not hasattr(np, "bool"):
                np.bool = bool                       # TensorRT 8.5 vs numpy >= 1.24
            if "/usr/lib/python3.8/dist-packages" not in sys.path:
                sys.path.append("/usr/lib/python3.8/dist-packages")
            m = YOLO(eng, task="pose")
            h, w = SIZES[name]
            m.predict(np.zeros((h, w, 3), np.uint8), imgsz=(h, w), verbose=False)    # load + one run
            print(f"YOLO {name}: TensorRT engine {os.path.basename(eng)}", flush=True)
            return m, (h, w)
        except Exception as e:  # noqa: BLE001
            print(f"YOLO {name}: TensorRT engine failed ({e}); using {os.path.basename(pt_path)}", flush=True)
    return YOLO(pt_path), None
