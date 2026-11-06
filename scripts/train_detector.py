"""Train a helipad detector on frames rendered by `drone-sim dataset`, export it to ONNX.

Runs in a separate environment with PyTorch + ultralytics (the simulator itself only needs
OpenCV to run the exported model):

    py -3.12 -m venv .venv-train
    .venv-train\\Scripts\\python -m pip install ultralytics onnx
    (for a GPU: torch + torchvision for your CUDA, from download.pytorch.org)
    .venv\\Scripts\\drone-sim dataset --out datasets/helipad --holdout
    .venv-train\\Scripts\\python scripts/train_detector.py --model pico
    .venv-train\\Scripts\\python scripts/train_detector.py --model yolo11n

Models:
  yolo11n  the standard YOLO11 nano (2.6 M parameters), fine-tuned from the COCO weights
  pico     the same architecture shrunk (depth 0.33, width 0.125: 0.8 M parameters, ~0.3
           GFLOPs at 224), trained from scratch: the size class Espressif's espdet_pico
           runs on an ESP32-S3

Writes models/helipad_<model>.onnx and models/helipad_<model>.json (what it is, how it
was trained, its validation scores).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never pip-install anything by itself
os.environ.setdefault("YOLO_OFFLINE", "True")

from ultralytics import YOLO
from ultralytics.utils import SETTINGS, YAML
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parents[1]
EXPORT_HW = (192, 256)  # 4:3 like the cameras; 49 k pixels, as many as 224 x 224

PICO = {"depth_multiple": 0.33, "width_multiple": 0.125, "max_channels": 256}


def _pico_yaml(out: Path) -> Path:
    import ultralytics

    base = Path(ultralytics.__file__).parent / "cfg/models/11/yolo11.yaml"
    cfg = YAML.load(base)
    cfg.pop("scales", None)
    cfg.update(PICO, nc=1)
    path = out / "yolo11-pico.yaml"
    path.write_text(json.dumps(cfg, indent=1))  # JSON is YAML
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["pico", "yolo11n"], required=True)
    ap.add_argument("--data", default=str(ROOT / "datasets/helipad/data.yaml"))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", help="0 = first GPU, cpu = processor (default: GPU if any)")
    args = ap.parse_args()
    SETTINGS.update({"sync": False})  # no analytics
    import torch

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    if args.model == "pico":
        model = YOLO(str(_pico_yaml(runs)))
        epochs = args.epochs or 150
    else:
        model = YOLO("yolo11n.pt")  # COCO weights, downloaded once from ultralytics/assets
        epochs = args.epochs or 80
    t0 = time.time()
    model.train(
        data=args.data,
        epochs=epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        seed=args.seed,
        project=str(runs),
        name=f"helipad_{args.model}",
        exist_ok=True,
        cache="ram",  # 6000 small frames: decode once
        plots=False,
        verbose=False,
    )
    train_min = (time.time() - t0) / 60
    best = runs / f"helipad_{args.model}" / "weights" / "best.pt"
    model = YOLO(str(best))
    with contextlib.redirect_stdout(io.StringIO()):
        val = model.val(data=args.data, imgsz=args.imgsz, device=device, plots=False)
        test = None
        if "test" in YAML.load(args.data):
            test = model.val(
                data=args.data, imgsz=args.imgsz, device=device, split="test", plots=False
            )
    onnx = Path(
        model.export(format="onnx", imgsz=list(EXPORT_HW), opset=12, simplify=False, dynamic=False)
    )
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    target = models / f"helipad_{args.model}.onnx"
    shutil.copy(onnx, target)
    params = sum(p.numel() for p in model.model.parameters())
    h, w = EXPORT_HW
    gflops_square = get_flops(model.model, args.imgsz)
    info = {
        "model": args.model,
        "architecture": "YOLO11" + ("" if args.model == "yolo11n" else " shrunk: " + str(PICO)),
        "classes": ["helipad"],
        "input_hw": [h, w],
        "parameters": int(params),
        "gflops": round(gflops_square * h * w / args.imgsz**2, 4),
        "trained_from": "COCO yolo11n.pt" if args.model == "yolo11n" else "scratch",
        "epochs": epochs,
        "train_imgsz": args.imgsz,
        "train_minutes": round(train_min, 1),
        "train_device": torch.cuda.get_device_name(0) if device != "cpu" else "cpu",
        "data": "drone-sim dataset (simulator frames, train grounds only)",
        "val": {"mAP50": round(float(val.box.map50), 4), "mAP50_95": round(float(val.box.map), 4)},
    }
    if test is not None:
        info["test_unseen_ground"] = {
            "mAP50": round(float(test.box.map50), 4),
            "mAP50_95": round(float(test.box.map), 4),
        }
    target.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(f"model: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
