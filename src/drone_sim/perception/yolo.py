"""A trained YOLO helipad detector (ONNX), run with OpenCV's DNN module.

This is the deployment path: the PyTorch training environment is not needed on the drone,
only the exported ONNX file (``scripts/train_detector.py`` makes it) and OpenCV, which a
Raspberry Pi or a Jetson runs too. On an ESP32-S3 / P4 the same ONNX goes through ESP-PPQ
to int8 ``.espdl``; the simulator then times it with the ESP-DL benchmarks
(``companion.devices``), the detections still come from this float model.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from drone_sim.companion.devices import ESP32_MS_PER_PX, Device, fits
from drone_sim.config import ConfigError
from drone_sim.perception.classic import PadDetection, _touches_edge

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
REQUIRED = ("model", "input_hw", "parameters", "gflops")


def pad_centre(
    box, w: int, h: int, radius_hint: float | None = None, margin: float = 2.0
) -> tuple[float, float, float] | None:
    """Centre and radius of a (round) pad from its box, also when the frame cuts it off.

    The network boxes what is visible, so a cut-off pad's box centre lies too close to the
    image centre - by up to a radius, exactly when the drone is low and needs it most. A
    side the frame does not cut still spans the whole pad: that gives the radius. Cut on
    both axes, the radius comes from ``radius_hint`` (the size expected from the height).
    The centre is then one radius in from each far, uncut edge.

    None when the box cannot tell where the centre is: the frame cuts both sides of one
    axis (the pad is taller or wider than the frame: its box is the frame's own edges, so
    any offset along that axis reads as zero), or both axes without a ``radius_hint``."""
    x0, y0, x1, y1 = box
    cut_l, cut_r = x0 <= margin, x1 >= w - 1 - margin
    cut_t, cut_b = y0 <= margin, y1 >= h - 1 - margin
    if (cut_l and cut_r) or (cut_t and cut_b):
        return None
    cut_x, cut_y = cut_l or cut_r, cut_t or cut_b
    if not cut_y:
        r = (y1 - y0) / 2
    elif not cut_x:
        r = (x1 - x0) / 2
    elif radius_hint is not None:
        r = radius_hint
    else:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if cut_x:  # one side cut: one radius in from the other
        cx = x1 - r if cut_l else x0 + r
    if cut_y:
        cy = y1 - r if cut_t else y0 + r
    return cx, cy, r


def _model_error(meta: Path, what: str) -> ConfigError:
    return ConfigError(f"{meta}: {what} (docs/vision.md, 'your own model')")


class YoloDetector:
    def __init__(self, path: str | Path, conf: float = 0.4, iou: float = 0.5) -> None:
        path = Path(path)
        if not path.suffix:
            path = MODELS_DIR / f"helipad_{path.name}.onnx"
        if not path.exists():
            raise ConfigError(
                f"{path} not found: train it with scripts/train_detector.py (docs/vision.md)"
            )
        meta = path.with_suffix(".json")
        if not meta.exists():
            raise ConfigError(
                f"{meta} not found: a model needs its description next to it "
                f"({', '.join(REQUIRED)}; docs/vision.md, 'your own model')"
            )
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise _model_error(meta, f"not valid JSON ({exc})") from None
        if not isinstance(info, dict):
            raise _model_error(meta, "must be a JSON object")
        missing = [k for k in REQUIRED if k not in info]
        if missing:
            raise _model_error(meta, f"missing {', '.join(missing)}")
        try:
            in_h, in_w = (int(v) for v in info["input_hw"])
            gflops, params = float(info["gflops"]), int(info["parameters"])
            max_fill = info.get("max_fill")
            max_fill = None if max_fill is None else float(max_fill)
            width = info.get("width_multiple")
            width = None if width is None else float(width)
        except (TypeError, ValueError):
            raise _model_error(
                meta,
                "input_hw must be [height, width], gflops / parameters / max_fill / "
                "width_multiple numbers",
            ) from None
        if min(in_h, in_w) < 16 or gflops <= 0 or params <= 0:
            raise _model_error(meta, "input_hw, gflops and parameters must be positive")
        if max_fill is not None and not 0.2 <= max_fill <= 3.0:
            raise _model_error(meta, f"max_fill {max_fill}: expected 0.2-3 (frame heights)")
        self.info = info
        model = str(info["model"])
        ours = info.get("data", "").startswith("drone-sim") and model in ("pico", "yolo11n")
        # Speed per GFLOP differs by architecture: the yolo11n benchmarks for yolo11n,
        # the (slower per GFLOP) small-model ones for anything else.
        self.family = str(info.get("family", "yolo11n" if model == "yolo11n" else "pico"))
        self.name = f"yolo-{model}"
        self.in_h, self.in_w = in_h, in_w
        self.gflops, self.params = gflops, params
        # Channel width scales the activations (memory); unknown: assume yolo11n's.
        self.width = width if width is not None else (0.125 if model == "pico" else 0.25)
        # Close up (Seeker.max_fill): ours are measured, any other model is cautious.
        self.max_fill = max_fill if max_fill is not None else (1.0 if ours else 0.9)
        self.conf, self.iou = conf, iou
        try:
            self.net = cv2.dnn.readNetFromONNX(str(path))
            # One dry run: a wrong input size or an unexpected output fails here, not in
            # the air on the first frame.
            self.net.setInput(np.zeros((1, 3, in_h, in_w), np.float32))
            out = self.net.forward()
        except cv2.error as exc:
            msg = str(exc).strip().splitlines()[-1]
            raise _model_error(
                path, f"OpenCV cannot run it at input_hw {[in_h, in_w]} ({msg})"
            ) from None
        n_cls = len(info.get("classes", ["helipad"]))
        if out.ndim != 3 or out.shape[1] != 4 + n_cls:
            raise _model_error(
                path,
                f"output {tuple(out.shape)}: expected (1, 4 + classes, anchors) = "
                f"(1, {4 + n_cls}, N), the raw YOLOv8/11 head (export without NMS)",
            )
        self._resize_px = 0

    def detect(self, image: np.ndarray) -> list[PadDetection]:
        ih, iw = image.shape[:2]
        scale = min(self.in_w / iw, self.in_h / ih)
        nw, nh = round(iw * scale), round(ih * scale)
        dx, dy = (self.in_w - nw) // 2, (self.in_h - nh) // 2
        canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)  # ultralytics' letterbox
        canvas[dy : dy + nh, dx : dx + nw] = cv2.resize(
            image, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        self._resize_px = iw * ih
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # RGB, NCHW
        self.net.setInput(blob)
        out = self.net.forward()[0]  # (4 + classes, anchors): cx, cy, w, h, score
        scores = out[4]
        keep = np.flatnonzero(scores >= self.conf)
        if keep.size == 0:
            return []
        cx, cy, w, h = out[:4, keep]
        boxes = np.stack([cx - w / 2, cy - h / 2, w, h], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores[keep].tolist(), self.conf, self.iou)
        dets = []
        for i in np.array(idx).ravel():
            bx, by, bw, bh = (float(v) for v in boxes[i])  # Python floats, not float32
            x0, y0 = (bx - dx) / scale, (by - dy) / scale
            x1, y1 = x0 + bw / scale, y0 + bh / scale
            box = (max(x0, 0.0), max(y0, 0.0), min(x1, iw - 1.0), min(y1, ih - 1.0))
            # Unknown centre (pad bigger than the frame): the box middle, flagged not whole.
            cx, cy, r = pad_centre(box, iw, ih) or (
                (box[0] + box[2]) / 2,
                (box[1] + box[3]) / 2,
                max(box[2] - box[0], box[3] - box[1]) / 2,
            )
            dets.append(
                PadDetection(
                    cx,
                    cy,
                    r,
                    box,
                    float(scores[keep][i]),
                    not _touches_edge(box, iw, ih),
                )
            )
        return dets

    def best(self, image: np.ndarray) -> PadDetection | None:
        found = self.detect(image)
        return max(found, key=lambda d: d.score) if found else None

    def check_fits(self, dev: Device):
        return fits(dev, self.params, self.in_h * self.in_w, self.width)

    def cost_ms(self, dev: Device) -> float:
        """One frame on ``dev``: the network, its fixed pre/post-processing, and resizing
        the camera image to the network input where the benchmark does not include it."""
        resize = 0.0
        if not dev.dl_includes_resize:
            resize = ESP32_MS_PER_PX["resize"] * self._resize_px * dev.classical_factor
        return resize + dev.dl_overhead_ms + dev.ms_per_gflop(self.family) * self.gflops
