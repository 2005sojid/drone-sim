"""`drone-sim cv-bench`: helipad detectors compared on the same frames and boards.

Accuracy: every detector runs on the same freshly rendered test frames (seeds never used
for training or tuning), once on grounds seen in training and once on grounds never seen.
Speed: each frame's actual work, timed on each board by ``companion.devices``. Memory:
whether the model fits the board at all.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from drone_sim.companion.devices import DEVICES, Device, device_from_compute
from drone_sim.config import GROUND_STATION, ConfigError, load_profile
from drone_sim.perception.dataset import generate
from drone_sim.perception.evaluate import MIN_RADIUS_PX, MIN_VISIBLE, Score, evaluate, height_bucket
from drone_sim.perception.target import DETECTORS
from drone_sim.physics.scene import HELIPAD_RADIUS_M, HELIPAD_TOP_M

PAD_DETECTORS = tuple(d for d in DETECTORS if d != "aruco")
TEST_SEED = 7000  # training uses 100-102, tuning 1000-3001


def _make(name: str):
    from drone_sim.perception.classic import EdgeDetector, ThresholdDetector

    if name == "classic-threshold":
        return ThresholdDetector()
    if name == "classic-edges":
        return EdgeDetector()
    from drone_sim.perception.yolo import YoloDetector

    return YoloDetector(name.removeprefix("yolo-"))


def boards() -> list[Device]:
    out = list(DEVICES.values())
    for prof in ("quad5_pi5_hailo", "quad450_jetson"):
        cfg = load_profile(prof)
        out.append(device_from_compute(cfg.compute, True))
    out.append(device_from_compute(GROUND_STATION, False))
    return out


@dataclass
class DetectorResult:
    name: str
    seen: dict[str, Score]
    unseen: dict[str, Score]
    timing_ms: dict[str, float | None] = field(default_factory=dict)  # board -> ms (QVGA)
    fit_note: dict[str, str] = field(default_factory=dict)


def _as_in_flight(det):
    """detect(sample) as the landing uses it: a YOLO model gets the pad's expected size
    from the height (Seeker), and keeps only boxes that tell where the centre is.

    In flight the pad's size is known; the test pads vary (0.7-1.4x), so the hint is the
    real size of the pad that is nearest (largest in the image)."""
    if not hasattr(det, "family"):  # classical
        return lambda s: det.detect(s.image)

    def detect(s):
        return det.detect(s.image, radius_hint=radius_hint(s))

    return detect


def radius_hint(s) -> float | None:
    """The pad's radius in pixels expected from the camera height, as the Seeker has it."""
    cam_h = s.height_m - HELIPAD_TOP_M
    if cam_h <= 0.05:
        return None
    size_m = max(s.boxes, key=lambda b: b.radius_px).radius_m if s.boxes else 0.0
    return s.K[0, 0] * (size_m or HELIPAD_RADIUS_M) / cam_h


def run(frames: int = 600, seed: int = TEST_SEED, detectors=PAD_DETECTORS, progress=print):
    profiles = [load_profile(n) for n in ("esp32_mini", "quad5_pi5_hailo", "quad450_jetson")]
    progress(f"rendering {frames} + {frames} test frames (seeds {seed}, {seed + 1})...")
    seen = list(generate(profiles, frames, seed))
    unseen = list(generate(profiles, frames, seed + 1, holdout=True))
    # Speed on one frame size for every board: QVGA, what an ESP32 camera gives.
    qvga = [cv2.resize(s.image, (320, 240), interpolation=cv2.INTER_AREA) for s in seen[:150]]
    results = []
    for name in detectors:
        try:
            det = _make(name)
        except ConfigError as exc:
            progress(f"{name}: skipped ({exc})")
            continue
        detect = _as_in_flight(det)
        res = DetectorResult(
            name,
            evaluate(detect, seen, height_bucket),
            evaluate(detect, unseen, lambda s: s.ground),
        )
        for dev in boards():
            fit = det.check_fits(dev) if hasattr(det, "check_fits") else None
            if fit is not None and not fit.fits:
                res.timing_ms[dev.name] = None
                res.fit_note[dev.name] = fit.why
                continue
            costs = []
            for img in qvga:
                det.detect(img)
                costs.append(det.cost_ms(dev))
            res.timing_ms[dev.name] = float(np.mean(costs))
        results.append(res)
        progress(f"{name}: done")
    return results


def _pct(x: float) -> str:
    return "  -  " if math.isnan(x) else f"{x * 100:4.0f} %"


def format_results(results: list[DetectorResult]) -> str:
    lines = [
        "",
        f"Accuracy (found = pads at least {MIN_VISIBLE:.0%} in view and "
        f"{MIN_RADIUS_PX:.0f} px in radius)",
        "",
    ]
    hdr = f"{'detector':<20}{'seen ground':>14}{'unseen':>10}{'false alarms':>15}{'centre err':>12}"
    lines += [hdr, "-" * len(hdr)]
    for r in results:
        a, u = r.seen["all"], r.unseen["all"]
        fa = (a.false_alarms + u.false_alarms) / max(a.frames + u.frames, 1)
        err = f"{np.median(a.centre_err_rel) * 100:.0f} % r" if a.centre_err_rel else "-"
        lines.append(
            f"{r.name:<20}{_pct(a.recall):>14}{_pct(u.recall):>10}{fa * 100:>12.1f} %/f{err:>12}"
        )
    lines += ["", "Found, by height (seen ground)", ""]
    buckets = ["0-1.5 m", "1.5-4 m", "4-9 m"]
    lines.append(f"{'detector':<20}" + "".join(f"{b:>11}" for b in buckets))
    for r in results:
        cells = "".join(f"{_pct(r.seen[b].recall) if b in r.seen else '  -':>11}" for b in buckets)
        lines.append(f"{r.name:<20}{cells}")
    lines += ["", "Found, by unseen ground", ""]
    grounds = sorted({g for r in results for g in r.unseen if g != "all"})
    lines.append(f"{'detector':<20}" + "".join(f"{g:>10}" for g in grounds))
    for r in results:
        lines.append(f"{r.name:<20}" + "".join(f"{_pct(r.unseen[g].recall):>10}" for g in grounds))
    lines += ["", "Time per 320x240 frame on each board (ms; fps in brackets)", ""]
    for r in results:
        lines.append(f"{r.name}")
        for board, ms in r.timing_ms.items():
            if ms is None:
                lines.append(f"    {board:<44} does not run: {r.fit_note.get(board, '')}")
            else:
                lines.append(f"    {board:<44} {ms:8.1f} ms  ({1000 / ms:6.1f} fps)")
    return "\n".join(lines)


def to_json(results: list[DetectorResult]) -> str:
    def sc(s: Score) -> dict:
        return {
            "required": int(s.required),
            "found": int(s.found),
            "recall": None if math.isnan(s.recall) else round(s.recall, 4),
            "false_alarms": int(s.false_alarms),
            "frames": int(s.frames),
            "centre_err_rel_median": round(float(np.median(s.centre_err_rel)), 4)
            if s.centre_err_rel
            else None,
        }

    return json.dumps(
        [
            {
                "detector": r.name,
                "seen": {k: sc(v) for k, v in r.seen.items()},
                "unseen": {k: sc(v) for k, v in r.unseen.items()},
                "timing_ms_qvga": r.timing_ms,
                "does_not_fit": r.fit_note,
            }
            for r in results
        ],
        indent=1,
    )
