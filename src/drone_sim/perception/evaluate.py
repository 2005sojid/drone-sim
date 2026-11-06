"""Scoring a detector on labelled frames: found / missed / false alarms / centre error."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

# A pad counts as "should be found" when most of it is in view and it is big enough for
# any detector at this resolution; smaller or cut-off ones are neither required nor
# counted as false alarms when found.
MIN_VISIBLE = 0.6
MIN_RADIUS_PX = 6.0


@dataclass
class Score:
    frames: int = 0
    required: int = 0
    found: int = 0
    false_alarms: int = 0
    centre_err_px: list[float] = field(default_factory=list)
    centre_err_rel: list[float] = field(default_factory=list)  # in pad radii
    ms: list[float] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.found / self.required if self.required else float("nan")

    @property
    def false_alarm_rate(self) -> float:
        """False detections per frame."""
        return self.false_alarms / self.frames if self.frames else float("nan")

    def merge(self, o: Score) -> None:
        self.frames += o.frames
        self.required += o.required
        self.found += o.found
        self.false_alarms += o.false_alarms
        self.centre_err_px += o.centre_err_px
        self.centre_err_rel += o.centre_err_rel
        self.ms += o.ms

    def line(self) -> str:
        med = np.median(self.centre_err_rel) * 100 if self.centre_err_rel else float("nan")
        p90 = np.percentile(self.centre_err_rel, 90) * 100 if self.centre_err_rel else float("nan")
        return (
            f"found {self.found}/{self.required} ({self.recall * 100:5.1f} %), "
            f"false alarms {self.false_alarms} ({self.false_alarm_rate * 100:.1f} % of frames), "
            f"centre error median {med:.0f} % / p90 {p90:.0f} % of the pad radius"
        )


def score_frame(dets, boxes) -> Score:
    """Match detections (objects with cx, cy) to labelled boxes (dataset.Box)."""
    s = Score(frames=1)
    used = set()
    for b in boxes:
        required = bool(b.visible >= MIN_VISIBLE and b.radius_px >= MIN_RADIUS_PX)
        s.required += int(required)
        best, best_d = None, math.inf
        for i, d in enumerate(dets):
            dist = math.hypot(d.cx - b.cx, d.cy - b.cy)
            if i not in used and dist < 0.5 * b.radius_px and dist < best_d:
                best, best_d = i, dist
        if best is not None:
            used.add(best)
            if required:
                s.found += 1
                s.centre_err_px.append(best_d)
                s.centre_err_rel.append(best_d / b.radius_px)
    # An unmatched detection on a pad that is only partly in view (not required) found the
    # right thing, just placed it poorly: not a false alarm (the same for every detector).
    # "On it": inside its visible part, or a centre within its radius (a cut-off pad's
    # centre, worked out from the box, may lie outside the frame like the true one).
    partial = [b for b in boxes if not (b.visible >= MIN_VISIBLE and b.radius_px >= MIN_RADIUS_PX)]
    for i, d in enumerate(dets):
        if i not in used and any(
            (b.x0 <= d.cx <= b.x1 and b.y0 <= d.cy <= b.y1)
            or math.hypot(d.cx - b.cx, d.cy - b.cy) <= b.radius_px
            for b in partial
        ):
            used.add(i)
    s.false_alarms = len(dets) - len(used)
    return s


def evaluate(detect, samples, bucket=lambda s: "all"):
    """detect(sample) -> list of detections. Returns {bucket: Score} plus "all"."""
    out: dict[str, Score] = defaultdict(Score)
    for smp in samples:
        t = time.perf_counter()
        dets = detect(smp)
        ms = (time.perf_counter() - t) * 1000
        sc = score_frame(dets, smp.boxes)
        sc.ms.append(ms)
        out[bucket(smp)].merge(sc)
        if bucket(smp) != "all":
            out["all"].merge(sc)
    return dict(out)


def height_bucket(s) -> str:
    h = s.height_m
    return "0-1.5 m" if h < 1.5 else "1.5-4 m" if h < 4 else "4-9 m"
