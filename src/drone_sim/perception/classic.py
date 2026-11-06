"""Classical (hand-written, no learning) helipad detectors: real OpenCV on the camera image.

Two textbook approaches, so they can be compared with each other and with a learned one:

* ``ThresholdDetector`` - "black and white": Otsu threshold, outer contours of the bright
  regions, keep the round ones, then check for the dark H inside.
* ``EdgeDetector`` - "edges": Canny edges, contours of the edges, fit an ellipse, keep the
  ones the edges follow closely, then the same H check.

The H check is what separates a helipad from a white disc, a white square or a ring: the
H covers ~14 % of the disc, a plain disc ~0 %, the ground inside a ring ~80 %.

Each detector also lists the image operations it ran (``ops``), so the compute model can
price the same work on a microcontroller (docs/vision.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

H_FRACTION = (0.06, 0.32)  # dark share of the disc for a helipad (0.14 nominal)
MIN_RADIUS_PX = 5.0


@dataclass
class PadDetection:
    """A helipad in the image."""

    cx: float
    cy: float
    radius_px: float  # semi-major axis: the pad's radius, not foreshortened by a tilt
    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    score: float
    whole: bool  # entirely inside the image (its size then gives the distance)
    meta: dict = field(default_factory=dict)


def _dark_fraction(gray: np.ndarray, mask: np.ndarray) -> float:
    """Share of the masked region darker than the threshold between its two populations."""
    vals = gray[mask > 0]
    if vals.size < 30:
        return 0.0
    lo, hi = np.percentile(vals, (3, 97))
    if hi - lo < 40:  # one population only: a plain disc (or no contrast left)
        return 0.0
    return float(np.mean(vals < (lo + hi) / 2))


def _touches_edge(box, w: int, h: int, margin: float = 2.0) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= margin or y0 <= margin or x1 >= w - 1 - margin or y1 >= h - 1 - margin


class _Base:
    name = "classic"

    def __init__(self) -> None:
        self.ops: list[tuple[str, int]] = []  # (operation, pixels) of the last frame

    def _op(self, name: str, pixels: int) -> None:
        self.ops.append((name, int(pixels)))

    def _verify(self, gray, contour, ellipse, w, h) -> PadDetection | None:
        (cx, cy), (ax1, ax2), _ = ellipse
        a = max(ax1, ax2) / 2
        if a < MIN_RADIUS_PX or min(ax1, ax2) / max(ax1, ax2) < 0.55:
            return None
        mask = np.zeros(gray.shape, np.uint8)
        # The H test on the ellipse slightly shrunk: the rim is blurred into the ground.
        shrunk = ((cx, cy), (ax1 * 0.9, ax2 * 0.9), ellipse[2])
        cv2.ellipse(mask, shrunk, 255, -1)
        self._op("mask_stats", int(math.pi * a * a))
        dark = _dark_fraction(gray, mask)
        lo, hi = H_FRACTION
        if not lo <= dark <= hi:
            return None
        x, y, bw, bh = cv2.boundingRect(contour)
        box = (float(x), float(y), float(x + bw - 1), float(y + bh - 1))
        score = 1.0 - abs(dark - 0.14) / 0.2
        return PadDetection(
            float(cx),
            float(cy),
            float(a),
            box,
            float(score),
            not _touches_edge(box, w, h),
            {"dark": dark},
        )

    def detect(self, image: np.ndarray) -> list[PadDetection]:
        raise NotImplementedError

    def best(self, image: np.ndarray) -> PadDetection | None:
        found = self.detect(image)
        return max(found, key=lambda d: (d.score, d.radius_px)) if found else None

    def cost_ms(self, dev) -> float:
        """The last frame's operations, timed on ``dev`` (companion.devices.Device)."""
        return dev.classical_ms(self.ops)


def _off_border(contour: np.ndarray, w: int, h: int, margin: int = 2) -> np.ndarray:
    """The contour's points that are not on the image border (a pad cut off by the frame
    edge has a straight side there, which is not part of its rim)."""
    pts = contour.reshape(-1, 2)
    keep = (
        (pts[:, 0] > margin)
        & (pts[:, 1] > margin)
        & (pts[:, 0] < w - 1 - margin)
        & (pts[:, 1] < h - 1 - margin)
    )
    return pts[keep].reshape(-1, 1, 2)


def _rim_fit(pts: np.ndarray, ellipse) -> float:
    """Median relative distance of the points from the ellipse (0 = exactly on it)."""
    (cx, cy), (ax1, ax2), ang = ellipse
    t = math.radians(ang)
    d = pts.reshape(-1, 2).astype(np.float64) - (cx, cy)
    u = d @ np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    r = np.hypot(u[:, 0] / max(ax1 / 2, 1e-6), u[:, 1] / max(ax2 / 2, 1e-6))
    return float(np.median(np.abs(r - 1)))


def _arc_span(pts: np.ndarray, centre) -> float:
    """How much of the way round the centre the points go, in degrees."""
    d = pts.reshape(-1, 2).astype(np.float64) - centre
    ang = np.sort(np.degrees(np.arctan2(d[:, 1], d[:, 0])))
    gaps = np.diff(np.concatenate([ang, ang[:1] + 360]))
    return float(360 - gaps.max())


def _dedupe(found: list[PadDetection]) -> list[PadDetection]:
    out: list[PadDetection] = []
    for d in sorted(found, key=lambda d: -d.score):
        if all(math.hypot(d.cx - o.cx, d.cy - o.cy) > 0.5 * o.radius_px for o in out):
            out.append(d)
    return out


class ThresholdDetector(_Base):
    """Black-and-white: threshold -> outer contours -> round rim + H inside.

    Two threshold levels: Otsu's, and Otsu's again among the pixels above it. On dark ground
    the first separates the white pad; on light ground (concrete, sand) the pad and the
    ground fall together above the first, and the second separates them."""

    name = "classic-threshold"

    def detect(self, image: np.ndarray) -> list[PadDetection]:
        self.ops = []
        h, w = image.shape[:2]
        n = w * h
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        self._op("gray", n)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        self._op("blur5", n)
        t1, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        self._op("otsu", n)
        upper = blur[blur > t1]
        levels = [t1]
        if upper.size > 50:
            t2, _ = cv2.threshold(upper.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            self._op("otsu", int(upper.size))
            if t2 - t1 > 10:
                levels.append(t2)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        found = []
        for t in levels:
            bw = (blur > t).astype(np.uint8) * 255
            self._op("threshold", n)
            # Close the H's gaps so the disc is one region (its outer contour is the rim).
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
            self._op("morph_close5", n)
            contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            self._op("contours", n)
            for c in contours:
                if cv2.contourArea(c) < math.pi * MIN_RADIUS_PX**2:
                    continue
                rim = _off_border(c, w, h)
                if len(rim) < 12:
                    continue
                ellipse = cv2.fitEllipse(rim)
                self._op("ellipse_fit", len(rim))
                # Round: the rim lies on its ellipse and goes most of the way round (a
                # square's corners stray ~10 % from any ellipse; a cut-off pad still
                # shows more than half its rim).
                if _rim_fit(rim, ellipse) > 0.03 or _arc_span(rim, ellipse[0]) < 160:
                    continue
                det = self._verify(gray, c, ellipse, w, h)
                if det is not None:
                    found.append(det)
        return _dedupe(found)


class EdgeDetector(_Base):
    """Edges: Canny -> contours of the edges -> an ellipse they follow -> H inside.

    Canny's thresholds come from the image's own gradients (a fixed share of the strongest
    ones), so they follow the contrast: a white pad on pale sand has weak edges."""

    name = "classic-edges"
    min_edge = 25.0  # Canny high threshold floor (|gx| + |gy| of a 3x3 Sobel)

    def detect(self, image: np.ndarray) -> list[PadDetection]:
        self.ops = []
        h, w = image.shape[:2]
        n = w * h
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        self._op("gray", n)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        self._op("blur5", n)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
        mag = np.abs(gx) + np.abs(gy)
        self._op("sobel", n)
        hi = float(max(np.percentile(mag, 97), self.min_edge))
        self._op("percentile", n)
        edges = cv2.Canny(blur, 0.4 * hi, hi, L2gradient=False)
        self._op("canny", n)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        self._op("contours", n)
        found: list[PadDetection] = []
        for c in contours:
            rim = _off_border(c, w, h)
            if len(rim) < 20:
                continue
            ellipse = cv2.fitEllipse(rim)
            self._op("ellipse_fit", len(rim))
            if min(ellipse[1]) < 2 * MIN_RADIUS_PX:
                continue
            if _rim_fit(rim, ellipse) > 0.04 or _arc_span(rim, ellipse[0]) < 160:
                continue
            det = self._verify(gray, c, ellipse, w, h)
            if det is not None:
                found.append(det)
        return _dedupe(found)
