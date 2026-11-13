"""Landing targets and the detectors that look for them, behind one interface.

``Seeker.observe(frame)`` gives a ``TargetObservation`` (where the target is relative to the
drone, in world axes) or None, and ``Seeker.cost_ms(device)`` says how long that frame's
work takes on the board that would run it.

* ArUco marker: OpenCV's ArUco + solvePnP (the marker's known size gives its pose).
* Helipad: a pixel position from a classical or a learned detector. The direction comes
  from the pixel through the lens model; the distance from the pad's apparent size when
  it is wholly in view (like PnP with a known size), otherwise from the flight
  controller's height estimate (where that ray meets the ground), as PX4 does with an
  IR-LOCK beacon and a rangefinder.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from drone_sim.companion.devices import Device
from drone_sim.config import ConfigError
from drone_sim.perception.aruco import ArucoDetector, TargetObservation
from drone_sim.perception.classic import EdgeDetector, PadDetection, ThresholdDetector
from drone_sim.perception.yolo import YoloDetector
from drone_sim.physics.scene import (
    ARUCO_DICT,
    HELIPAD_RADIUS_M,
    HELIPAD_TOP_M,
    HELIPAD_XY,
    LANDING_MARKER_ID,
    LANDING_MARKER_SIZE_M,
    LANDING_TARGET_XY,
)
from drone_sim.sensors.camera import Frame


@dataclass(frozen=True)
class Target:
    name: str
    xy: tuple[float, float]  # where it really is (the mission only gets a GPS hint of it)
    size_m: float  # marker edge / pad diameter (the largest marker: it sets the search height)
    min_px: float  # smallest image size (px) at which the detector still finds it
    # A set of ArUco markers (id, edge m, x, y in the target frame; optionally z, the
    # marker's height above the target) instead of the one at the centre; the target is
    # the origin of those offsets (a dock's landing point, the top of a box to pick up).
    markers: tuple[tuple[float, ...], ...] = ()
    yaw_deg: float = 0.0  # where the target frame points (the truth, for reports)
    land_yaw_deg: float | None = None  # heading to land at, relative to it; None: any
    final_size_m: float | None = None  # the marker in view last, at the landing point
    prefer: tuple[int, ...] = ()  # marker ids to use whenever seen (else: the largest)

    @property
    def is_aruco(self) -> bool:
        return self is ARUCO or bool(self.markers)


ARUCO = Target("ArUco marker", LANDING_TARGET_XY, LANDING_MARKER_SIZE_M, 26.0)
HELIPAD = Target("helipad", HELIPAD_XY, 2 * HELIPAD_RADIUS_M, 16.0)

DETECTORS = ("aruco", "classic-threshold", "classic-edges", "yolo-pico", "yolo-yolo11n")


def pad_offset(
    frame: Frame, det: PadDetection, pad_radius_m: float, body_above_gear_m: float
) -> tuple[np.ndarray, float] | None:
    """Pad centre relative to the drone (world axes), and the camera's height above it."""
    pt = np.array([[[det.cx, det.cy]]], dtype=np.float64)
    xn = cv2.undistortPoints(pt, frame.K, frame.dist).reshape(2)
    ray_c = np.array([xn[0], xn[1], 1.0])  # OpenCV camera axes, z = 1
    r_wc = frame.attitude @ frame.cam_to_body
    cam_w = frame.attitude @ frame.cam_pos_body
    if det.whole and det.radius_px >= 8:
        depth = frame.K[0, 0] * pad_radius_m / det.radius_px  # along the optical axis
    else:
        ray_w = r_wc @ ray_c
        if ray_w[2] > -0.2:
            return None  # looking near the horizon: no usable ground intersection
        cam_h = frame.altitude + body_above_gear_m + cam_w[2] - HELIPAD_TOP_M
        if cam_h <= 0.05:
            return None
        depth = cam_h / -ray_w[2]
    offset = r_wc @ (ray_c * depth) + cam_w
    return offset, float(-offset[2])


class Seeker:
    """A detector looking for one target."""

    def __init__(self, detector: str, target: Target, body_above_gear_m: float) -> None:
        self.kind = detector
        self.target = target
        self.body_above_gear_m = body_above_gear_m
        self.aruco = None
        self.pad = None
        if detector == "aruco":
            if not target.is_aruco:
                raise ConfigError("the ArUco detector only finds ArUco markers")
            if target.markers:
                self.aruco = ArucoDetector(
                    {int(m[0]): m[1] for m in target.markers},
                    ARUCO_DICT,
                    {int(m[0]): tuple(m[2:]) for m in target.markers},
                    target.prefer,
                    target.min_px,
                )
            else:
                self.aruco = ArucoDetector({LANDING_MARKER_ID: LANDING_MARKER_SIZE_M}, ARUCO_DICT)
        elif detector == "classic-threshold":
            self.pad = ThresholdDetector()
        elif detector == "classic-edges":
            self.pad = EdgeDetector()
        elif detector.startswith("yolo-"):
            self.pad = YoloDetector(detector.removeprefix("yolo-"))
        else:
            raise ConfigError(f"unknown detector {detector!r} (known: {', '.join(DETECTORS)})")
        if self.pad is not None and target is not HELIPAD:
            raise ConfigError(f"{detector} finds the helipad, not the {target.name}")
        self._yolo = detector.startswith("yolo-")
        self._pixels = 0

    @property
    def name(self) -> str:
        return self.kind

    @property
    def max_fill(self) -> float:
        """Largest target size, relative to the frame height, at which this detector still
        finds it reliably (>= 90 %): below that height the landing goes on blind.

        ArUco needs the whole marker with a margin (0.8). The classical pad detectors need
        the rim most of the way round: measured 90-100 % up to 0.95 of the frame, 60 % at
        1.1. The trained YOLO models find a cut-off pad further (100 % at 1.1), but once
        the pad is taller than the frame its box is the frame's top and bottom edge and the
        centre along that axis is unknown (``pad_centre``): 1.0. Measured straight down
        over the pad with the esp32_mini and quad5 cameras, 30 frames per height. An own
        model may state its own ("max_fill" in its .json, at most 1 for that reason)."""
        if self.aruco is not None:
            return 0.8
        return float(getattr(self.pad, "max_fill", 0.9))

    def check_fits(self, dev: Device):
        """None if it runs on ``dev``, else why not."""
        if self.pad is not None and hasattr(self.pad, "check_fits"):
            fit = self.pad.check_fits(dev)
            if not fit.fits:
                return f"{self.kind} does not run on {dev.name}: {fit.why} " + (
                    f"(needs {fit.need_mb:.1f} MB, has {fit.have_mb:.1f} MB)"
                    if dev.dl_framework
                    else ""
                )
        return None

    def observe(self, frame: Frame) -> TargetObservation | None:
        self._pixels = frame.pixels
        if self.aruco is not None:
            return self.aruco.observe(frame)
        r_expected = self._expected_radius_px(frame)
        if self._yolo:
            # A cut-off pad's centre from its uncut side; cut on both axes, with the radius
            # expected from the height (YoloDetector.detect, pad_centre).
            det = self.pad.best(frame.image, radius_hint=r_expected)
        else:
            det = self.pad.best(frame.image)
        if det is None:
            return None
        if r_expected is not None and 2 * r_expected / frame.image.shape[0] > 1.3 * self.max_fill:
            # Closer than the detector works: what it reports is a guess from a piece of
            # the pad (measured: the centre can be off by more than a radius, either way).
            return None
        res = pad_offset(frame, det, self.target.size_m / 2, self.body_above_gear_m)
        if res is None:
            return None
        return TargetObservation(frame.t_capture, res[0], det)

    def _expected_radius_px(self, frame: Frame) -> float | None:
        """The pad's radius in the image, from the flight controller's height (looking
        about straight down)."""
        cam_w = frame.attitude @ frame.cam_pos_body
        cam_h = frame.altitude + self.body_above_gear_m + cam_w[2] - HELIPAD_TOP_M
        return frame.K[0, 0] * self.target.size_m / 2 / cam_h if cam_h > 0.05 else None

    def nominal_cost_ms(self, dev: Device, resolution: tuple[int, int]) -> float:
        """Time of one frame of ``resolution`` (w, h) on ``dev``, before flying: exact for
        ArUco and a network (fixed work per frame); for a classical detector the time of
        an empty frame, a lower bound (its contour work grows with what is in view)."""
        w, h = resolution
        if self.aruco is not None:
            return dev.aruco_vga_ms * w * h / (640 * 480)
        blank = np.full((h, w, 3), 128, np.uint8)
        if self._yolo:
            self.pad.best(blank, radius_hint=None)
        else:
            self.pad.best(blank)
        return self.pad.cost_ms(dev)

    def cost_ms(self, dev: Device) -> float:
        """Time of the last frame's work on ``dev``."""
        if self.aruco is not None:
            return dev.aruco_vga_ms * self._pixels / (640 * 480)
        return self.pad.cost_ms(dev)
