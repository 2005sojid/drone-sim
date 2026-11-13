"""ArUco marker detection and pose estimation: real OpenCV, on the degraded camera image.

Nothing here is simulated: this is the exact code you would run on the drone. It gets the
same blur, noise, distortion and JPEG artefacts a real camera would deliver, so it fails
the same way (too far, too blurred, marker leaving the frame, shadow across it...).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from drone_sim.sensors.camera import Frame


@dataclass
class MarkerDetection:
    marker_id: int
    corners: np.ndarray  # (4, 2) pixels
    position_cam: np.ndarray  # marker centre in the OpenCV camera frame, m
    size_px: float  # mean edge length in the image
    reprojection_error: float  # px
    rotation_cam: np.ndarray | None = None  # marker axes in the camera frame (3x3)

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.position_cam))


@dataclass
class TargetObservation:
    """A detection turned into "where is the target relative to me", world-aligned."""

    t_capture: float
    offset_world: np.ndarray  # target minus drone, x/y/z in world axes (z < 0: below)
    detection: MarkerDetection
    yaw_world: float | None = None  # the target's heading (rad), when the marker gives it

    @property
    def height(self) -> float:
        return float(-self.offset_world[2])

    @property
    def horizontal_error(self) -> float:
        return float(np.hypot(*self.offset_world[:2]))


class ArucoDetector:
    """``marker_sizes``: id -> black-square edge (m). ``offsets``: id -> where the marker's
    centre is in the target's frame (x, y, m; optionally z, its height above the target:
    negative for a marker on the ground beside a box the target is on top of); the target
    is then the point those offsets are measured from (a dock's landing point), found from
    whichever marker is in view.
    Marker axes: x to the right of the printed sheet, y up it, as OpenCV's corner order
    defines them; the target frame is the marker's frame (a dock prints them unrotated)."""

    def __init__(
        self,
        marker_sizes: dict[int, float],
        dictionary: int,
        offsets: dict[int, tuple[float, ...]] | None = None,
        prefer: tuple[int, ...] = (),
        prefer_min_px: float = 26.0,
    ) -> None:
        self.marker_sizes = marker_sizes
        self.offsets = offsets or {}
        self.prefer = prefer
        # A small marker far away is found before its pose is any good (13 px: its corners
        # a pixel off make it 15 % too far, flown: 20 cm at 1.5 m): prefer it from here.
        self.prefer_min_px = prefer_min_px
        # Where the object really sits (x, y) from where the other markers put it (it was
        # placed by hand): learned while both are in view, applied when only the others
        # are. Not its height: it stands on the ground, a known box height up.
        self.bias: np.ndarray | None = None
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dictionary), params
        )

    def detect(self, frame: Frame) -> list[MarkerDetection]:
        gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return []
        found = []
        for c, marker_id in zip(corners, ids.ravel(), strict=True):
            size = self.marker_sizes.get(int(marker_id))
            if size is None:
                continue
            h = size / 2
            obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
            img_pts = c.reshape(4, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(
                obj, img_pts, frame.K, frame.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj, rvec, tvec, frame.K, frame.dist)
            err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - img_pts, axis=1)))
            edges = np.linalg.norm(np.roll(img_pts, -1, axis=0) - img_pts, axis=1)
            found.append(
                MarkerDetection(
                    int(marker_id),
                    img_pts,
                    tvec.ravel(),
                    float(edges.mean()),
                    err,
                    cv2.Rodrigues(rvec)[0],
                )
            )
        return found

    @staticmethod
    def to_world_offset(frame: Frame, det: MarkerDetection) -> np.ndarray:
        """Target position relative to the drone, rotated into world axes.

        Uses the flight controller's attitude estimate at the moment of capture, as a real
        companion computer does with timestamp-synced telemetry, so attitude errors show up
        as position errors that grow with height.
        """
        p_body = frame.cam_to_body @ det.position_cam + frame.cam_pos_body
        return frame.attitude @ p_body

    def observe(self, frame: Frame) -> TargetObservation | None:
        detections = self.detect(frame)
        if not detections:
            return None
        # A preferred marker when it is in view (one on the object itself: a marker beside
        # it turns every degree of its pose error into ~7 mm per 40 cm of offset), else
        # the largest in the picture.
        chosen = [d for d in detections
                  if d.marker_id in self.prefer and d.size_px >= self.prefer_min_px]  # fmt: skip
        best = max(chosen or detections, key=lambda d: d.size_px)
        offset, yaw = self._target(frame, best)
        if self.prefer:
            others = [d for d in detections if d.marker_id not in self.prefer]
            if chosen and others:
                ref, _ = self._target(frame, max(others, key=lambda d: d.size_px))
                gap = np.array([offset[0] - ref[0], offset[1] - ref[1], 0.0])
                self.bias = gap if self.bias is None else self.bias + 0.2 * (gap - self.bias)
            elif best.marker_id not in self.prefer and self.bias is not None:
                # (Not to the preferred marker's own reading when it is too small to be
                # chosen but still the largest: the bias corrects the other markers.)
                offset = offset + self.bias
        return TargetObservation(frame.t_capture, offset, best, yaw)

    def _target(self, frame: Frame, det: MarkerDetection) -> tuple[np.ndarray, float | None]:
        """The target relative to the drone (world axes) from one marker, and its heading."""
        offset = self.to_world_offset(frame, det)
        if det.rotation_cam is None:
            return offset, None
        r_wm = frame.attitude @ frame.cam_to_body @ det.rotation_cam  # marker -> world
        yaw = float(np.arctan2(r_wm[1, 0], r_wm[0, 0]))
        ox, oy, *oz = self.offsets.get(det.marker_id, (0.0, 0.0))
        return offset - r_wm @ np.array([ox, oy, oz[0] if oz else 0.0]), yaw
