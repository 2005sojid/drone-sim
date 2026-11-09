"""Pieces of the real world in the simulator: a floor from a phone photo.

Print a marker (``drone-sim floor-photo --print-marker``), lay it on the floor, and photograph
the floor around it from about a metre up, at any angle. The marker's four corners, whose
real size is known, give the homography from the photo to the floor plane: the photo is
turned into a top-down tile of known size (``tile_m``), the marker painted out of it (so
it is not mistaken for a dock's marker), and the room YAML points at it (docs/real-world.md).

What it does not give: how well the optical-flow sensor tracks that floor. That still comes
from the room's ``surface`` (measured for carpet and a plain table, estimated otherwise).

Limits: the floor must be flat; the phone's lens distortion is ignored (an iPhone's main
camera is corrected in its processing); corner errors grow away from the marker, so a
bigger marker and a tile not much larger than a metre keep the scale within a few percent.
"""

from __future__ import annotations

import cv2
import numpy as np

PHOTO_DICT = cv2.aruco.DICT_4X4_50
PHOTO_MARKER_ID = 40  # not one the docks or the field use (0-2)


def marker_sheet(size_m: float = 0.15, dpi: int = 300) -> np.ndarray:
    """The marker to print, with a white margin (grey image). Check its printed black
    square with a ruler: that edge is ``--marker-size``."""
    px = round(size_m / 0.0254 * dpi)
    d = cv2.aruco.getPredefinedDictionary(PHOTO_DICT)
    img = cv2.aruco.generateImageMarker(d, PHOTO_MARKER_ID, px)
    m = px // 6
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def find_marker(gray: np.ndarray) -> np.ndarray:
    """The photo marker's corners (4, 2) in the image: top-left, top-right, bottom-right,
    bottom-left of the printed sheet."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(PHOTO_DICT), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is not None:
        for c, i in zip(corners, ids.ravel(), strict=True):
            if int(i) == PHOTO_MARKER_ID:
                return c.reshape(4, 2).astype(np.float64)
    raise ValueError(f"no ArUco 4x4 marker id {PHOTO_MARKER_ID} in the photo")


def rectify_floor(
    image_bgr: np.ndarray, marker_size_m: float, tile_m: float = 1.0, px: int = 1024
) -> tuple[np.ndarray, float]:
    """A top-down tile ``tile_m`` square centred on the marker, ``px`` pixels across, with
    the marker painted out; and the share of the tile the photo covered (the rest is
    filled from what it did cover)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    corners = find_marker(gray)
    s = px / tile_m  # pixels per metre in the tile
    h = marker_size_m / 2 * s
    c = px / 2
    dst = np.array([[c - h, c - h], [c + h, c - h], [c + h, c + h], [c - h, c + h]])
    hom = cv2.getPerspectiveTransform(corners.astype(np.float32), dst.astype(np.float32))
    tile = cv2.warpPerspective(image_bgr, hom, (px, px), flags=cv2.INTER_AREA)
    seen = cv2.warpPerspective(
        np.full(gray.shape, 255, np.uint8), hom, (px, px), flags=cv2.INTER_NEAREST
    )
    # Paint out the marker with its white margin, and whatever the photo did not cover.
    hole = np.zeros((px, px), np.uint8)
    m = int(np.ceil(h * 8 / 6)) + 2
    hole[int(c) - m : int(c) + m, int(c) - m : int(c) + m] = 255
    hole[seen == 0] = 255
    covered = float((seen > 0).mean())
    tile = cv2.inpaint(tile, hole, 5, cv2.INPAINT_TELEA)
    return tile, covered
