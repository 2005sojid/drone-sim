"""Labelled camera frames for training and testing helipad detectors.

Every frame goes through exactly the camera model the drone uses in flight (motion blur,
lens distortion, sensor noise, and optionally the Wi-Fi link's JPEG), so a detector trained
or tuned here sees what it will see on the simulated drone. The labels come from geometry:
the pad's rim is projected through the same intrinsics and distortion.

Scenes are randomised (ground, light, pads, look-alikes, height, tilt, motion). The
*held-out* grounds (``HOLDOUT_GROUNDS``) never appear in training: testing on them shows how
a detector copes with a place it has not seen, which is the honest question for a drone.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np

from drone_sim.config import CameraConfig, DroneConfig
from drone_sim.physics.scene import (
    DISTRACTOR_KINDS,
    DOWN_CAMERA,
    DRONE_BODY,
    FPV_CAMERA,
    HELIPAD_RADIUS_M,
    HELIPAD_TOP_M,
    build_mjcf,
    distractor_geoms,
    helipad_geoms,
    scene_assets,
)
from drone_sim.sensors.camera import _MJ_TO_CV, CameraSensor

# MuJoCo texture attributes. "{a}" / "{b}" are replaced by jittered colours.
TRAIN_GROUNDS = {
    "grass": 'builtin="checker" rgb1="{a}" rgb2="{b}" mark="edge" markrgb="{b}"',
    "meadow": 'builtin="flat" rgb1="{a}" mark="random" random="0.25" markrgb="{b}"',
    "asphalt": 'builtin="flat" rgb1="{a}" mark="random" random="0.35" markrgb="{b}"',
    "concrete": 'builtin="checker" rgb1="{a}" rgb2="{b}" mark="edge" markrgb="0.45 0.45 0.45"',
    "dirt": 'builtin="flat" rgb1="{a}" mark="random" random="0.2" markrgb="{b}"',
}
HOLDOUT_GROUNDS = {
    "sand": 'builtin="flat" rgb1="{a}" mark="random" random="0.15" markrgb="{b}"',
    "tiles": 'builtin="checker" rgb1="{a}" rgb2="{b}" mark="edge" markrgb="0.2 0.2 0.2"',
}
_GROUND_COLOURS = {  # base rgb of (a, b); each scene jitters them
    "grass": ((0.42, 0.55, 0.33), (0.36, 0.49, 0.29)),
    "meadow": ((0.30, 0.45, 0.22), (0.50, 0.55, 0.30)),
    "asphalt": ((0.24, 0.24, 0.25), (0.40, 0.40, 0.40)),
    "concrete": ((0.62, 0.61, 0.58), (0.56, 0.55, 0.53)),
    "dirt": ((0.45, 0.35, 0.25), (0.35, 0.27, 0.20)),
    "sand": ((0.80, 0.72, 0.55), (0.70, 0.62, 0.47)),
    "tiles": ((0.70, 0.70, 0.70), (0.35, 0.35, 0.37)),
}
_REPEAT = {"grass": 0.5, "meadow": 1.0, "asphalt": 1.5, "concrete": 0.25, "dirt": 1.0,
           "sand": 1.5, "tiles": 0.4}  # fmt: skip


@dataclass
class Pad:
    x: float
    y: float
    yaw_deg: float
    radius: float


@dataclass
class Box:
    """A labelled helipad in the image: pixel box (clipped to the image) and centre."""

    x0: float
    y0: float
    x1: float
    y1: float
    cx: float  # the pad centre's projection (may be outside the image)
    cy: float
    visible: float  # share of the pad's (projected) area inside the image
    distance_m: float  # camera to pad centre
    radius_px: float  # largest rim-to-centre distance in the image (~ the semi-major axis,
    # 1-2 % more when tilted); scoring uses it as the pad's size, not for distances
    radius_m: float = 0.0  # the pad's real radius (test pads vary in size)

    @property
    def size(self) -> float:
        return max(self.x1 - self.x0, self.y1 - self.y0)


@dataclass
class Sample:
    image: np.ndarray
    boxes: list[Box]
    camera: CameraConfig
    K: np.ndarray
    dist: np.ndarray
    height_m: float  # camera height above the ground
    blur_px: float
    ground: str
    meta: dict = field(default_factory=dict)


@dataclass
class SceneSpec:
    ground: str
    ground_texture: str
    ground_repeat: float
    sun_dir: tuple[float, float, float]
    sun_diffuse: float
    ambient: float
    pads: list[Pad]
    scenery: str


def _jitter(rgb, rng) -> str:
    """Brighter or darker by up to 15 %, and a slight tint (+-0.015 per channel)."""
    k = rng.uniform(0.85, 1.15)
    return " ".join(f"{min(max(c * k + rng.uniform(-0.015, 0.015), 0.0), 1.0):.3f}" for c in rgb)


def random_scene(rng: np.random.Generator, holdout: bool = False, area_m: float = 8.0) -> SceneSpec:
    """A random patch of ground with 0-2 helipads and 2-6 look-alikes in an area_m square."""
    grounds = HOLDOUT_GROUNDS if holdout else TRAIN_GROUNDS
    ground = str(rng.choice(list(grounds)))
    a, b = _GROUND_COLOURS[ground]
    texture = grounds[ground].format(a=_jitter(a, rng), b=_jitter(b, rng))
    elev = math.radians(rng.uniform(35, 90))  # sun elevation
    az = rng.uniform(0, 2 * math.pi)
    sun = (math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az), -math.sin(elev))
    placed: list[tuple[float, float, float]] = []  # (x, y, keep-out radius)

    def spot(r: float) -> tuple[float, float] | None:
        for _ in range(40):
            x, y = rng.uniform(-area_m / 2, area_m / 2, 2)
            if all(math.hypot(x - px, y - py) > r + pr + 0.2 for px, py, pr in placed):
                placed.append((x, y, r))
                return float(x), float(y)
        return None

    geoms: list[str] = []
    pads: list[Pad] = []
    for _ in range(int(rng.choice([0, 1, 1, 1, 2]))):
        r = HELIPAD_RADIUS_M * rng.uniform(0.7, 1.4)
        xy = spot(r)
        if xy is None:
            continue
        pad = Pad(xy[0], xy[1], float(rng.uniform(0, 360)), r)
        pads.append(pad)
        geoms += helipad_geoms(pad.x, pad.y, pad.yaw_deg, pad.radius)
    for _ in range(int(rng.integers(2, 7))):
        kind = str(rng.choice(DISTRACTOR_KINDS))
        scale = float(rng.uniform(0.7, 1.4))
        xy = spot(1.2 * scale)
        if xy is not None:
            geoms += distractor_geoms(kind, xy[0], xy[1], float(rng.uniform(0, 360)), scale)
    return SceneSpec(
        ground=ground,
        ground_texture=texture,
        ground_repeat=_REPEAT[ground] * rng.uniform(0.7, 1.4),
        sun_dir=sun,
        sun_diffuse=float(rng.uniform(0.35, 0.75)),
        ambient=float(rng.uniform(0.22, 0.45)),
        pads=pads,
        scenery="\n    ".join(geoms),
    )


def project_pad(pad: Pad, r_wc: np.ndarray, c_w: np.ndarray, k_mat, dist, size) -> Box | None:
    """Pixel box of a pad seen from a camera (OpenCV axes r_wc, position c_w)."""
    w, h = size
    k1 = float(dist[0])
    a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    rim = np.stack(
        [
            pad.x + pad.radius * np.cos(a),
            pad.y + pad.radius * np.sin(a),
            np.full_like(a, HELIPAD_TOP_M),
        ],
        axis=1,
    )
    centre = np.array([[pad.x, pad.y, HELIPAD_TOP_M]])
    pts_c = (np.vstack([rim, centre]) - c_w) @ r_wc  # rows: r_wc.T @ (p - c)
    front = pts_c[:, 2] > 0.05
    if not front[-1] or front[:-1].sum() < 3:
        return None  # the pad's centre is behind the camera: not a view of a pad below
    # Rim points behind the camera or beyond where the lens model is valid are far outside
    # the frame: drop the first, pull the second in to the edge of the valid zone (still
    # outside the frame), so a pad seen partly - close up, through a strong lens - keeps
    # its label. Its "visible" share is then unknown: capped below "must be found".
    partial = not front.all()
    pts_c = pts_c[front]
    xn = pts_c[:, :2] / pts_c[:, 2:3]
    r2 = np.sum(xn * xn, axis=1)
    if k1 < 0:
        r2_max = 1.0 / (-3.0 * k1)  # r_d(r_u) peaks here and folds back beyond
        beyond = r2 >= r2_max
        if beyond[-1]:
            return None  # the centre itself is far outside the frame
        if beyond.any():
            partial = True
            xn[beyond] *= np.sqrt(0.999 * r2_max / r2[beyond])[:, None]
            r2 = np.sum(xn * xn, axis=1)
    uv = xn * (1 + k1 * r2)[:, None] * k_mat[0, 0] + k_mat[:2, 2]
    # The box is around the part of the pad inside the frame: clip the rim polygon, then
    # take its extent (clipping the whole pad's box would be too wide for a pad seen only
    # at a corner of the frame).
    seen = _clip_to_frame(uv[:-1], w - 1.0, h - 1.0)
    full = _area(uv[:-1])
    if len(seen) < 3 or full <= 0:
        return None
    cx0, cy0 = seen.min(axis=0)
    cx1, cy1 = seen.max(axis=0)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    share = min(1.0, _area(seen) / full)
    return Box(
        float(cx0),
        float(cy0),
        float(cx1),
        float(cy1),
        float(uv[-1, 0]),
        float(uv[-1, 1]),
        float(share) if not partial else float(min(0.5, share)),
        float(np.linalg.norm(pts_c[-1])),
        float(np.max(np.linalg.norm(uv[:-1] - uv[-1], axis=1))),
        float(pad.radius),
    )


def _area(poly: np.ndarray) -> float:
    """Shoelace area of a polygon (rows: x, y)."""
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _clip_to_frame(poly: np.ndarray, x_max: float, y_max: float) -> np.ndarray:
    """Sutherland-Hodgman: the part of a convex polygon inside [0, x_max] x [0, y_max]."""
    pts = [np.asarray(p, float) for p in poly]
    for axis, bound, keep_below in (
        (0, 0.0, False),
        (0, x_max, True),
        (1, 0.0, False),
        (1, y_max, True),
    ):

        def inside(p, axis=axis, bound=bound, keep_below=keep_below):
            return p[axis] <= bound if keep_below else p[axis] >= bound

        out = []
        for i, q in enumerate(pts):
            p = pts[i - 1]
            if inside(q):
                if not inside(p):
                    out.append(p + (q - p) * (bound - p[axis]) / (q[axis] - p[axis]))
                out.append(q)
            elif inside(p):
                out.append(p + (q - p) * (bound - p[axis]) / (q[axis] - p[axis]))
        pts = out
        if not pts:
            break
    return np.array(pts).reshape(-1, 2)


def _rpy_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, yaw]), "xyz")
    return q


class SceneRenderer:
    """One scene, rendered from any drone pose through the profile's landing camera."""

    def __init__(self, cfg: DroneConfig, scene: SceneSpec, camera: CameraConfig, seed: int = 0):
        xml = build_mjcf(
            cfg,
            scenery=scene.scenery,
            ground_texture=scene.ground_texture,
            ground_repeat=scene.ground_repeat,
            sun_dir=scene.sun_dir,
            sun_diffuse=scene.sun_diffuse,
            ambient=scene.ambient,
        )
        self.scene = scene
        self.model = mujoco.MjModel.from_xml_string(xml, scene_assets())
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, DRONE_BODY)
        name = DOWN_CAMERA if cfg.down_camera is not None else FPV_CAMERA
        self.sensor = CameraSensor(self.model, self.data, camera, name, self.body_id, seed)
        self.cam_id = self.sensor.cam_id

    def close(self) -> None:
        self.sensor.close()

    def render(
        self,
        pos: np.ndarray,
        rpy: tuple[float, float, float],
        velocity_body: np.ndarray | None = None,
        angular_velocity: np.ndarray | None = None,
    ) -> Sample:
        d = self.data
        d.qpos[:3] = pos
        d.qpos[3:7] = _rpy_quat(*rpy)
        d.qvel[:] = 0
        mujoco.mj_forward(self.model, d)
        R = d.xmat[self.body_id].reshape(3, 3).copy()
        truth = SimpleNamespace(
            time=0.0,
            rotation=R,
            position=np.array(pos, float),
            altitude=float(pos[2]),
            velocity_body=np.zeros(3) if velocity_body is None else velocity_body,
            angular_velocity=np.zeros(3) if angular_velocity is None else angular_velocity,
        )
        frame = self.sensor.capture(d, truth, truth)
        R_wc = d.cam_xmat[self.cam_id].reshape(3, 3) @ _MJ_TO_CV
        c_w = d.cam_xpos[self.cam_id].copy()
        size = (self.sensor.width, self.sensor.height)
        boxes = [
            b
            for pad in self.scene.pads
            if (b := project_pad(pad, R_wc, c_w, frame.K, frame.dist, size)) is not None
        ]
        return Sample(
            frame.image,
            boxes,
            self.sensor.cfg,
            frame.K,
            frame.dist,
            float(c_w[2]),
            frame.blur_px,
            self.scene.ground,
        )


def vary_camera(cam: CameraConfig, rng: np.random.Generator) -> CameraConfig:
    """The same kind of camera, a different unit and setting: exposure, noise, lens."""
    return dataclasses.replace(
        cam,
        exposure_ms=cam.exposure_ms * float(rng.uniform(0.6, 1.6)),
        noise_std=cam.noise_std * float(rng.uniform(0.7, 1.5)),
        distortion_k1=cam.distortion_k1 * float(rng.uniform(0.6, 1.4)),
    )


def generate(
    profiles: list[DroneConfig],
    n_frames: int,
    seed: int,
    holdout: bool = False,
    frames_per_scene: int = 12,
    max_height_m: float = 9.0,
    jpeg_quality: tuple[int, int] | None = (35, 90),
) -> Iterator[Sample]:
    """Random labelled frames. 80 % are aimed at a pad (~60 % end up with one in view:
    aimed with an offset, or the scene has none), the rest at look-alikes only."""
    rng = np.random.default_rng(seed)
    made = 0
    while made < n_frames:
        cfg = profiles[int(rng.integers(len(profiles)))]
        scene = random_scene(rng, holdout)
        cam = vary_camera(cfg.landing_camera, rng)
        r = SceneRenderer(cfg, scene, cam, seed=int(rng.integers(1 << 30)))
        try:
            for _ in range(min(frames_per_scene, n_frames - made)):
                h = float(math.exp(rng.uniform(math.log(0.5), math.log(max_height_m))))
                footprint = h * math.tan(math.radians(cam.fov_deg) / 2)
                if scene.pads and rng.random() < 0.8:
                    pad = scene.pads[int(rng.integers(len(scene.pads)))]
                    xy = np.array([pad.x, pad.y]) + rng.uniform(-0.8, 0.8, 2) * footprint
                else:
                    xy = rng.uniform(-4, 4, 2)
                tilt = np.clip(rng.normal(0, math.radians(8), 2), -0.45, 0.45)
                pose = (float(tilt[0]), float(tilt[1]), float(rng.uniform(-math.pi, math.pi)))
                # Motion during the exposure: landing is slow (~0.5 m/s, ~0.5 rad/s), with
                # a tail of gust corrections.
                v = rng.normal(0, 0.6, 3) * [1, 1, 0.5]
                w = rng.normal(0, 0.5, 3) * [1, 1, 0.5] * (3.0 if rng.random() < 0.1 else 1.0)
                s = r.render(np.array([xy[0], xy[1], h]), pose, v, w)
                if jpeg_quality is not None and rng.random() < 0.5:
                    q = int(rng.integers(*jpeg_quality))
                    _, buf = cv2.imencode(
                        ".jpg", s.image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q]
                    )
                    s.image = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
                    s.meta["jpeg"] = q
                s.meta["profile"] = cfg.name
                made += 1
                yield s
        finally:
            r.close()


def write_yolo(samples, out_dir: Path, split: str, min_visible: float = 0.15, min_px: float = 4.0):
    """Ultralytics / YOLO txt format: images/<split>/N.png, labels/<split>/N.txt."""
    img_dir, lbl_dir = out_dir / "images" / split, out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, s in enumerate(samples):
        h, w = s.image.shape[:2]
        cv2.imwrite(str(img_dir / f"{i:06d}.png"), s.image[:, :, ::-1])
        lines = []
        for b in s.boxes:
            if b.visible < min_visible or b.size < min_px:
                continue
            lines.append(
                f"0 {(b.x0 + b.x1) / 2 / w:.6f} {(b.y0 + b.y1) / 2 / h:.6f} "
                f"{(b.x1 - b.x0) / w:.6f} {(b.y1 - b.y0) / h:.6f}"
            )
        (lbl_dir / f"{i:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n += 1
    return n
