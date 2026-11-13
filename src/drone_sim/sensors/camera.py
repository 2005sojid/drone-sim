"""A camera as a sensor: what a real board would actually receive.

MuJoCo renders a perfect pinhole image. A real camera adds, in this order:

1. motion blur: the scene moves during the exposure (rotation and translation);
2. lens distortion: wide lenses bend straight lines (radial model, k1);
3. sensor noise.

The intrinsics (focal length, principal point) follow from the profile's field of view and
resolution, exactly as a calibration would report them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import mujoco
import numpy as np

from drone_sim.config import CameraConfig
from drone_sim.physics.world import DroneState

PROP_GROUP = 1
# OpenCV camera frame (x right, y down, z forward) from MuJoCo's (x right, y up, z backward).
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


# The CV camera always renders with these settings, whatever the graphics preset of the
# window: what the detector sees must not depend on the host's GPU or quality setting.
SENSOR_SHADOW = 4096
SENSOR_SHADOW_RANGE_M = 6.0  # the camera never sees further than ~6 m around the drone
SENSOR_SAMPLES = 4
AE_TARGET = 0.45  # mean brightness auto exposure aims for (~18 % grey after gamma)
AE_SPEED = 0.5  # share of the way to the right exposure it moves each frame


def open_renderer(
    model: mujoco.MjModel,
    width: int,
    height: int,
    samples: int,
    shadow: int,
    shadow_range_m: float | None = None,
) -> mujoco.Renderer:
    """A MuJoCo renderer with its own MSAA and shadow-map size.

    The GL context sizes its offscreen buffer, MSAA and shadow map from ``model.vis`` at
    creation. Setting them to exactly this renderer's needs (and restoring them after)
    lets each renderer use any window size and keeps small renderers small.
    ``shadow_range_m``: half-size of the area around the drone that gets shadows (the
    smaller, the sharper the shadow edges for the same map size).
    """
    g, q, mp = model.vis.global_, model.vis.quality, model.vis.map
    saved = (g.offwidth, g.offheight, q.offsamples, q.shadowsize, mp.shadowclip)
    g.offwidth, g.offheight = int(width), int(height)
    q.offsamples, q.shadowsize = int(samples), int(shadow)
    if shadow_range_m is not None:
        mp.shadowclip = shadow_range_m / model.stat.extent
    try:
        return mujoco.Renderer(model, height=int(height), width=int(width))
    finally:
        g.offwidth, g.offheight, q.offsamples, q.shadowsize, mp.shadowclip = saved


def close_renderer(renderer: mujoco.Renderer) -> None:
    """Close a MuJoCo renderer without breaking the others.

    ``Renderer.close`` frees its GPU resources in whatever GL context is current, which may
    belong to another renderer (whose next frames then come out black). Make its own
    context current first.
    """
    ctx = getattr(renderer, "_gl_context", None)
    if ctx is not None:
        ctx.make_current()
    renderer.close()


@dataclass
class Frame:
    image: np.ndarray  # H x W x 3 RGB uint8, as delivered to the CV code
    t_capture: float  # simulated time the exposure happened
    seq: int
    K: np.ndarray
    dist: np.ndarray
    cam_to_body: np.ndarray  # rotates OpenCV-camera vectors into the body frame (FLU)
    cam_pos_body: np.ndarray
    attitude: np.ndarray  # estimated body->world rotation at capture (timestamp-synced)
    position: np.ndarray  # estimated position at capture
    altitude: float  # estimated altitude at capture
    blur_px: float = 0.0
    meta: dict = field(default_factory=dict)
    exposure_ms: float = 0.0  # what the exposure actually was (auto exposure)
    gain: float = 1.0

    @property
    def pixels(self) -> int:
        return int(self.image.shape[0] * self.image.shape[1])


def undistort_radius(rd: np.ndarray, k1: float) -> np.ndarray:
    """Solve r_d = r_u (1 + k1 r_u^2) for r_u (normalised image radius) by Newton's method.

    Starts from r_u = r_d and stays on the monotonic branch for radii the constructor
    accepts; raises if it does not converge (instead of returning a wrong image)."""
    ru = np.array(rd, dtype=np.float64)
    if k1 == 0:
        return ru
    for _ in range(30):
        g = ru * (1 + k1 * ru * ru) - rd
        ru = ru - g / (1 + 3 * k1 * ru * ru)
    residual = float(np.max(np.abs(ru * (1 + k1 * ru * ru) - rd), initial=0.0))
    if not residual < 1e-9 or (k1 < 0 and np.max(ru, initial=0.0) * math.sqrt(-3 * k1) >= 1):
        raise ValueError(f"lens distortion k1={k1} cannot be inverted over the image")
    return ru


class CameraSensor:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: CameraConfig,
        camera_name: str,
        body_id: int,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.camera_name = camera_name
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.cam_id < 0:
            raise ValueError(f"camera '{camera_name}' not in the model")
        self.width, self.height = cfg.resolution
        self.option = mujoco.MjvOption()
        self.option.geomgroup[PROP_GROUP] = 0
        self.rng = np.random.default_rng(seed)
        self.seq = 0

        # The datasheet FOV (horizontal) is that of the real, distorted image: choose the
        # focal length so that the left/right image edges see exactly that angle.
        k1 = cfg.distortion_k1
        t = math.tan(math.radians(cfg.fov_deg) / 2)
        if not 0 < t < 20:
            raise ValueError(f"fov_deg {cfg.fov_deg} must be between 0 and ~174 degrees")
        f = (self.width / 2) / (t * (1 + k1 * t * t)) if 1 + k1 * t * t > 0 else -1.0
        # Barrel distortion x_d = x_u (1 + k1 x_u^2) only maps outward up to
        # x_u = 1/sqrt(-3 k1), where x_d peaks at 2 / (3 sqrt(-3 k1)). A corner beyond that
        # has no ray: the lens model is not valid there.
        corner = math.hypot(self.width / 2, self.height / 2) / f if f > 0 else math.inf
        if k1 < 0 and corner > 0.95 * 2 / (3 * math.sqrt(-3 * k1)):
            raise ValueError(
                f"distortion_k1 {k1} is too strong for a {cfg.fov_deg} deg, "
                f"{cfg.resolution[0]}x{cfg.resolution[1]} camera (the image corners have no ray)"
            )
        self.K = np.array(
            [[f, 0, (self.width - 1) / 2], [0, f, (self.height - 1) / 2], [0, 0, 1.0]]
        )
        self.dist = np.array([k1, 0.0, 0.0, 0.0, 0.0])
        # Barrel distortion pulls in light from outside the pinhole frame, so the ideal
        # image is rendered with a margin (same focal length, wider field of view).
        self._maps, (mx, my) = self._distortion_maps() if k1 else (None, (0, 0))
        self.render_size = (self.width + 2 * mx, self.height + 2 * my)
        self.render_fovy = math.degrees(2 * math.atan((self.render_size[1] / 2) / f))
        self.renderer = open_renderer(
            model, *self.render_size, SENSOR_SAMPLES, SENSOR_SHADOW, SENSOR_SHADOW_RANGE_M
        )

        # Extrinsics in the body frame, read from the model: once for a camera on the frame,
        # every frame for one on an arm (the arm's joint angles are known to the computer:
        # serial servos report them, hobby ones are where they were told within ~0.5 deg).
        self.body_id = body_id
        self.on_arm = int(model.cam_bodyid[self.cam_id]) != body_id
        mujoco.mj_forward(model, data)
        self._extrinsics(data)
        self._noise_bank: np.ndarray | None = None
        self._ae: float | None = None  # auto exposure: brightness factor it has settled on

    def _extrinsics(self, data: mujoco.MjData) -> None:
        r_wb = data.xmat[self.body_id].reshape(3, 3)
        r_wc = data.cam_xmat[self.cam_id].reshape(3, 3)
        self.cam_to_body = r_wb.T @ r_wc @ _MJ_TO_CV
        self.cam_pos_body = r_wb.T @ (data.cam_xpos[self.cam_id] - data.xpos[self.body_id])

    def close(self) -> None:
        close_renderer(self.renderer)

    def _distortion_maps(self):
        """For each output (distorted) pixel, where to sample the ideal pinhole render.

        Returns the maps (in the coordinates of a render with a margin) and the margin."""
        h, w = self.height, self.width
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        xd, yd = (xs - cx) / f, (ys - cy) / f
        rd = np.hypot(xd, yd).astype(np.float64)
        ru = undistort_radius(rd, self.cfg.distortion_k1)
        scale = np.divide(ru, rd, out=np.ones_like(ru), where=rd > 0)
        map_x, map_y = xd * scale * f + cx, yd * scale * f + cy
        mx = max(0, math.ceil(max(-map_x.min(), map_x.max() - (w - 1))) + 1)
        my = max(0, math.ceil(max(-map_y.min(), map_y.max() - (h - 1))) + 1)
        maps = ((map_x + mx).astype(np.float32), (map_y + my).astype(np.float32))
        return maps, (mx, my)

    def _auto_exposure(self, img: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Brighten or darken the render as the camera's auto exposure would: exposure
        first (up to ``max_exposure_ms``), then analog gain (up to ``max_gain``). It settles
        over a few frames, like a real one, and a scene too dark for both stays dark."""
        cfg = self.cfg
        mean = max(float(img[::4, ::4].mean()) / 255.0, 1.0 / 255.0)
        want = AE_TARGET / mean
        self._ae = want if self._ae is None else self._ae * (want / self._ae) ** AE_SPEED
        exposure = min(max(cfg.exposure_ms * self._ae, 0.05), cfg.max_exposure_ms)
        gain = min(max(cfg.exposure_ms * self._ae / exposure, 1.0), cfg.max_gain)
        k = exposure / cfg.exposure_ms * gain
        if abs(k - 1.0) > 0.01:
            img = np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)
        return img, exposure, gain

    def _blur(
        self, img: np.ndarray, truth: DroneState, exposure_ms: float | None = None
    ) -> tuple[np.ndarray, float]:
        exposure = (self.cfg.exposure_ms if exposure_ms is None else exposure_ms) / 1000.0
        f = self.K[0, 0]
        w_cv = self.cam_to_body.T @ truth.angular_velocity
        v_cv = self.cam_to_body.T @ truth.velocity_body
        # Scene depth along the optical axis: the ground for a down-looking camera, a
        # typical 15 m for a forward-looking one.
        look_down = -float((truth.rotation @ self.cam_to_body[:, 2])[2])
        depth = max(truth.altitude, 0.3) / look_down if look_down > 0.3 else 15.0
        motion = exposure * f * np.array([w_cv[1] + v_cv[0] / depth, -w_cv[0] + v_cv[1] / depth])
        length = float(np.hypot(*motion))
        if length < 0.75:
            return img, length
        k = math.ceil(length) | 1
        kernel = np.zeros((k, k), np.float32)
        c = k // 2
        ang = math.atan2(motion[1], motion[0])
        dx, dy = math.cos(ang) * length / 2, math.sin(ang) * length / 2
        cv2.line(kernel, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 1)
        kernel /= max(kernel.sum(), 1e-6)
        return cv2.filter2D(img, -1, kernel), length

    def _add_noise(self, img: np.ndarray, gain: float = 1.0) -> np.ndarray:
        # Drawing ~1 M normal samples per frame is slow; a bank of pre-drawn noise fields
        # (twice the image height, read at a random row offset) is statistically the same
        # for a detector. Integer noise: the sensor's output is quantised anyway.
        h = img.shape[0]
        if self._noise_bank is None:
            shape = (4, 2 * h, *img.shape[1:])
            noise = self.rng.standard_normal(shape, dtype=np.float32) * self.cfg.noise_std
            self._noise_bank = np.rint(noise).astype(np.int16)
        k, off = int(self.rng.integers(len(self._noise_bank))), int(self.rng.integers(h))
        out = img.astype(np.int16)
        noise = self._noise_bank[k, off : off + h]
        # Gain amplifies the read noise with the signal.
        out += noise if gain == 1.0 else np.rint(noise * gain).astype(np.int16)
        np.clip(out, 0, 255, out=out)
        return out.astype(np.uint8)

    def capture(self, data: mujoco.MjData, truth: DroneState, estimate: DroneState) -> Frame:
        if self.on_arm:
            self._extrinsics(data)
        fovy = self.model.cam_fovy[self.cam_id]
        self.model.cam_fovy[self.cam_id] = self.render_fovy  # the render with its margin
        try:
            self.renderer.update_scene(data, camera=self.camera_name, scene_option=self.option)
        finally:
            self.model.cam_fovy[self.cam_id] = fovy
        img = self.renderer.render()
        exposure, gain = self.cfg.exposure_ms, 1.0
        if self.cfg.auto_exposure:
            img, exposure, gain = self._auto_exposure(img)
        img, blur = self._blur(img, truth, exposure)
        if self._maps is not None:
            img = cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        if self.cfg.noise_std > 0:
            img = self._add_noise(img, gain)
        self.seq += 1
        return Frame(
            image=img,
            t_capture=truth.time,
            seq=self.seq,
            K=self.K,
            dist=self.dist,
            cam_to_body=self.cam_to_body,
            cam_pos_body=self.cam_pos_body,
            attitude=estimate.rotation.copy(),
            position=estimate.position.copy(),
            altitude=estimate.altitude,
            blur_px=blur,
            exposure_ms=exposure,
            gain=gain,
        )
