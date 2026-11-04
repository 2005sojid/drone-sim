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

    @property
    def pixels(self) -> int:
        return int(self.image.shape[0] * self.image.shape[1])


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
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[PROP_GROUP] = 0
        self.rng = np.random.default_rng(seed)
        self.seq = 0

        fovy = math.radians(model.cam_fovy[self.cam_id])
        f = (self.height / 2) / math.tan(fovy / 2)
        self.K = np.array(
            [[f, 0, (self.width - 1) / 2], [0, f, (self.height - 1) / 2], [0, 0, 1.0]]
        )
        self.dist = np.array([cfg.distortion_k1, 0.0, 0.0, 0.0, 0.0])

        # Extrinsics in the body frame (fixed mount), read from the model.
        mujoco.mj_forward(model, data)
        r_wb = data.xmat[body_id].reshape(3, 3)
        r_wc = data.cam_xmat[self.cam_id].reshape(3, 3)
        self.cam_to_body = r_wb.T @ r_wc @ _MJ_TO_CV
        self.cam_pos_body = r_wb.T @ (data.cam_xpos[self.cam_id] - data.xpos[body_id])
        self._maps = self._distortion_maps() if cfg.distortion_k1 else None
        self._noise_bank: np.ndarray | None = None

    def close(self) -> None:
        close_renderer(self.renderer)

    def _distortion_maps(self):
        """For each output (distorted) pixel, where to sample the ideal pinhole render."""
        h, w = self.height, self.width
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        xd, yd = (xs - cx) / f, (ys - cy) / f
        xu, yu = xd.copy(), yd.copy()
        k1 = self.cfg.distortion_k1
        for _ in range(5):  # invert x_d = x_u (1 + k1 r_u^2) by fixed-point iteration
            scale = 1.0 + k1 * (xu * xu + yu * yu)
            xu, yu = xd / scale, yd / scale
        return (xu * f + cx).astype(np.float32), (yu * f + cy).astype(np.float32)

    def _blur(self, img: np.ndarray, truth: DroneState) -> tuple[np.ndarray, float]:
        exposure = self.cfg.exposure_ms / 1000.0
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

    def _add_noise(self, img: np.ndarray) -> np.ndarray:
        # Drawing ~1 M normal samples per frame is slow; a bank of pre-drawn noise fields,
        # picked and shifted at random, is statistically the same for a detector.
        if self._noise_bank is None:
            shape = (4, *img.shape)
            self._noise_bank = (
                self.rng.standard_normal(shape, dtype=np.float32) * self.cfg.noise_std
            )
        field_ = self._noise_bank[self.rng.integers(len(self._noise_bank))]
        field_ = np.roll(field_, int(self.rng.integers(img.shape[0])), axis=0)
        return np.clip(img + field_, 0, 255).astype(np.uint8)

    def capture(self, data: mujoco.MjData, truth: DroneState, estimate: DroneState) -> Frame:
        self.renderer.update_scene(data, camera=self.camera_name, scene_option=self.option)
        img = self.renderer.render()
        img, blur = self._blur(img, truth)
        if self._maps is not None:
            img = cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        if self.cfg.noise_std > 0:
            img = self._add_noise(img)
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
        )
