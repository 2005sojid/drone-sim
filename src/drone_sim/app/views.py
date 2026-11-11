"""Camera views rendered with MuJoCo's offscreen renderer.

chase  third-person camera behind the drone, follows its heading smoothly
fpv    the drone's own camera (mount, tilt and field of view from the profile)
pilot  standing next to the home pad looking at the drone: line-of-sight flying, the way
       a beginner flies a real drone
down   the downward (landing) camera, if the drone has one: the scene as rendered, before
       the camera model's blur, noise and compression (the CV input shows those)
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from drone_sim.physics.scene import DOWN_CAMERA, FPV_CAMERA
from drone_sim.physics.world import DroneState
from drone_sim.sensors.camera import close_renderer, open_renderer

VIEWS = ("chase", "fpv", "pilot")  # the main view (C)
ONBOARD = {"fpv": FPV_CAMERA, "down": DOWN_CAMERA}  # views from a camera on the drone
PROP_GROUP = 1


class ViewRenderer:
    def __init__(
        self,
        model: mujoco.MjModel,
        width: int,
        height: int,
        arm_length: float,
        samples: int = 4,
        shadow: int = 4096,
        shadow_range_m: float | None = None,
    ):
        self.model = model
        self.renderer = open_renderer(model, width, height, samples, shadow, shadow_range_m)
        self._settings = (width, height, samples, shadow, shadow_range_m)
        self.width, self.height = width, height
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.option = mujoco.MjvOption()
        self.fpv_option = mujoco.MjvOption()
        self.fpv_option.geomgroup[PROP_GROUP] = 0  # the drone's own props would fill the view
        self.chase_distance = float(np.clip(arm_length * 9.0, 0.45, 4.0))
        self.pilot_eye = np.array([-4.0, -1.5, 1.7])
        self._yaw = None
        self._lookat = None

    def close(self) -> None:
        close_renderer(self.renderer)

    def configure(
        self, width: int, height: int, samples: int, shadow: int, shadow_range_m=None
    ) -> bool:
        """Change size or quality; True if the GL renderer had to be re-created. The camera
        smoothing state is kept, so the view does not jump when the window is resized."""
        settings = (width, height, samples, shadow, shadow_range_m)
        if settings == self._settings:
            return False
        close_renderer(self.renderer)
        self.renderer = open_renderer(self.model, width, height, samples, shadow, shadow_range_m)
        self.width, self.height = width, height
        self._settings = settings
        return True

    def reset_smoothing(self) -> None:
        self._yaw = None
        self._lookat = None

    def _chase(self, state: DroneState, dt: float) -> None:
        yaw = math.degrees(state.euler[2])
        pos = state.position
        if self._yaw is None:
            self._yaw, self._lookat = yaw, pos.copy()
        k = min(1.0, dt * 3.0)
        diff = (yaw - self._yaw + 180.0) % 360.0 - 180.0
        self._yaw += diff * k
        self._lookat += (pos - self._lookat) * min(1.0, dt * 10.0)
        self.cam.lookat[:] = self._lookat
        self.cam.distance = self.chase_distance
        self.cam.azimuth = self._yaw
        self.cam.elevation = -18.0

    def _pilot(self, state: DroneState) -> None:
        target = state.position
        v = target - self.pilot_eye
        dist = float(np.linalg.norm(v))
        self.cam.lookat[:] = target
        self.cam.distance = max(dist, 0.1)
        self.cam.azimuth = math.degrees(math.atan2(v[1], v[0]))
        self.cam.elevation = math.degrees(math.asin(np.clip(v[2] / max(dist, 1e-6), -1, 1)))

    def render(self, data: mujoco.MjData, view: str, state: DroneState, dt: float) -> np.ndarray:
        if view in ONBOARD:
            self.renderer.update_scene(data, camera=ONBOARD[view], scene_option=self.fpv_option)
        else:
            if view == "chase":
                self._chase(state, dt)
            else:
                self._pilot(state)
            self.renderer.update_scene(data, camera=self.cam, scene_option=self.option)
        return self.renderer.render()
