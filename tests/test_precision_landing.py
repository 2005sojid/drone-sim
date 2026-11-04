"""Camera, ArUco detection and the full precision landing. These render, so they need OpenGL
(on a headless Linux CI: MUJOCO_GL=osmesa)."""

import mujoco
import numpy as np
import pytest

from drone_sim.companion.runtime import VisionPipeline
from drone_sim.missions.precision_landing import Phase, run_landing
from drone_sim.physics.scene import LANDING_TARGET_XY
from drone_sim.physics.wind import WindConfig
from drone_sim.vehicle import Vehicle


def _gl_available() -> bool:
    try:
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        r = mujoco.Renderer(model, 8, 8)
        r.close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gl_available(), reason="no OpenGL for offscreen rendering")


def _place(v: Vehicle, xyz, yaw: float = 0.0) -> None:
    d = v.sim.data
    d.qpos[:3] = xyz
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[:] = 0
    mujoco.mj_forward(v.sim.model, d)
    v._state = v.sim.state()
    v._estimate = v._state


@pytest.mark.parametrize("profile", ["quad5_pi5_hailo", "quad450_jetson", "esp32_mini"])
@pytest.mark.parametrize("yaw", [0.0, 1.2])
def test_marker_offset_is_measured_in_world_axes(profile, yaw):
    v = Vehicle(profile, sensors="ideal")
    pipe = VisionPipeline(v)
    try:
        tx, ty = LANDING_TARGET_XY
        _place(v, (tx + 0.3, ty - 0.2, 2.0), yaw)
        frame = pipe.camera.capture(v.sim.data, v.state, v.estimate)
        obs = pipe.detector.observe(frame)
        assert obs is not None
        # marker minus drone: (-0.3, +0.2), whatever way the drone is facing
        np.testing.assert_allclose(obs.offset_world[:2], [-0.3, 0.2], atol=0.05)
        assert obs.height == pytest.approx(2.0, abs=0.1)
    finally:
        pipe.close()


def test_small_marker_images_give_poor_or_no_pose():
    v = Vehicle("esp32_mini", sensors="ideal")  # 320x240 camera
    pipe = VisionPipeline(v)
    try:
        tx, ty = LANDING_TARGET_XY
        _place(v, (tx, ty, 12.0))  # the marker is ~9 px wide
        obs = pipe.detector.observe(pipe.camera.capture(v.sim.data, v.state, v.estimate))
        if obs is not None:  # still decodable when perfectly still, but the range is poor
            assert obs.detection.size_px < 12
        _place(v, (tx, ty, 25.0))  # ~4 px: nothing to decode
        assert pipe.detector.observe(pipe.camera.capture(v.sim.data, v.state, v.estimate)) is None
    finally:
        pipe.close()


def test_ground_cv_is_late_by_the_link_and_onboard_is_not():
    late = {}
    for profile in ("quad5_pi5_hailo", "esp32_mini"):
        v = Vehicle(profile, sensors="ideal")
        pipe = VisionPipeline(v)
        try:
            for _ in range(int(1.0 / v.dt)):
                pipe.update()
                v.step()
            late[profile] = pipe.stats.last_latency
        finally:
            pipe.close()
    assert late["quad5_pi5_hailo"] < 0.06  # camera pipeline + Hailo/CPU
    assert late["esp32_mini"] > 0.12  # + Wi-Fi + JPEG


@pytest.mark.parametrize("profile", ["quad5_pi5_hailo", "quad450_jetson", "esp32_mini"])
def test_precision_landing_in_calm_air(profile):
    v = Vehicle(profile, seed=1)
    r = run_landing(v, seed=1)
    assert r.phase is Phase.LANDED, r.log
    assert r.error_m < 0.25
    assert not v.state.crashed


def test_precision_landing_in_wind():
    v = Vehicle("quad5_pi5_hailo", wind=WindConfig(4.0, 30.0, 1.0), seed=2)
    r = run_landing(v, seed=2)
    assert r.phase is Phase.LANDED, r.log
    assert r.error_m < 0.4


@pytest.mark.parametrize("profile", ["quad5_pi5_hailo", "esp32_mini"])
def test_distorted_camera_has_no_black_corners_and_the_datasheet_fov(profile):
    """Barrel distortion pulls in light from outside the pinhole frame: the camera renders
    a margin for it, and its focal length makes the image edge see the spec'd FOV."""
    import cv2

    from drone_sim.physics.scene import FPV_CAMERA
    from drone_sim.sensors.camera import CameraSensor

    v = Vehicle(profile, sensors="ideal")
    _place(v, [0.0, 0.0, 1.5])
    cfg = v.cfg.camera
    assert cfg.distortion_k1 < 0
    cam = CameraSensor(v.sim.model, v.sim.data, cfg, FPV_CAMERA, v.sim.body_id)
    try:
        img = cam.capture(v.sim.data, v.state, v.state).image
        for corner in (img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]):
            assert int(corner.sum()) > 60  # not the black border of an undersized render
        edge = np.array([[[cam.K[0, 2], -0.5]]])  # top edge of the image, centre column
        y = cv2.undistortPoints(edge, cam.K, cam.dist)[0, 0, 1]
        fov = 2 * np.degrees(np.arctan(abs(y)))
        assert fov == pytest.approx(cfg.vertical_fov_deg, abs=0.3)
    finally:
        cam.close()
