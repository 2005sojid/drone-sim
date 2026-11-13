"""Camera, ArUco detection and the full precision landing. These render, so they need OpenGL
(on a headless Linux CI: MUJOCO_GL=osmesa)."""

import dataclasses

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
        obs = pipe.seeker.observe(frame)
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
        obs = pipe.seeker.observe(pipe.camera.capture(v.sim.data, v.state, v.estimate))
        if obs is not None:  # still decodable when perfectly still, but the range is poor
            assert obs.detection.size_px < 12
        _place(v, (tx, ty, 25.0))  # ~4 px: nothing to decode
        assert pipe.seeker.observe(pipe.camera.capture(v.sim.data, v.state, v.estimate)) is None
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
        # fov_deg is the horizontal FOV: the left edge of the distorted image sees half of it.
        # Project that ray with OpenCV's lens model: it must land on the outer pixel edge.
        ray = np.array([[-np.tan(np.radians(cfg.fov_deg) / 2), 0.0, 1.0]])
        px, _ = cv2.projectPoints(ray, np.zeros(3), np.zeros(3), cam.K, cam.dist)
        assert px[0, 0, 0] == pytest.approx(-0.5, abs=0.05)
        # The sampling map inverts the lens exactly, corners included.
        (map_x, map_y), (mx, my) = cam._distortion_maps()
        f, cx, cy = cam.K[0, 0], cam.K[0, 2], cam.K[1, 2]
        for r, c in ((0, 0), (0, -1), (-1, 0), (-1, -1), (cam.height // 2, 0)):
            xu, yu = (map_x[r, c] - mx - cx) / f, (map_y[r, c] - my - cy) / f
            k = 1 + cfg.distortion_k1 * (xu * xu + yu * yu)
            col, row = np.arange(cam.width)[c], np.arange(cam.height)[r]
            assert xu * k * f + cx == pytest.approx(col, abs=0.01)
            assert yu * k * f + cy == pytest.approx(row, abs=0.01)
    finally:
        cam.close()


def test_impossible_lens_is_rejected():
    """x(1 + k1 x^2) peaks for barrel distortion: a corner past the peak has no ray, so
    such a config must fail loudly instead of rendering a wrong image."""
    from drone_sim.physics.scene import FPV_CAMERA
    from drone_sim.sensors.camera import CameraSensor

    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    cfg = dataclasses.replace(v.cfg.camera, fov_deg=120, distortion_k1=-0.1)
    with pytest.raises(ValueError, match="too strong"):
        CameraSensor(v.sim.model, v.sim.data, cfg, FPV_CAMERA, v.sim.body_id)


def test_a_link_stall_does_not_deliver_a_burst_of_old_frames():
    """An MJPEG/TCP sender is stuck in send() during a stall: the frames the camera took
    meanwhile are never sent, so after the stall the next frame is fresh rather than a
    queue of stale ones arriving together."""
    v = Vehicle("esp32_mini", sensors="ideal")
    pipe = VisionPipeline(v)
    try:
        pipe.link.cfg = dataclasses.replace(v.cfg.link, loss=0.0, stall_rate=0.3, stall_ms=500)
        arrivals = []
        for _ in range(int(8.0 / v.dt)):
            arrivals += [r.available_at for r in pipe.update()]
            v.step()
        arrivals = np.array(arrivals)
        assert pipe.stats.lost_link > 10  # frames taken while the sender was blocked
        # never more than two results within one frame period (1/15 s)
        per_window = np.searchsorted(arrivals, arrivals + 1 / 15) - np.arange(len(arrivals))
        assert per_window.max() <= 2
    finally:
        pipe.close()


def test_a_crash_check_disarm_is_a_crash_not_a_landing():
    from drone_sim.fc.controller import CRASHED

    v = Vehicle("esp32_mini", sensors="ideal", seed=1)

    def wedged(m):  # stuck on something on the way: ArduPilot's crash check fires
        if m.phase is Phase.GOTO and v.armed:
            v.fc.disarm(CRASHED)

    r = run_landing(v, seed=1, on_step=wedged, max_time=60.0)
    assert r.phase is Phase.CRASHED, r.log


# ---- the minimum vision, a bounded search, a time limit on getting there --------------------


def _mission(profile="esp32_mini", detector="aruco", **params):
    from drone_sim.companion.runtime import CommandChannel
    from drone_sim.missions.precision_landing import LandingParams, PrecisionLanding

    v = Vehicle(profile, sensors="ideal")
    pipe = VisionPipeline(v, detector=detector)
    chan = CommandChannel(v, pipe.onboard)
    return v, pipe, PrecisionLanding(v, pipe, chan, LandingParams(**params))


def test_a_detector_too_slow_for_the_board_is_refused_before_flying():
    """YOLO on a classic ESP32 gives a result every ~7 s: the landing counts the target lost
    after 1 s, so it searched until a tree or the battery ended it (0 of 900 landed)."""
    from drone_sim.config import ConfigError
    from drone_sim.missions.matrix import Cell, cell_config

    slow = cell_config(
        Cell("esp32_mini", cv_on="esp32", detector="yolo-pico", camera="ov2640_wide")
    )
    with pytest.raises(ConfigError, match="one result every 7"):
        _mission(slow, "yolo-pico")
    ok = cell_config(
        Cell("esp32_mini", cv_on="esp32s3", detector="yolo-pico", camera="ov2640_wide")
    )
    _, pipe, _ = _mission(ok, "yolo-pico")  # 0.2 s a frame: flies
    pipe.close()


def test_the_search_stays_near_the_hint():
    """At 8 m the spiral's spacing is metres: 12 legs took it ~40 m out, into the trees."""
    _, pipe, m = _mission("quad5_pi5_hailo", hint_error_m=1.5, search_alt=8.0)
    try:
        pts = m._spiral()
        far = max(float(np.max(np.abs(q - m.hint))) for q in pts)
        assert pts and far <= max(m.search_radius, m.search_spacing) + 1e-9
        assert far < 10.0  # the trees in the field start 22 m out
    finally:
        pipe.close()


def test_no_progress_to_the_pad_lands_in_place():
    """A headwind it cannot beat (here: a cruise speed of 2 cm/s) no longer hangs in GOTO
    until the battery failsafe."""
    tx, ty = LANDING_TARGET_XY
    v, pipe, m = _mission(
        "quad5_pi5_hailo", hint_xy=(tx + 15.0, ty), hint_error_m=0.0, cruise_speed=0.02
    )
    try:
        while v.state.time < 60.0 and not m.done and m.phase is not Phase.ABORT:
            m.update()
            v.step()
        assert m.phase is Phase.ABORT
        assert any("no closer to the pad" in t for _, t in m.log)
    finally:
        pipe.close()
