"""Wind, sensor errors, companion-computer timing and the GUIDED velocity mode."""

import math

import numpy as np
import pytest

from drone_sim.companion.hardware import VGA_PIXELS, ComputeUnit, Link
from drone_sim.config import GROUND_STATION, LinkConfig, SensorsConfig, load_profile
from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.physics.wind import Wind, WindConfig, shear_factor
from drone_sim.sensors.estimator import StateEstimator
from drone_sim.vehicle import Vehicle


# ---- wind ---------------------------------------------------------------------------------
def test_wind_shear_is_one_at_reference_height_and_weaker_near_ground():
    assert shear_factor(10.0) == pytest.approx(1.0)
    assert shear_factor(1.0) < shear_factor(5.0) < 1.0
    assert shear_factor(30.0) > 1.0


def test_wind_direction_is_where_it_comes_from():
    wind = Wind(WindConfig(speed_mps=5.0, direction_deg=0.0))  # from +x
    air = wind.velocity(10.0)
    assert air[0] == pytest.approx(-5.0)  # so the air moves towards -x
    assert abs(air[1]) < 1e-9
    wind = Wind(WindConfig(speed_mps=5.0, direction_deg=90.0))  # clockwise: from -y
    assert wind.velocity(10.0)[1] == pytest.approx(5.0)


def test_gusts_have_the_configured_strength():
    wind = Wind(WindConfig(speed_mps=0.0, gust_mps=1.0, gust_timescale_s=1.0), seed=3)
    samples = []
    for _ in range(60_000):
        wind.step(0.01)
        samples.append(wind.velocity(10.0)[0])
    assert np.std(samples) == pytest.approx(1.0, rel=0.25)
    assert abs(np.mean(samples)) < 0.3


def test_wind_pushes_a_hovering_drone_downwind():
    v = Vehicle("quad5_pi5_hailo", wind=WindConfig(speed_mps=6.0), sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(5.0)
    v.run(5.0)
    x0 = v.state.position[0]
    v.run(3.0)
    assert v.state.position[0] < x0 - 1.0  # nobody holds position in ALT_HOLD: it drifts -x


# ---- sensors ------------------------------------------------------------------------------
def _hover_state():
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    return v.state


def test_ideal_estimator_returns_the_truth():
    truth = _hover_state()
    est = StateEstimator(SensorsConfig(), ideal=True).estimate(truth)
    np.testing.assert_allclose(est.position, truth.position)
    np.testing.assert_allclose(est.velocity, truth.velocity)


def test_gps_position_error_has_the_configured_size():
    import dataclasses

    truth = _hover_state()
    est = StateEstimator(SensorsConfig(gps_pos_noise_m=0.7), seed=1)
    errs = []
    for i in range(30_000):
        t = dataclasses.replace(truth, time=i * 0.01)
        errs.append(est.estimate(t).position[0] - truth.position[0])
    # Gauss-Markov with a 30 s time constant over 300 s: roughly the configured sigma
    assert 0.2 < np.std(errs) < 1.4


def test_flow_needs_a_rangefinder():
    from drone_sim.config import ConfigError, parse_profile

    raw = load_profile("esp32_mini")
    assert raw.sensors.velocity_source == "flow"
    import yaml

    from drone_sim.config import PROFILES_DIR

    data = yaml.safe_load((PROFILES_DIR / "esp32_mini.yaml").read_text(encoding="utf-8"))
    data["sensors"]["rangefinder_max_m"] = 0
    with pytest.raises(ConfigError, match="rangefinder"):
        parse_profile(data, "test")


def test_realistic_sensors_still_hover_in_place():
    v = Vehicle("quad450_jetson", seed=4)
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(3.0)
    v.run(6.0)
    v.set_mode(FlightMode.GUIDED)
    p0 = v.state.position.copy()
    for _ in range(int(10 / v.dt)):
        v.set_velocity(0.0, 0.0, 0.0)
        v.step()
    drift = np.linalg.norm(v.state.position[:2] - p0[:2])
    assert drift < 1.5  # GPS-quality hold, not centimetres
    assert not v.state.crashed


# ---- compute and link ---------------------------------------------------------------------
def test_compute_latency_scales_with_pixels_and_busy_drops_frames():
    cpu = ComputeUnit(GROUND_STATION, onboard=False)
    vga = cpu.latency("aruco_vga_ms", VGA_PIXELS)
    assert vga == pytest.approx(GROUND_STATION.benchmarks["aruco_vga_ms"] / 1000)
    assert cpu.latency("aruco_vga_ms", VGA_PIXELS // 4) == pytest.approx(vga / 4)
    cpu.start(0.0, 0.1)
    assert not cpu.free(0.05)
    assert cpu.free(0.1)
    assert cpu.utilization(1.0) == pytest.approx(0.1)
    with pytest.raises(KeyError, match="benchmark"):
        cpu.latency("unknown_net", VGA_PIXELS)


def test_onboard_compute_load_is_benchmark_times_fps():
    cfg = load_profile("quad5_pi5_hailo")
    cpu = ComputeUnit(cfg.compute, onboard=True)
    period = 1 / cfg.down_camera.fps
    job = cpu.latency("aruco_vga_ms", VGA_PIXELS)
    t = 0.0
    while t < 3.0:
        if cpu.free(t):
            cpu.start(t, job)
        t += period
    assert cpu.utilization(3.0) == pytest.approx(job / period, rel=0.1)


def test_link_loses_and_delays_frames():
    link = Link(LinkConfig(video_latency_ms=80, jitter_ms=20, loss=0.1), seed=2)
    delays = [link.video_delay() for _ in range(5000)]
    lost = sum(d is None for d in delays)
    assert lost / len(delays) == pytest.approx(0.1, abs=0.02)
    ok = [d for d in delays if d is not None]
    assert min(ok) >= 0.080
    assert 0.085 < np.mean(ok) < 0.110


def test_jpeg_keeps_the_image_shape_and_shrinks_it():
    link = Link(LinkConfig(jpeg_quality=50))
    img = (np.random.default_rng(0).random((240, 320, 3)) * 255).astype(np.uint8)
    out, nbytes = link.compress(img)
    assert out.shape == img.shape
    assert nbytes < img.nbytes


def test_compute_power_follows_load():
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    c = v.cfg.compute
    v.compute_load = 0.0
    assert v.compute_power_w == pytest.approx(c.idle_w)
    v.compute_load = 1.0
    assert v.compute_power_w == pytest.approx(c.power_w)


# ---- GUIDED -------------------------------------------------------------------------------
@pytest.fixture
def guided():
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(3.0)
    v.run(5.0)
    v.set_mode(FlightMode.GUIDED)
    return v


def test_guided_tracks_velocity_setpoints(guided):
    v = guided
    for _ in range(int(4 / v.dt)):
        v.set_velocity(2.0, -1.0, 0.5)
        v.step()
    np.testing.assert_allclose(v.state.velocity, [2.0, -1.0, 0.5], atol=0.2)


def test_guided_holds_when_setpoints_stop(guided):
    v = guided
    for _ in range(int(2 / v.dt)):
        v.set_velocity(2.0, 0.0, 0.0)
        v.step()
    v.run(4.0)  # companion computer went silent
    assert v.state.ground_speed < 0.2
    assert any("no setpoints" in m for m in v.messages())


def test_guided_lands_and_disarms_without_tipping_over_when_drifting():
    v = Vehicle("quad450_jetson", sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(1.0)
    v.run(5.0)
    v.set_mode(FlightMode.GUIDED)
    t0 = v.state.time
    while v.armed and v.state.time < t0 + 10:
        v.set_velocity(0.3, 0.0, -0.5)  # descending with sideways speed: trips on its legs
        v.step()
    assert not v.armed
    tilt = math.degrees(math.acos(min(1.0, v.state.rotation[2, 2])))
    assert tilt < 40
    assert not v.state.crashed
