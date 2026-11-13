"""A stopped motor: the heavy hexa flies on four (PX4's failure detection and allocation),
a quad cannot, and the hexa's propulsion against T-Motor's table."""

import dataclasses

import numpy as np
import pytest

from drone_sim.config import ComponentConfig, load_profile
from drone_sim.fc.controller import Sticks
from drone_sim.fc.mixer import Mixer
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.propulsion import RotorModel
from drone_sim.vehicle import Vehicle

GRAM = 9.81e-3


def test_heavy_hexa_matches_tmotor_mn4014_data():
    from tests.test_propulsion_validation import _power_error, _rows

    rotor = RotorModel.from_config(load_profile("hexa_heavy_6s"))
    for r in _rows("tmotor_mn4014_kv330.csv"):
        v = float(r["voltage_v"])
        if r["throttle_pct"] == "100":
            op = rotor.operating_point(1.0, v)
            assert abs(op["thrust_n"] / (float(r["thrust_g"]) * GRAM) - 1) < 0.04
            assert abs(op["battery_current_a"] / float(r["current_a"]) - 1) < 0.04
        else:
            err = _power_error(rotor, float(r["thrust_g"]) * GRAM, v, float(r["current_a"]) * v)
            assert abs(err) < 0.04, (r["throttle_pct"], err)


def _mixer(layout):
    cfg = load_profile("quad450_jetson")
    cfg = dataclasses.replace(cfg, frame=dataclasses.replace(cfg.frame, layout=layout))
    return Mixer(Airframe.from_config(cfg), RotorModel.from_config(cfg), 0.05)


def test_the_mixer_drops_a_hexas_failed_motor_and_its_opposite():
    """PX4's CA_FAILURE_MODE 1: on a hexa the opposite motor stops too, leaving four
    symmetric ones; a quad has nothing to fall back on."""
    hexa = _mixer("hex_x")
    assert hexa.remove(1) == [1, 4]
    np.testing.assert_allclose(hexa.share, [0.25, 0, 0.25, 0.25, 0, 0.25])
    throttle, info = hexa.mix(hexa.share.sum() * 0 + 8.0, np.array([0.1, -0.1, 0.0]), 16.0)
    assert throttle[1] == throttle[4] == 0.0  # stopped, not idling
    hexa.restore()
    assert not hexa.failed.any()
    np.testing.assert_allclose(hexa.share, np.full(6, 1 / 6), rtol=1e-9)
    assert info["thrusts"][[0, 2, 3, 5]].sum() == pytest.approx(8.0, rel=1e-6)
    assert _mixer("quad_x").remove(0) == []
    octo = _mixer("octo_x")
    assert octo.remove(2) == [2]  # its opposite spins the same way: only the failed one


def _hover_then_fail(detect_s: float, payload_g: float = 2000.0, seconds: float = 15.0):
    """The hexa with ``payload_g`` holds 5 m; motor 1 stops. Its lowest height, its worst
    yaw rate (deg/s) after the failure."""
    cfg = load_profile("hexa_heavy_6s")
    cfg = dataclasses.replace(
        cfg,
        fc=dataclasses.replace(cfg.fc, motor_failure_detect_s=detect_s),
        components=(*cfg.components, ComponentConfig("payload", payload_g)),
    )
    v = Vehicle(cfg, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))  # hands off: it holds where it is
    v.takeoff(5.0)
    while v.state.time < 8.0:
        v.step()
    assert v.state.altitude > 4.0
    v.sim.fail_motor(0)
    lowest, yaw_rate = 1e9, 0.0
    while v.state.time < 8.0 + seconds and not v.state.crashed:
        v.step()
        lowest = min(lowest, v.state.altitude)
        yaw_rate = max(yaw_rate, abs(float(np.degrees(v.sim.data.qvel[5]))))
    return v, lowest, yaw_rate


def test_the_hexa_with_2_kg_flies_on_after_a_motor_stops():
    """PX4-style: detected from the ESC current about a second later, the opposite motor
    stopped, four left. It holds its height; the heading wanders (no yaw control)."""
    v, lowest, yaw_rate = _hover_then_fail(1.0)
    assert not v.state.crashed
    assert v.fc.motors_lost == [0]
    assert any("motor 1 failed" in t for _, t in v.fc.messages)
    assert lowest > 4.0, lowest
    assert yaw_rate < 150.0, yaw_rate


def test_without_detection_it_spins_and_with_3_kg_it_comes_down():
    """No detection (PX4's default; Betaflight): the FC keeps asking the dead motor for its
    share, and the yaw controller fights a torque it cannot balance: the hexa spins up,
    the way users report it, and with 3 kg it cannot hold its height (it did: 4.0 m low
    point with detection)."""
    _, _, spin = _hover_then_fail(0.0)
    assert spin > 300.0, spin
    v, lowest, _ = _hover_then_fail(0.0, payload_g=3000.0)
    assert v.state.crashed or lowest < 1.0, lowest
    _, lowest_ok, _ = _hover_then_fail(1.0, payload_g=3000.0)
    assert lowest_ok > 3.0, lowest_ok


def test_a_reset_forgets_a_detected_motor_failure():
    """A new flight (or a rebooted FC) starts on all six again; it found it flying on four."""
    v, _, _ = _hover_then_fail(1.0, seconds=3.0)
    assert v.fc.motors_lost == [0] and v.fc.mixer.failed.sum() == 2
    v.reset()
    assert v.fc.motors_lost == [] and not v.fc.mixer.failed.any()
    assert v.fc.mixer.share[[0, 3]].min() > 0.1
