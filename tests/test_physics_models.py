import numpy as np
import pytest

from drone_sim.calc import analyze
from drone_sim.config import G
from drone_sim.fc.mixer import Mixer
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.battery import Battery, cell_ocv
from drone_sim.physics.propulsion import RotorModel, ground_effect_factor


def test_thrust_grows_with_throttle(cfg):
    rotor = RotorModel.from_config(cfg)
    v = cfg.battery.cells * 3.8
    thrust = rotor.thrust(rotor.steady_omega(np.linspace(0, 1, 11), v))
    assert thrust[0] == 0
    assert np.all(np.diff(thrust[1:]) > 0)


def test_thrust_grows_with_voltage(cfg):
    rotor = RotorModel.from_config(cfg)
    assert rotor.max_thrust(cfg.battery.cells * 4.2) > rotor.max_thrust(cfg.battery.cells * 3.5)


def test_inverse_model_roundtrip(cfg):
    rotor = RotorModel.from_config(cfg)
    v = cfg.battery.cells * 3.9
    for frac in (0.1, 0.4, 0.8):
        target = frac * rotor.max_thrust(v)
        u = rotor.throttle_for_thrust(target, v)
        assert rotor.thrust(rotor.steady_omega(u, v)) == pytest.approx(target, rel=1e-6)


def test_ground_effect_only_near_ground():
    r = 0.06
    assert ground_effect_factor(np.array(5.0), r) == pytest.approx(1.0, abs=1e-3)
    assert 1.05 < ground_effect_factor(np.array(0.03), r) <= 1.3


def test_battery_drains_and_sags(cfg):
    bat = Battery(cfg.battery)
    rest = bat.voltage
    for _ in range(1000):
        bat.step(10.0, 0.01)  # 10 A for 10 s
    assert bat.used_mah == pytest.approx(10 * 10 / 3.6, rel=1e-6)
    assert bat.voltage < rest
    assert bat.soc < 1.0


def test_ocv_curve_is_monotonic():
    values = [cell_ocv(s) for s in np.linspace(0, 1, 50)]
    assert np.all(np.diff(values) >= 0)
    assert values[-1] == pytest.approx(4.2)


def test_shipped_profiles_are_flyable(cfg):
    perf = analyze(cfg)
    assert perf.thrust_to_weight > 1.8  # the flow-deck micro is honestly marginal
    assert 0.15 < perf.hover_throttle < 0.7
    assert 3 < perf.flight_time_min < 40


def test_overloaded_drone_gets_a_warning(cfg):
    import dataclasses

    heavy = dataclasses.replace(
        cfg,
        components=(*cfg.components, type(cfg.components[0])("anvil", cfg.mass_kg * 8000)),
    )
    perf = analyze(heavy)
    assert perf.thrust_to_weight < 1.3
    assert any("thrust-to-weight" in w for w in perf.warnings)


def test_allocation_signs(cfg):
    af = Airframe.from_config(cfg)
    rotor = RotorModel.from_config(cfg)
    alloc = af.allocation_matrix(rotor.torque_to_thrust)
    left = af.motor_xy[:, 1] > 0
    front = af.motor_xy[:, 0] > 0
    f = np.where(left, 1.0, 0.0)  # push only the left motors
    assert (alloc @ f)[1] > 0  # positive roll torque = roll right (FLU)
    f = np.where(front, 0.0, 1.0)  # push only the rear motors
    assert (alloc @ f)[2] > 0  # positive pitch torque = nose down (FLU)


def test_mixer_hover_is_symmetric(cfg):
    af = Airframe.from_config(cfg)
    rotor = RotorModel.from_config(cfg)
    mixer = Mixer(af, rotor, cfg.fc.idle_throttle)
    v = cfg.battery.cells * 3.8
    u, info = mixer.mix(af.mass * G, np.zeros(3), v)
    assert np.allclose(u, u[0])
    assert info["thrusts"].sum() == pytest.approx(af.mass * G, rel=1e-6)


def test_mixer_respects_limits_under_saturation(cfg):
    af = Airframe.from_config(cfg)
    rotor = RotorModel.from_config(cfg)
    mixer = Mixer(af, rotor, cfg.fc.idle_throttle)
    v = cfg.battery.cells * 3.8
    _, f_max = mixer.thrust_limits(v)
    u, info = mixer.mix(4 * f_max, np.array([10.0, -10.0, 5.0]), v)
    assert np.all(u <= 1.0) and np.all(u >= cfg.fc.idle_throttle)
    assert np.all(info["thrusts"] <= f_max + 1e-9)
    assert info["rp_scale"] < 1.0
