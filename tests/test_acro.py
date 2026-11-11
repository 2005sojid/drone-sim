"""ACRO: Betaflight "Actual" rates, a throttle stick that sets motor power, airmode."""

import math

import numpy as np
import pytest
import yaml

from drone_sim.config import PROFILES_DIR, ConfigError, load_profile
from drone_sim.fc.controller import FlightMode, Sticks, actual_rate
from drone_sim.input.base import FlightContext, ThrottleIntegrator
from drone_sim.input.joystick import mode_from_switch
from drone_sim.vehicle import Vehicle


def _betaflight(rc: float, rc_rate: int, rate: int, expo: int) -> float:
    """applyActualRates from Betaflight's rc.c, with its integer settings (rcRates 7 means
    70 deg/s), written out separately from the simulator's version."""
    expof = expo / 100.0
    expof = abs(rc) * (rc**5 * expof + rc * (1 - expof))
    center = rc_rate * 10.0
    movement = max(0.0, rate * 10.0 - center)
    return rc * center + movement * expof


@pytest.mark.parametrize("rc_rate, rate, expo", [(7, 67, 0), (10, 80, 54), (20, 20, 30)])
def test_rates_are_betaflights(rc_rate, rate, expo):
    for rc in np.linspace(-1, 1, 41):
        got = actual_rate(float(rc), rc_rate * 10.0, rate * 10.0, expo / 100.0)
        assert got == pytest.approx(_betaflight(float(rc), rc_rate, rate, expo), abs=1e-9)
    assert actual_rate(1.0, 70, 670, 0) == pytest.approx(670.0)  # full stick = max rate
    assert actual_rate(0.5, 70, 670, 0) == pytest.approx(185.0)


def test_rates_in_a_profile(tmp_path):
    base = load_profile("esp32_mini")
    assert base.fc.acro_rates == ((70.0, 670.0, 0.0),) * 3  # Betaflight's defaults
    raw = yaml.safe_load((PROFILES_DIR / "esp32_mini.yaml").read_text(encoding="utf-8"))

    def with_rates(value):
        raw.setdefault("fc", {})["acro_rates"] = value
        p = tmp_path / "p.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return load_profile(p).fc.acro_rates

    assert with_rates([100, 800, 0.3]) == ((100.0, 800.0, 0.3),) * 3
    assert with_rates({"yaw": [50, 400, 0]})[2] == (50.0, 400.0, 0.0)
    assert with_rates({"yaw": [50, 400, 0]})[0] == (70.0, 670.0, 0.0)
    for bad in ([700, 600, 0], [70, 670, 2], {"rol": [70, 670, 0]}, [70, 670], "fast"):
        with pytest.raises(ConfigError, match="acro_rates"):
            with_rates(bad)


def _acro_hover(profile: str) -> Vehicle:
    """Armed in ACRO at zero throttle, then the stick to hover and a second to settle."""
    v = Vehicle(profile, sensors="ideal")
    v.set_mode(FlightMode.ACRO)
    v.set_sticks(Sticks(throttle=0.0))
    assert v.arm()
    v.run(0.2)
    hover = v.fc.hover_stick(v.state.battery_voltage)
    v.set_sticks(Sticks(throttle=min(1.0, hover + 0.15)))  # off the ground, gently
    for _ in range(200):
        v.run(0.02)
        if v.state.velocity[2] > 0.4:
            break
    v.set_sticks(Sticks(throttle=v.fc.hover_stick(v.state.battery_voltage)))
    v.run(0.5)
    assert abs(v.state.velocity[2]) < 1.0
    return v


def test_the_hover_stick_hovers(profile_name):
    v = _acro_hover(profile_name)
    assert v.fc.airmode and v.state.altitude > 0.1
    z0 = v.state.altitude
    vz0 = v.state.velocity[2]
    v.run(0.5)
    # Hover stick, no feedback on height: the climb rate barely changes (a hover).
    assert abs(v.state.velocity[2] - vz0) < 0.3
    assert v.state.altitude > z0 - 0.3


def test_acro_holds_a_rate_and_does_not_level(profile_name):
    v = _acro_hover(profile_name)
    hover = v.fc.hover_stick(v.state.battery_voltage)
    v.set_sticks(Sticks(roll=0.2, throttle=hover))  # 0.2 stick: 14 + 600 * 0.04 = 38 deg/s
    v.run(0.4)
    want = math.radians(actual_rate(0.2, 70, 670, 0))
    assert v.state.angular_velocity[0] == pytest.approx(want, rel=0.15)
    v.set_sticks(Sticks(throttle=hover))
    v.run(0.3)
    roll = v.state.euler[0]
    assert abs(roll) > math.radians(8)  # let go: it stays banked...
    v.run(0.3)
    assert v.state.euler[0] == pytest.approx(roll, abs=math.radians(3))  # ...it does not level
    assert abs(v.state.angular_velocity[0]) < 0.1


def test_airmode_keeps_control_at_zero_throttle(profile_name):
    v = _acro_hover(profile_name)
    v.set_sticks(Sticks(roll=0.2, throttle=0.0))  # chopped throttle, still turning
    v.run(0.25)
    want = math.radians(actual_rate(0.2, 70, 670, 0))
    assert v.state.angular_velocity[0] == pytest.approx(want, rel=0.25)


def test_acro_needs_low_throttle_to_arm():
    v = Vehicle("esp32_mini", sensors="ideal")
    v.set_mode(FlightMode.ACRO)
    v.set_sticks(Sticks(throttle=0.5))
    assert not v.arm()


def test_a_no_altitude_sensor_drone_still_has_acro():
    from dataclasses import replace

    cfg = load_profile("esp32_mini")
    cfg = replace(cfg, sensors=replace(cfg.sensors, baro=False, rangefinder_max_m=0.0))
    v = Vehicle(cfg, sensors="ideal")
    assert FlightMode.ACRO in v.fc.available_modes
    assert FlightMode.ALT_HOLD not in v.fc.available_modes


def test_the_mode_button_never_lands_in_acro():
    v = Vehicle("esp32_mini", sensors="ideal")
    seen = set()
    for _ in range(6):
        v.cycle_mode()
        seen.add(v.mode)
    assert FlightMode.ACRO not in seen
    v.set_mode(FlightMode.ACRO)
    v.cycle_mode()
    assert v.mode is not FlightMode.ACRO


def test_a_three_position_switch():
    modes = ["ANGLE", "ALT_HOLD", "ACRO"]
    assert mode_from_switch(-1.0, modes) is FlightMode.ANGLE
    assert mode_from_switch(0.0, modes) is FlightMode.ALT_HOLD
    assert mode_from_switch(1.0, modes) is FlightMode.ACRO


def test_switching_to_acro_in_the_air_starts_the_throttle_at_hover():
    it = ThrottleIntegrator()
    ground = FlightContext(FlightMode.ALT_HOLD, armed=True, airborne=True)
    it.update(0.0, 0.02, ground)
    acro = FlightContext(FlightMode.ACRO, armed=True, airborne=True, hover_throttle=0.31)
    assert acro.direct_throttle
    assert it.update(0.0, 0.02, acro) == pytest.approx(0.31)
    assert not FlightContext(FlightMode.ALT_HOLD, True, True).direct_throttle


def test_the_mode_switch_puts_acro_only_where_it_is_set():
    from drone_sim.input.joystick import RcMap

    assert mode_from_switch(1.0) is FlightMode.LOITER  # default: up is a hold, not ACRO
    m = RcMap(modes=["angle", "alt_hold", "acro"])
    assert mode_from_switch(1.0, m.modes) is FlightMode.ACRO
    assert mode_from_switch(0.0, m.modes) is FlightMode.ALT_HOLD
    with pytest.raises(ValueError, match="modes"):
        RcMap(modes=["ANGLE", "ACRO"])
    with pytest.raises(ValueError, match="modes"):
        RcMap(modes=["ANGLE", "SPORT", "ACRO"])


@pytest.mark.parametrize("name", ["rc_edgetx.yaml", "rc_fsi6_dongle.yaml"])
def test_the_shipped_rc_maps_load(name):
    from drone_sim.input.joystick import RcMap

    m = RcMap.load(PROFILES_DIR.parent / "configs" / name)
    assert (m.roll, m.pitch, m.throttle, m.yaw) == (0, 1, 2, 3)
    assert m.modes[2] == ("ACRO" if "fsi6" in name else "LOITER")


def test_below_the_airmode_throttle_the_drone_is_still_flying():
    """quad5 hovers in ACRO at 0.24 stick, under the 25 % airmode start. Switching to
    ALT_HOLD there (or landing) must catch it, not cut the motors in the air."""
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    v.set_mode(FlightMode.ACRO)
    v.set_sticks(Sticks(throttle=0.0))
    assert v.arm()
    hover = v.fc.hover_stick(v.state.battery_voltage)
    assert hover < 0.25
    v.set_sticks(Sticks(throttle=hover + 0.005))
    while v.state.altitude < 1.5 and v.state.time < 6.0:
        v.run(0.02)
    assert not v.fc.airmode and not v.fc.landed
    v.set_sticks(Sticks(throttle=0.5))  # centre: hold the height
    v.set_mode(FlightMode.ALT_HOLD)
    z = v.state.altitude
    v.run(3.0)
    assert v.armed and not v.state.crashed
    assert v.state.altitude == pytest.approx(z, abs=0.5)


def test_a_zero_throttle_switch_to_acro_in_the_air_keeps_control():
    v = Vehicle("esp32_mini", sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(1.5)
    v.run(4.0)
    v.set_sticks(Sticks(throttle=0.0))  # keyboard: the throttle starts from nothing
    v.set_mode(FlightMode.ACRO)
    v.run(0.02)
    assert v.fc.airmode and not v.fc.landed
    v.set_sticks(Sticks(roll=0.2, throttle=0.0))
    v.run(0.25)
    assert v.state.angular_velocity[0] == pytest.approx(
        math.radians(actual_rate(0.2, 70, 670, 0)), rel=0.25
    )


def test_acro_on_the_ground_counts_as_landed():
    v = Vehicle("esp32_mini", sensors="ideal")
    v.set_mode(FlightMode.ACRO)
    v.set_sticks(Sticks(throttle=0.0))
    assert v.arm()
    v.run(1.0)
    assert v.fc.landed
    v.set_sticks(Sticks(throttle=0.1))
    v.run(0.02)
    assert not v.fc.landed


def test_the_mode_button_from_acro_without_an_altitude_sensor():
    from dataclasses import replace

    cfg = load_profile("esp32_mini")
    cfg = replace(cfg, sensors=replace(cfg.sensors, baro=False, rangefinder_max_m=0.0))
    v = Vehicle(cfg, sensors="ideal")
    v.set_mode(FlightMode.ACRO)
    v.cycle_mode()
    assert v.mode is FlightMode.ANGLE
