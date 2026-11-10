"""The drone constructor: characteristics in, honest verdict out."""

import dataclasses

import numpy as np
import pytest

from drone_sim.build import evaluate, load_build, parse_build, parts, write_profile
from drone_sim.build.analysis import monte_carlo
from drone_sim.build.assemble import assemble, mosfet_on_resistance, resolve_driver
from drone_sim.build.spec import DriverSpec
from drone_sim.config import ConfigError, G, load_profile
from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.physics.battery import Battery, cell_ocv
from drone_sim.physics.propulsion import RotorModel
from drone_sim.vehicle import Vehicle


def _spec(**over):
    raw = {
        "name": "t",
        "frame": {"motor_spacing_mm": 120, "mass_g": 12},
        "motor": {"type": "brushed", "size": "8520", "voltage_v": 3.7, "no_load_rpm": 50000},
        "propeller": {"diameter_mm": 65},
        "battery": {"cells": 1, "capacity_mah": 600, "c_rating": 25},
        "driver": {"preset": "ao3400", "flyback_diode": True},
        "controller": {"board": "esp32_s3_mini", "regulator": "me6211", "capacitor_uf": 100},
    }
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key] = {**raw[key], **value}
        else:
            raw[key] = value
    return parse_build(raw)


def _levels(result, topic):
    return {c.level for c in result.checks if c.topic == topic}


# ---- reading shop listings ------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,expected",
    [
        ("8520", (8.5, 20)),
        ("720", (7, 20)),
        ("615", (6, 15)),
        ("1020", (10, 20)),
        ("7x16", (7, 16)),
    ],
)
def test_coreless_sizes(code, expected):
    assert parts.coreless_size(code) == pytest.approx(expected)


@pytest.mark.parametrize(
    "code,expected",
    [
        ("1045", (10, 4.5)),
        ("8045", (8, 4.5)),
        ("6035", (6, 3.5)),
        ("5x4.5", (5, 4.5)),
        ("9450", (9.4, 5.0)),
        ("65mm", (65 / 25.4, None)),
    ],
)
def test_prop_codes(code, expected):
    d, p = parts.parse_prop(code)
    assert d == pytest.approx(expected[0])
    assert p == (None if expected[1] is None else pytest.approx(expected[1]))


def test_spec_errors_are_explained():
    with pytest.raises(ConfigError, match="no_load_rpm"):
        _spec(motor={"type": "brushed", "size": "8520", "voltage_v": None, "no_load_rpm": None})
    with pytest.raises(ConfigError, match="kv"):
        _spec(motor={"type": "brushless", "size": "2212"})
    with pytest.raises(ConfigError, match="unknown key"):
        _spec(battery={"cells": 1, "capacity_mah": 600, "volts": 3.7})
    with pytest.raises(ConfigError, match="driven"):
        _spec(driver=None)  # the section left out entirely


# ---- the estimates against independent measurements -----------------------------------------


def _thrust_at_current(spec, volts, amps):
    rot = RotorModel.from_config(assemble(spec).profile())
    us = np.linspace(0.05, 1, 400)
    cur = np.array([rot.operating_point(u, volts)["battery_current_a"] for u in us])
    assert amps <= cur.max()
    return rot.operating_point(float(np.interp(amps, cur, us)), volts)["thrust_n"] * 1000 / G


@pytest.mark.parametrize(
    "motor,prop,volts,amps,grams,tol",
    [
        # Coreless + 55 mm props, RCGroups tests via the Bitcraze forum. The micro prop class
        # is fitted to these three, so this guards the fit (and the motor scaling across sizes).
        (
            {"type": "brushed", "size": "615", "voltage_v": 3.7, "no_load_rpm": 55000},
            {"diameter_mm": 55},
            3.7,
            1.02,
            15.5,
            0.10,
        ),
        (
            {"type": "brushed", "size": "720", "voltage_v": 3.2, "no_load_rpm": 44000},
            {"diameter_mm": 55},
            3.7,
            1.64,
            25.3,
            0.10,
        ),
        (
            {"type": "brushed", "size": "8520", "voltage_v": 3.7, "no_load_rpm": 53500},
            {"diameter_mm": 55},
            3.7,
            2.75,
            40.3,
            0.10,
        ),
        # Not fitted (out of sample): A2212 1000KV + 1045, independent spring-balance test
        # (625 g at 12.75 A; sellers claim 700-885 g), and an Emax RS2205 on a stand.
        (
            {"type": "brushless", "size": "2212", "kv": 1000},
            {"size": "1045"},
            11.3,
            12.75,
            625,
            0.30,
        ),
        ({"type": "brushless", "size": "2212", "kv": 1000}, {"size": "8045"}, 11.3, 9.6, 510, 0.20),
        (
            {"type": "brushless", "size": "2205", "kv": 2300, "quality": "branded"},
            {"size": "5045"},
            16.4,
            21.6,
            938,
            0.15,
        ),
    ],
)
def test_estimates_match_measured_thrust_at_current(motor, prop, volts, amps, grams, tol):
    driver = {"preset": "ao3400"} if motor["type"] == "brushed" else {"preset": "esc_30a"}
    prop = {"diameter_mm": None, **prop}  # don't inherit the base spec's 65 mm next to a code
    spec = _spec(motor=motor, propeller=prop, driver=driver, frame={"motor_spacing_mm": 600})
    assert _thrust_at_current(spec, volts, amps) == pytest.approx(grams, rel=tol)


def test_coreless_resistance_follows_the_datasheets():
    # Racerstar 8520: 0.40 ohm at kv 14.5k; Chaoli 615: 1.6 ohm at kv 14.9k (the two anchors),
    # and the Crazyflie 7x16 bench fit (1.24 ohm with MOSFET + leads) must land close.
    r = parts.resistance_from_km(14000, parts.km_coreless(7, 16))
    assert r == pytest.approx(1.24 - 0.1, rel=0.25)
    r615 = parts.resistance_from_km(14900, parts.km_coreless(6, 15))
    assert r615 == pytest.approx(1.6, rel=0.05)


# ---- electronics checks ---------------------------------------------------------------------


def test_mosfet_gate_drive_at_3v3():
    ao = mosfet_on_resistance(resolve_driver(DriverSpec(preset="ao3400")))
    irf = mosfet_on_resistance(resolve_driver(DriverSpec(preset="irf520_module")))
    assert 0.02 < ao < 0.05  # between the 4.5 V and 2.5 V datasheet values
    assert irf > 2.0  # a standard-gate MOSFET from a 3.3 V pin is a resistor, not a switch


def test_first_try_mistakes_are_all_caught():
    r = evaluate(load_build("first_try_mistakes"), samples=0, fly=False)
    assert r.verdict == "fail"
    for topic in ("driver", "power", "battery", "thrust"):
        assert "fail" in _levels(r, topic), topic
    assert r.nominal.thrust_to_weight < 1.0  # the IRF520 module barely opens


def test_ams1117_on_1s_resets_the_esp32_in_flight():
    """The supply chain is physics, not a lint: with an AMS1117 the simulated flight
    controller browns out and the drone falls, with a low-dropout regulator it flies."""
    bad = evaluate(_spec(controller={"regulator": "ams1117", "board": "esp32_devkit"}), samples=0)
    assert "fail" in _levels(bad, "power")
    assert bad.flight is not None and bad.flight.brownouts > 0 and not bad.flight.passed
    good = evaluate(_spec(), samples=0)
    assert good.flight.passed and good.flight.brownouts == 0
    assert "fail" not in _levels(good, "power")


def test_driver_must_match_the_motor():
    r = evaluate(_spec(driver={"preset": "esc_30a"}), samples=0, fly=False)
    assert "fail" in _levels(r, "driver")
    r = evaluate(
        _spec(
            motor={
                "type": "brushless",
                "size": "2212",
                "kv": 1000,
                "voltage_v": None,
                "no_load_rpm": None,
            }
        ),
        samples=0,
        fly=False,
    )
    assert "fail" in _levels(r, "driver")


def test_l298n_on_1s_is_rejected():
    r = evaluate(_spec(driver={"preset": "l298n"}), samples=0, fly=False)
    assert "fail" in _levels(r, "driver")


def test_overvolted_coreless_motors_are_rejected():
    r = evaluate(_spec(battery={"cells": 2}), samples=0, fly=False)
    assert "fail" in _levels(r, "motor")


def test_fake_18650_label_is_rejected():
    r = evaluate(
        _spec(battery={"chemistry": "liion", "cells": 1, "capacity_mah": 9900, "c_rating": None}),
        samples=0,
        fly=False,
    )
    assert "fail" in _levels(r, "battery")


def test_geometry_checks():
    r = evaluate(_spec(frame={"motor_spacing_mm": 80}), samples=0, fly=False)
    assert "fail" in _levels(r, "props")  # 65 mm props, 57 mm apart
    motors = [
        {"x_mm": x, "y_mm": y, "spin": "ccw"}
        for x, y in ((60, -60), (-60, 60), (60, 60), (-60, -60))
    ]
    r = evaluate(
        _spec(frame={"layout": "custom", "motor_spacing_mm": None, "motors": motors}),
        samples=0,
        fly=False,
    )
    assert "fail" in _levels(r, "layout")


def test_no_imu_cannot_fly():
    r = evaluate(_spec(controller={"imu": "none"}), samples=0, fly=False)
    assert "fail" in _levels(r, "sensors")


# ---- the example builds ---------------------------------------------------------------------


@pytest.mark.parametrize("name", ["micro_coreless_1s", "local_a2212_3s"])
def test_example_builds_fly_in_the_simulator(name):
    r = evaluate(load_build(name), samples=0)
    assert r.verdict != "fail", [c.en for c in r.checks if c.level == "fail"]
    assert r.flight.passed and r.flight.brownouts == 0
    assert 1.8 < r.nominal.thrust_to_weight < 4.5
    assert 4 < r.nominal.flight_time_min < 15


def test_profile_round_trip(tmp_path):
    r = evaluate(load_build("micro_coreless_1s"), samples=0, fly=False)
    path = tmp_path / "micro.yaml"
    write_profile(r, path)
    cfg = load_profile(path)
    assert cfg.mass_kg == pytest.approx(r.profile.mass_kg)
    assert cfg.motor.resistance == pytest.approx(r.profile.motor.resistance)
    assert cfg.fc.brownout_v == pytest.approx(r.profile.fc.brownout_v)
    assert cfg.sensors.velocity_source == "none" and not cfg.sensors.baro


def test_monte_carlo_spread_is_reproducible_and_given_values_stay_fixed():
    asm = assemble(_spec())
    a = monte_carlo(asm, 8, seed=3, workers=1)
    b = monte_carlo(asm, 8, seed=3, workers=1)
    assert [p.flight_time_min for p in a] == [p.flight_time_min for p in b]
    assert len({round(p.flight_time_min, 6) for p in a}) > 4  # it does vary
    assert asm.est["frame_mass_g"].given  # mass_g was given: never drawn
    assert "frame_mass_g" not in asm.uncertain_keys()


# ---- simulator features the constructor relies on -------------------------------------------


def test_no_altitude_sensor_means_angle_mode_only():
    cfg = assemble(_spec()).profile()
    v = Vehicle(cfg, sensors="ideal")
    # ANGLE, and ACRO (the gyro is enough); nothing that holds a height.
    assert v.fc.available_modes == (FlightMode.ANGLE, FlightMode.ACRO)
    assert v.mode is FlightMode.ANGLE
    v.takeoff(1.0)
    assert not v.fc.armed and "altitude sensor" in v.messages()[-1]
    v.set_mode(FlightMode.GUIDED)
    assert v.mode is FlightMode.ANGLE


def test_brownout_reset_disarms_and_blocks_rearming():
    cfg = load_profile("esp32_mini")
    # 4.05 V: a fresh 1S pack holds it at idle, but not under hover load.
    cfg = dataclasses.replace(cfg, fc=dataclasses.replace(cfg.fc, brownout_v=4.05))
    v = Vehicle(cfg, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(1.0)
    for _ in range(int(3 / v.dt)):
        v.step()
        if v.sim.brownouts:
            break
    assert v.sim.brownouts == 1 and not v.fc.armed
    assert v.fc.disarm_reason == "brownout reset"
    assert not v.arm()  # still booting
    assert "rebooting" in v.messages()[-1]
    v.run(1.0)  # motors stopped: the pack recovers, the board boots
    assert v.sim.supply_ok and v.arm()


def test_esc_update_rate_holds_commands():
    cfg = load_profile("quad5_pi5_hailo")
    cfg = dataclasses.replace(cfg, esc=dataclasses.replace(cfg.esc, update_hz=50.0))
    v = Vehicle(cfg, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(2.0)
    v.run(3.0)
    changes, prev = 0, v.sim.throttle.copy()
    for _ in range(500):  # 1 s
        v.step()
        changes += not np.array_equal(prev, v.sim.throttle)
        prev = v.sim.throttle.copy()
    assert changes == 50


def test_liion_cells_sit_lower_than_lipo():
    assert cell_ocv(0.5, "liion") < cell_ocv(0.5, "lipo")
    cfg = load_profile("esp32_mini")
    li = dataclasses.replace(cfg.battery, chemistry="liion")
    assert Battery(li).cutoff_cell_v == 3.0 and Battery(cfg.battery).cutoff_cell_v == 3.3
