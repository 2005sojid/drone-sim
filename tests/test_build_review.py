"""Regressions from the independent review of the constructor (each failed before its fix)."""

import dataclasses

import numpy as np
import pytest

from drone_sim.build import evaluate, load_build, parse_build, parts, profile_is_untouched
from drone_sim.build.spec import BUILDS_DIR
from drone_sim.cli import main
from drone_sim.config import ConfigError, FrameConfig, MotorPosition, load_profile
from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.fc.mixer import Mixer
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.propulsion import RotorModel
from drone_sim.sensors.estimator import StateEstimator
from drone_sim.vehicle import Vehicle


def _raw(**over):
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
    return raw


def _brushless(**over):
    base = _raw(
        frame={"motor_spacing_mm": 450, "mass_g": None, "material": "plywood"},
        motor={
            "type": "brushless",
            "size": "2212",
            "kv": 1000,
            "voltage_v": None,
            "no_load_rpm": None,
        },
        propeller={"size": "8045", "diameter_mm": None},
        battery={"cells": 3, "capacity_mah": 1500, "c_rating": 50},
        driver={"preset": "esc_30a", "flyback_diode": None, "signal": "pwm400"},
        controller={
            "board": "esp32_devkit",
            "regulator": None,
            "powered_from": "bec",
            "baro": True,
        },
    )
    for key, value in over.items():
        base[key] = {**base[key], **value} if isinstance(value, dict) else value
    return parse_build(base)


def _levels(result, topic):
    return {c.level for c in result.checks if c.topic == topic}


def test_custom_layout_is_in_millimetres():
    """A custom hexagon must give the same answer as the same hex_x frame."""
    motors = [
        {"x_mm": 250 * np.cos(a), "y_mm": 250 * np.sin(a), "spin": "cw" if i % 2 else "ccw"}
        for i, a in enumerate(np.radians(np.arange(30, 390, 60)))
    ]
    hexa = evaluate(
        _brushless(frame={"layout": "hex_x", "motor_spacing_mm": 500}), samples=0, fly=False
    )
    custom = evaluate(
        _brushless(frame={"layout": "custom", "motor_spacing_mm": None, "motors": motors}),
        samples=0,
        fly=False,
    )
    assert custom.nominal.mass_kg == pytest.approx(hexa.nominal.mass_kg, rel=0.02)
    assert custom.nominal.thrust_to_weight == pytest.approx(hexa.nominal.thrust_to_weight, rel=0.02)


@pytest.mark.parametrize(
    "code,expected", [("0820", (8, 20)), ("0716", (7, 16)), ("8520", (8.5, 20)), ("1020", (10, 20))]
)
def test_coreless_codes_with_a_leading_zero(code, expected):
    assert parts.coreless_size(code) == pytest.approx(expected)


@pytest.mark.parametrize(
    "code,expected",
    [
        ("3020", (3.0, 2.0, None)),
        ("3018", (3.0, 1.8, None)),
        ("1045", (10.0, 4.5, None)),
        ("1555", (15.0, 5.5, None)),
        ("9450", (9.4, 5.0, None)),
        ("5.1x4.3x3", (5.1, 4.3, 3)),
    ],
)
def test_prop_codes_small_props_and_blade_counts(code, expected):
    d, p, b = parts.parse_prop_full(code)
    assert (d, p, b) == (pytest.approx(expected[0]), pytest.approx(expected[1]), expected[2])


def test_blade_count_from_the_prop_code():
    spec = parse_build(_raw(propeller={"size": "5.1x4.3x3", "diameter_mm": None}))
    assert spec.propeller.blades == 3


def test_unquoted_octal_motor_size_is_explained():
    # YAML reads `size: 0716` as octal 462: the spec refuses it and says why.
    with pytest.raises(ConfigError, match="quotes"):
        parse_build(_raw(motor={"size": 462}))


def test_21700_cells_are_real_18650_5000_is_fake():
    li = {
        "chemistry": "liion",
        "cells": 3,
        "capacity_mah": 5000,
        "c_rating": None,
        "cell_max_current_a": 35,
    }
    fake = evaluate(_brushless(battery=li), samples=0, fly=False)
    assert "fail" in _levels(fake, "battery")
    real = evaluate(_brushless(battery={**li, "cell_size": "21700"}), samples=0, fly=False)
    assert "fail" not in _levels(real, "battery")
    assert real.profile.battery.capacity_mah == pytest.approx(5000)
    assert real.assembly.est["battery_mass_g"].value == pytest.approx(3 * 70 + 9)


def test_regulator_input_voltage_is_checked():
    # ME6211 (6.5 V max) on a 3S pack, no BEC: the board would burn.
    r = evaluate(
        _brushless(controller={"board": "esp32_s3_mini", "powered_from": "battery"}),
        samples=0,
        fly=False,
    )
    assert any(c.level == "fail" and "will burn" in c.en for c in r.checks)
    # AMS1117 (15 V max) on 4S: the same.
    r = evaluate(
        _brushless(battery={"cells": 4}, controller={"powered_from": "battery"}),
        samples=0,
        fly=False,
    )
    assert any(c.level == "fail" and "will burn" in c.en for c in r.checks)
    # AMS1117 from 3S directly: inside its rating, but ~1.4 W of heat.
    r = evaluate(_brushless(controller={"powered_from": "battery"}), samples=0, fly=False)
    assert any(c.level == "fail" and "overheats" in c.en for c in r.checks)
    # The same board from the ESC's 5 V BEC is fine.
    r = evaluate(_brushless(), samples=0, fly=False)
    assert "fail" not in _levels(r, "power")


def test_cold_air_does_not_fail_a_good_angle_mode_build():
    for temp in (0.0, 5.0):
        r = evaluate(load_build("micro_coreless_1s"), samples=0, ambient_c=temp)
        assert r.flight.passed, (temp, r.flight.problems)
        assert r.verdict != "fail"


def test_power_check_sees_the_cold_battery():
    warm = evaluate(load_build("micro_coreless_1s"), samples=0, fly=False, ambient_c=25.0)
    cold = evaluate(load_build("micro_coreless_1s"), samples=0, fly=False, ambient_c=-10.0)
    assert _levels(warm, "power") <= {"ok", "info"}
    assert "warn" in _levels(cold, "power") or "fail" in _levels(cold, "power")


def test_no_rearming_while_the_supply_is_still_low():
    cfg = load_profile("esp32_mini")
    cfg = dataclasses.replace(cfg, fc=dataclasses.replace(cfg.fc, brownout_v=3.9))
    v = Vehicle(cfg, sensors="ideal")
    v.sim.battery.soc = 0.05  # rests at ~3.5 V: below the brownout level even unloaded
    v.set_sticks(Sticks(throttle=0.5))
    v.run(1.0)
    assert v.sim.brownouts == 1 and not v.sim.supply_ok
    v.takeoff(1.0)
    v.run(3.0)
    assert not v.fc.armed and v.state.altitude < 0.05


@pytest.mark.parametrize(
    "over,match",
    [
        ({"battery": {"cells": "1S", "capacity_mah": "600mAh", "c_rating": "25C"}}, None),
        ({"driver": {"preset": "AO3400 "}}, None),
        ({"controller": {"board": "esp32"}}, "unknown board"),
        ({"frame": {"motor_spacing_mm": None}}, "motor_spacing_mm"),
        ({"frame": {"layout": "custom", "motors": [{"x": 1, "y": 2, "spin": "cw"}] * 4}}, "x_mm"),
        ({"frame": {"layout": "custom", "motors": []}}, "lists its motors"),
        ({"battery": {"cells": "three"}}, "must be a number"),
        ({"driver": {"preset": None, "type": "esc"}}, "max_current_a"),
        ({"driver": {"signal": "PWM"}}, "unknown signal"),
        ({"propeller": {"size": "8x4.5x3x1", "diameter_mm": None}}, "propeller size"),
    ],
)
def test_beginner_input_parses_or_gets_a_friendly_error(over, match):
    if match is None:
        spec = parse_build(_raw(**over))
        assert evaluate(spec, samples=0, fly=False).nominal.thrust_to_weight > 1
    else:
        with pytest.raises(ConfigError, match=match):
            parse_build(_raw(**over))


def test_brushless_with_resistance_and_mass_but_no_size():
    spec = _brushless(motor={"size": None, "resistance_mohm": 110, "mass_g": 52})
    assert evaluate(spec, samples=0, fly=False).nominal.thrust_to_weight > 1


def test_esc_signal_not_given_is_assumed_400hz_and_said():
    r = evaluate(
        _brushless(
            driver={"preset": None, "type": "esc", "max_current_a": 30, "bec_v": 5, "signal": None}
        ),
        samples=0,
        fly=False,
    )
    assert r.profile.esc.update_hz == 400.0
    assert any("signal not given" in c.en for c in r.checks)


def test_build_never_overwrites_a_hand_made_profile(tmp_path, capsys):
    target = tmp_path / "mine.yaml"
    target.write_text("# my own profile\n", encoding="utf-8")
    code = main(["build", "micro_coreless_1s", "--samples", "0", "--no-fly", "--out", str(target)])
    assert code == 0
    assert target.read_text(encoding="utf-8") == "# my own profile\n"
    assert "not written" in capsys.readouterr().out
    fresh = tmp_path / "new" / "dir" / "micro.yaml"
    main(["build", "micro_coreless_1s", "--samples", "0", "--no-fly", "--out", str(fresh)])
    assert fresh.exists()
    # ... and a profile it made itself may be refreshed.
    main(["build", "micro_coreless_1s", "--samples", "0", "--no-fly", "--out", str(fresh)])
    assert "not written" not in capsys.readouterr().out


def _lopsided():
    cfg = load_profile("quad5_pi5_hailo")
    motors = tuple(
        MotorPosition(x, y, spin)
        for x, y, spin in ((150, -80, "ccw"), (-60, 80, "ccw"), (150, 80, "cw"), (-60, -80, "cw"))
    )
    frame = FrameConfig(
        layout="custom", body_size_mm=(120, 70, 45), leg_height_mm=18, mass_g=130, motors=motors
    )
    return dataclasses.replace(cfg, frame=frame)


def test_mixer_keeps_the_torque_direction_on_a_lopsided_frame():
    cfg = _lopsided()
    mixer = Mixer(Airframe.from_config(cfg), RotorModel.from_config(cfg), 0.05)
    assert mixer.share.max() / mixer.share.min() > 2  # really lopsided
    rng = np.random.default_rng(0)
    for _ in range(500):
        torque = rng.normal(size=3) * rng.uniform(0.1, 3.0)
        _, info = mixer.mix(rng.uniform(0, 40), torque, 16.0)
        got = (mixer.allocation @ info["thrusts"])[1:3]
        if np.linalg.norm(got) > 1e-6:
            cos = got @ torque[:2] / np.linalg.norm(got) / np.linalg.norm(torque[:2])
            assert cos > 0.9999


def test_calculator_counts_the_most_loaded_motor():
    from drone_sim.calc import analyze

    even, lop = analyze(load_profile("quad5_pi5_hailo")), analyze(_lopsided())
    assert even.load_factor == pytest.approx(1.0)
    assert lop.load_factor > 1.3
    assert lop.thrust_to_weight < even.thrust_to_weight / 1.3


def test_brushless_esc_limits_spin_up_current():
    cfg = load_profile("quad5_pi5_hailo")
    limit = cfg.esc.phase_current_limit(cfg.motor.brushed)
    assert limit == pytest.approx(1.25 * cfg.esc.burst_a)
    v = Vehicle(cfg, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(2.0)
    peak = 0.0
    for _ in range(500):
        v.step()
        peak = max(peak, float(v.sim.motor_current.max()))
    assert peak <= limit * 1.001
    # A brushed MOSFET driver has no such limit.
    mini = load_profile("esp32_mini")
    assert mini.esc.phase_current_limit(mini.motor.brushed) is None


def test_no_barometer_means_height_drifts_above_the_rangefinder():
    base = load_profile("esp32_mini").sensors
    errs = {}
    for baro in (True, False):
        cfg = dataclasses.replace(base, baro=baro, rangefinder_max_m=1.2)
        worst = []
        for seed in range(6):
            est = StateEstimator(cfg, seed=seed)
            v = Vehicle(load_profile("esp32_mini"), sensors="ideal")
            # 5 m up, level: the downward rangefinder's ray is 5 m to the floor too.
            at5 = {"position": np.array([0.0, 0.0, 5.0]), "altitude": 5.0, "range_down": 5.0}
            truth = dataclasses.replace(v.state, **at5)
            e = 0.0
            for k in range(1, 1001):  # 10 s at 5 m
                e = est.estimate(dataclasses.replace(truth, time=k * 0.01)).altitude - 5.0
            worst.append(abs(e))
        errs[baro] = max(worst)
    assert errs[True] < 0.8
    assert errs[False] > 1.5  # 0.5 * 0.08 m/s^2 * (10 s)^2 = 4 m at 1 sigma


def test_reset_from_guided_falls_back_to_alt_hold():
    v = Vehicle(load_profile("quad5_pi5_hailo"), sensors="ideal")
    v.set_mode(FlightMode.GUIDED)
    assert v.mode is FlightMode.GUIDED
    v.reset()
    assert v.mode is FlightMode.ALT_HOLD


@pytest.mark.parametrize("name", ["quad5_pi5_hailo", "quad450_jetson", "esp32_mini"])
def test_takeoff_spools_up_without_collapsing_the_pack(name):
    """The FC ramps the motors from idle over fc.spool_up_s (ArduPilot MOT_SPOOL_TIME):
    a fresh pack must not sag towards empty at takeoff."""
    cfg = load_profile(name)
    v = Vehicle(cfg, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(1.0)
    worst, early = 99.0, 0.0
    for _ in range(int(3 / v.dt)):
        v.step()
        worst = min(worst, v.state.battery_voltage / cfg.battery.cells)
        if v.state.time < 0.1:
            early = max(early, float(v.sim.throttle.max()))
    assert worst > 3.7
    assert early < 0.3  # still spooling up 0.1 s after the first command


# ---- second review: input units, ranges, formats, the profile file -----------------


@pytest.mark.parametrize(
    "section, key, given, field, expected",
    [
        ("frame", "mass_g", "1.1 kg", "mass_g", 1100.0),
        ("frame", "mass_g", "12 г", "mass_g", 12.0),
        ("frame", "motor_spacing_mm", "12 cm", "motor_spacing_mm", 120.0),
        ("frame", "motor_spacing_mm", "0.12 m", "motor_spacing_mm", 120.0),
        ("battery", "capacity_mah", "0.6Ah", "capacity_mah", 600),
        ("battery", "c_rating", "25C", "c_rating", 25.0),
        ("battery", "internal_resistance_mohm", "0.02 ohm", "internal_resistance_mohm", 20.0),
        ("motor", "voltage_v", "3,7 V", "voltage_v", 3.7),
        ("motor", "no_load_rpm", "50000 rpm", "no_load_rpm", 50000.0),
        ("controller", "capacitor_uf", "100 µF", "capacitor_uf", 100.0),
    ],
)
def test_units_are_read_not_dropped(section, key, given, field, expected):
    spec = parse_build(_raw(**{section: {key: given}}))
    assert getattr(getattr(spec, section), field) == pytest.approx(expected)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"frame": {"mass_g": "12 mm"}}, "does not fit"),
        ({"motor": {"no_load_rpm": "50 kg"}}, "does not fit"),
        ({"motor": {"no_load_rpm": "50,000"}}, "ambiguous"),
        ({"frame": {"mass_g": 0}}, "plausible range"),
        ({"frame": {"mass_g": -12}}, "plausible range"),
        ({"battery": {"capacity_mah": 0.6}}, "whole number|plausible range"),
        ({"battery": {"c_rating": 0}}, "plausible range"),
        ({"motor": {"no_load_rpm": 5}}, "plausible range"),
        ({"frame": {"motor_spacing_mm": 0.12}}, "plausible range"),
        ({"budget_usd": "fifty"}, "must be a number"),
        ({"wiring_mass_g": -3}, "plausible range"),
    ],
)
def test_wrong_units_typos_and_zeros_are_refused(over, match):
    with pytest.raises(ConfigError, match=match):
        parse_build(_raw(**over))


def test_top_level_numbers_are_coerced():
    spec = parse_build(_raw(budget_usd="50 $", wiring_mass_g="3 g"))
    assert spec.budget_usd == 50.0 and spec.wiring_mass_g == 3.0


@pytest.mark.parametrize(
    "cells, expected",
    [(3, (3, 3)), ("3S", (3, 3)), ("2-4S", (2, 4)), ([4, 2], (2, 4)), ([3], (3, 3))],
)
def test_esc_cell_range_formats(cells, expected):
    spec = _brushless(driver={"preset": None, "type": "esc", "max_current_a": 30, "cells": cells})
    assert spec.driver.cells == expected


def test_esc_cell_range_out_of_bounds():
    with pytest.raises(ConfigError, match="1-14S"):
        _brushless(driver={"preset": None, "type": "esc", "max_current_a": 30, "cells": "1-20S"})


def test_body_size_as_a_string():
    spec = parse_build(_raw(frame={"body_size_mm": "50 x 30 x 12 mm"}))
    assert spec.frame.body_size_mm == (50.0, 30.0, 12.0)


def test_motors_list_needs_the_custom_layout():
    motors = [{"x_mm": 60, "y_mm": 60, "spin": "cw"}] * 4
    with pytest.raises(ConfigError, match="layout: custom"):
        parse_build(_raw(frame={"motors": motors}))


def test_custom_motors_all_at_the_centre_are_refused():
    motors = [
        {"x_mm": x, "y_mm": y, "spin": s}
        for x, y, s in (
            (0.1, 0.1, "cw"),
            (-0.1, 0.1, "ccw"),
            (-0.1, -0.1, "cw"),
            (0.1, -0.1, "ccw"),
        )
    ]
    with pytest.raises(ConfigError, match="millimetres from the centre"):
        parse_build(_raw(frame={"layout": "custom", "motor_spacing_mm": None, "motors": motors}))


def test_liion_with_a_c_rating_is_refused():
    with pytest.raises(ConfigError, match="rated in amps"):
        parse_build(_raw(battery={"chemistry": "liion", "c_rating": 10, "capacity_mah": 2500}))


@pytest.mark.parametrize("code", ["1020", "2080", "5x1"])
def test_impossible_prop_codes_are_refused(code):
    with pytest.raises(ValueError, match="no real propeller"):
        parts.parse_prop_full(code)
    with pytest.raises(ConfigError):
        _brushless(propeller={"size": code})


def test_build_name_is_a_plain_file_name():
    assert parse_build(_raw(name="../../evil drone")).name == "evil_drone"
    assert parse_build(_raw(name="CON")).name == "CON_build"


def test_yaml_errors_and_windows_encodings(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("frame:\n\tmass_g: 12\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"not valid YAML.*tabs"):
        load_build(bad)
    ru = tmp_path / "ru.yaml"
    text = (BUILDS_DIR / "micro_coreless_1s.yaml").read_text(encoding="utf-8")
    text += "# моя рама, вес 12 г\n"
    ru.write_bytes(text.encode("cp1251"))
    assert load_build(ru).frame.mass_g == 12
    with pytest.raises(ConfigError, match="folder"):
        load_build(tmp_path)


def test_out_pointing_at_a_folder_is_an_error(tmp_path, capsys):
    code = main(
        ["build", "micro_coreless_1s", "--samples", "0", "--no-fly", "--out", str(tmp_path)]
    )
    assert code == 2
    assert "folder" in capsys.readouterr().err


def test_a_generated_profile_edited_by_hand_is_not_overwritten(tmp_path, capsys):
    target = tmp_path / "micro.yaml"
    args = ["build", "micro_coreless_1s", "--samples", "0", "--no-fly", "--out", str(target)]
    main(args)
    assert profile_is_untouched(target)
    edited = target.read_text(encoding="utf-8").replace("mass_g: 12", "mass_g: 13.4", 1)
    target.write_text(edited, encoding="utf-8")
    assert not profile_is_untouched(target)
    capsys.readouterr()
    main(args)
    assert "not written" in capsys.readouterr().out
    assert target.read_text(encoding="utf-8") == edited
    main([*args, "--force"])
    assert profile_is_untouched(target)


def test_shopping_list_mosfet_rating_does_not_shrink_with_a_poor_mosfet():
    good = evaluate(parse_build(_raw()), samples=0, fly=False)
    poor = evaluate(
        parse_build(
            _raw(
                driver={
                    "preset": None,
                    "type": "mosfet",
                    "rds_on_mohm": 270,
                    "rds_at_v": 10,
                    "gate_threshold_max_v": 4.0,
                    "max_current_a": 9,
                }
            )
        ),
        samples=0,
        fly=False,
    )
    assert poor.assembly.facts["motor_peak_a"] < good.assembly.facts["motor_peak_a"] / 2
    assert poor.assembly.facts["mosfet_rating_a"] == good.assembly.facts["mosfet_rating_a"]
    assert good.assembly.facts["mosfet_rating_a"] >= 1.5 * good.assembly.facts["motor_peak_a"]


# ---- third review: more beginner input ----------------------------------------------


@pytest.mark.parametrize(
    "body, expected",
    [("11 x 9 x 4 cm", (110.0, 90.0, 40.0)), ("110х90х40", (110.0, 90.0, 40.0))],
)
def test_body_size_unit_applies_to_all_three(body, expected):
    assert parse_build(_raw(frame={"body_size_mm": body})).frame.body_size_mm == expected


@pytest.mark.parametrize("size", ["127x114", "5mm"])
def test_prop_code_diameter_is_range_checked_not_a_crash(size):
    with pytest.raises(ConfigError, match="in inches"):
        _brushless(propeller={"size": size})


@pytest.mark.parametrize(
    "over",
    [
        {"frame": {"motors": 6}},
        {"extras": 5},
        {"battery": {"cells": float("nan")}},
        {"propeller": {"blades": float("inf")}},
    ],
)
def test_odd_input_is_a_config_error_not_a_traceback(over):
    with pytest.raises(ConfigError):
        parse_build(_raw(**over))


def test_undecodable_and_utf16_files(tmp_path):
    bad = tmp_path / "cp866.yaml"
    bad.write_bytes((BUILDS_DIR / "micro_coreless_1s.yaml").read_bytes() + b"# \x98\n")
    with pytest.raises(ConfigError, match="UTF-8"):
        load_build(bad)
    u16 = tmp_path / "u16.yaml"
    u16.write_bytes((BUILDS_DIR / "micro_coreless_1s.yaml").read_text("utf-8").encode("utf-16"))
    assert load_build(u16).frame.mass_g == 12


@pytest.mark.parametrize(
    "prop, match",
    [
        ({"size": "1045", "diameter_mm": 127}, "disagree"),
        ({"size": "1045", "pitch_in": 9}, "disagree"),
        ({"size": None, "diameter_mm": 127, "pitch_in": 9}, "no real propeller"),
        ({"size": "5x4.5x2.5"}, "cannot read"),
        ({"size": "5x4x0"}, "cannot read"),
    ],
)
def test_conflicting_or_impossible_prop_inputs(prop, match):
    with pytest.raises(ConfigError, match=match):
        _brushless(propeller=prop)


def test_custom_motor_coordinates_are_range_checked():
    motors = [
        {"x_mm": x, "y_mm": y, "spin": s}
        for x, y, s in (("141 m", 60, "cw"), (-60, 60, "ccw"), (-60, -60, "cw"), (60, -60, "ccw"))
    ]
    with pytest.raises(ConfigError, match="from the centre"):
        parse_build(_raw(frame={"layout": "custom", "motor_spacing_mm": None, "motors": motors}))


@pytest.mark.parametrize(
    "over, path, expected",
    [
        (
            {"battery": {"internal_resistance_mohm": "0,025 Ом"}},
            "battery.internal_resistance_mohm",
            25,
        ),
        ({"frame": {"mass_g": "0,012 kg"}}, "frame.mass_g", 12),
        ({"battery": {"c_rating": "25С"}}, "battery.c_rating", 25),  # Cyrillic С
        ({"frame": {"mass_g": "12 гр"}}, "frame.mass_g", 12),
        ({"propeller": {"diameter_mm": None, "size": "65мм"}}, "propeller.size", "65мм"),
    ],
)
def test_russian_spellings_and_leading_zero_decimal_commas(over, path, expected):
    obj = parse_build(_raw(**over))
    for attr in path.split("."):
        obj = getattr(obj, attr)
    assert obj == pytest.approx(expected) if not isinstance(expected, str) else obj == expected


def test_cyrillic_x_in_size_codes():
    assert parts.parse_prop_full("10х4.5") == (10.0, 4.5, None)
    assert parts.parse_size("22х12") == (22.0, 12.0)


def test_megaohms_are_not_milliohms():
    with pytest.raises(ConfigError, match="does not fit"):
        parse_build(_raw(battery={"internal_resistance_mohm": "20 MΩ"}))


def test_rangefinder_range_in_millimetres_is_caught():
    with pytest.raises(ConfigError, match="VL53L0X"):
        parse_build(_raw(controller={"rangefinder_max_m": "4 mm"}))


@pytest.mark.parametrize("out", ["newdir/", "", "profile"])
def test_out_must_be_a_yaml_file(tmp_path, out, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = main(["build", "micro_coreless_1s", "--samples", "0", "--no-fly", "--out", out])
    assert code == 2
    assert not (tmp_path / "newdir").exists() and not (tmp_path / "profile").exists()


def test_checksum_survives_line_endings_and_bom(tmp_path):
    target = tmp_path / "micro.yaml"
    main(["build", "micro_coreless_1s", "--samples", "0", "--no-fly", "--out", str(target)])
    text = target.read_text(encoding="utf-8")
    target.write_bytes(("﻿" + text.rstrip("\n")).replace("\n", "\r\n").encode("utf-8"))
    assert profile_is_untouched(target)
