"""The constructor must not send a beginner off to burn motors or puff a LiPo: the checks
and the report's wiring and safety lines (each one found missing by the 2026-11-12 audit)."""

import dataclasses
import re

import pytest

from drone_sim.build import evaluate, load_build, parse_build, parts
from drone_sim.build.report import format_build_report, pin_map, safety, shopping_list
from drone_sim.config import load_profile  # noqa: F401  (profiles load; keeps import order)


def _brushless(**over):
    raw = {
        "name": "t",
        "frame": {"motor_spacing_mm": 450, "material": "plywood"},
        "motor": {"type": "brushless", "size": "2212", "kv": 1000, "max_current_a": 12},
        "propeller": {"size": "8045"},
        "battery": {"cells": 3, "capacity_mah": 1500, "c_rating": 25},
        "driver": {"preset": "esc_30a", "signal": "pwm400"},
        "controller": {"board": "esp32_devkit", "powered_from": "bec", "baro": True},
    }
    for key, value in over.items():
        raw[key] = {**raw[key], **value} if isinstance(value, dict) else value
    return parse_build(raw)


def _levels(result, topic):
    return {c.level for c in result.checks if c.topic == topic}


def _report(r, lang="en"):
    return format_build_report(
        r.assembly, r.profile, r.nominal, r.spreads, r.checks, r.flight, lang
    )


@pytest.mark.parametrize(("cells", "prop"), [(4, "1045"), (3, "1045")])
def test_props_that_overload_the_motor_fail(cells, prop):
    """A2212 1000KV (13 A for 60 s) with a 10x4.5 draws 15 A on 3S, 20 A on 4S."""
    r = evaluate(_brushless(propeller={"size": prop}, battery={"cells": cells, "capacity_mah": 3000,
                                                               "c_rating": 30},
                            driver={"cells": [2, 4]}),
                 samples=0, fly=False)  # fmt: skip
    assert r.nominal.max_motor_current_a > 1.25 * 12
    assert "fail" in _levels(r, "motor") and r.verdict == "fail"


def test_the_motor_inside_its_rating_passes_and_unknown_is_said():
    ok = evaluate(_brushless(), samples=0, fly=False)
    assert ok.nominal.max_motor_current_a < 12 and _levels(ok, "motor") == {"ok"}
    unknown = evaluate(_brushless(motor={"max_current_a": None}), samples=0, fly=False)
    assert _levels(unknown, "motor") == {"info"}


def test_a_lipo_label_above_30c_is_not_believed():
    r = evaluate(load_build("local_a2212_3s"), samples=0, fly=False)  # 3S 1500 "100C"
    assert r.assembly.facts["battery_max_a"] == pytest.approx(45.0)  # 30C x 1.5 Ah
    assert r.assembly.facts["battery_label_a"] == pytest.approx(150.0)
    assert any(c.level == "info" and "sales figure" in c.en for c in r.checks)
    assert r.profile.battery.max_current_a == pytest.approx(45.0)  # and the simulator too
    # Nor its resistance: a "100C" pack sags as a real 30C one (it was 0.66x the resistance).
    spec = load_build("local_a2212_3s")
    spec = dataclasses.replace(spec, battery=dataclasses.replace(spec.battery, c_rating=30.0))
    real = evaluate(spec, samples=0, fly=False)
    ir = r.profile.battery.internal_resistance_mohm
    assert ir == pytest.approx(real.profile.battery.internal_resistance_mohm)


def test_a_pack_asked_for_far_more_than_it_gives_fails():
    """1000 mAh 20C (20 A) for a 1045 on 3S (~45 A): it puffs."""
    pack = {"capacity_mah": 1000, "c_rating": 20}
    spec = _brushless(propeller={"size": "1045"}, battery=pack, motor={"max_current_a": 20})
    r = evaluate(spec, samples=0, fly=False)
    assert r.nominal.max_current_a > 1.5 * 20
    assert "fail" in _levels(r, "battery")
    within = evaluate(
        _brushless(battery={"capacity_mah": 1000, "c_rating": 30}), samples=0, fly=False
    )
    assert r.nominal.max_current_a > within.nominal.max_current_a
    assert "fail" not in _levels(within, "battery")


def test_a_deep_sag_is_said_but_does_not_fail_a_cold_micro():
    r = evaluate(load_build("micro_coreless_1s"), samples=0, fly=False, ambient_c=0.0)
    assert r.nominal.full_cell_v < 3.0
    sag = [c for c in r.checks if c.topic == "battery" and "sags" in c.en]
    assert sag and sag[0].level == "warn"


def test_a_driver_that_shuts_down_in_seconds_fails():
    """DRV8833 (2 A) on 8520s: full throttle trips it in ~9 s - a motor stops in the air."""
    raw = {
        "name": "drv",
        "frame": {"motor_spacing_mm": 120, "mass_g": 12},
        "motor": {"type": "brushed", "size": "8520", "voltage_v": 3.7, "no_load_rpm": 50000},
        "propeller": {"diameter_mm": 65},
        "battery": {"cells": 1, "capacity_mah": 600, "c_rating": 25},
        "driver": {"preset": "drv8833"},
        "controller": {"board": "esp32_s3_mini", "regulator": "me6211", "capacitor_uf": 100},
    }
    r = evaluate(parse_build(raw), samples=0, fly=False)
    assert r.nominal.full_time_to_fail_s < 30
    assert "fail" in _levels(r, "thermal")


def test_the_test_flight_has_a_wrong_model_and_a_breeze():
    """A 450 with a 250 g gimbal on a 3S2P Li-ion pack (thrust-to-weight 1.6, 1.0 at the
    bottom of its range) passed a perfect-knowledge, still-air test flight; with the FC 15 %
    off and 2 m/s of wind it does not hover on a half-drained pack."""
    heavy = parse_build({
        "name": "too_heavy",
        "frame": {"motor_spacing_mm": 450, "material": "aluminium"},
        "motor": {"type": "brushless", "size": "2212", "kv": 1000, "mass_g": 52},
        "propeller": {"size": "8045"},
        "battery": {"chemistry": "liion", "cells": 3, "parallel": 2, "capacity_mah": 3000,
                    "cell_max_current_a": 15},
        "driver": {"preset": "esc_30a"},
        "controller": {"board": "esp32_devkit", "powered_from": "bec", "capacitor_uf": 100,
                       "soft_mounted": True, "gps": True},
        "extras": [{"name": "camera gimbal", "mass_g": 250}],
    })  # fmt: skip
    r = evaluate(heavy, samples=0)
    assert 1.4 < r.nominal.thrust_to_weight < 1.8
    assert "wind" in r.flight.mode and "15%" in r.flight.mode
    assert not r.flight.passed
    from drone_sim.build.analysis import flight_test

    assert flight_test(r.profile, wind_mps=0.0, model_error=0.0).passed  # the old, ideal one
    good = evaluate(load_build("local_a2212_3s"), samples=0)
    assert good.flight.passed


def test_shopping_list_has_the_wiring_a_beginner_would_miss():
    micro = evaluate(load_build("micro_coreless_1s"), samples=0, fly=False)
    lines = " | ".join(shopping_list(micro.assembly, "en", micro.nominal))
    assert "100 k + 120 k" in lines and "GPIO1" in lines  # 4.2 V -> 2.29 V on an ADC1 pin
    assert "2.0 kOhm for 600 mA" in lines  # TP4056 at 1C, not its 1 A default
    assert "16-32 kHz" in lines and "gate resistors" in lines
    big = evaluate(load_build("local_a2212_3s"), samples=0, fly=False)
    lines = " | ".join(shopping_list(big.assembly, "en", big.nominal))
    assert "100 k + 22 k" in lines and "GPIO34" in lines
    assert "XT60" in lines and "14 AWG" in lines  # 42 A at full throttle
    assert "balance charger for 3S" in lines and "1.5 A" in lines


def test_divider_connector_and_wire_tables():
    for cells in (1, 2, 3, 4, 6, 8, 12):  # from 8S 100 k on top no longer fits
        top, bottom = parts.divider_kohm(cells)
        v = 4.2 * cells * bottom / (top + bottom)
        assert v <= parts.ADC_MAX_V and v > 0.75 * parts.ADC_MAX_V  # uses the ADC's range
    assert parts.connector_for(1.0, 2.5) == "JST-PH 2.0"
    assert parts.connector_for(3.0, 13.0) == "XT30"
    assert parts.connector_for(10.0, 42.0) == "XT60"
    assert parts.connector_for(50.0, 120.0) is None
    assert parts.wire_awg(3.0, 4.0) == 26 and parts.wire_awg(10.0, 42.0) == 14


def _gpios(text):
    out = set()
    for part in text.replace("/", ",").split(","):
        a, _, b = part.strip().partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


ADC1 = {"esp32_devkit": range(32, 40), "esp32_s3_devkit": range(1, 11),
        "esp32_s3_mini": range(1, 11), "esp32_c3_mini": range(0, 5)}  # fmt: skip


@pytest.mark.parametrize("board", list(parts.BOARDS))
def test_pin_maps_keep_off_boot_flash_and_usb_pins(board):
    b = parts.BOARDS[board]
    roles = dict(b.pins)
    used_out = _gpios(roles["motors"]) | _gpios(roles["IMU I2C SDA / SCL"])
    for gpio, why in b.avoid:
        assert not used_out & _gpios(gpio), (board, why)
        if why != "input_only":
            assert not _gpios(roles["battery voltage (ADC1)"]) & _gpios(gpio), (board, why)
    assert int(roles["battery voltage (ADC1)"]) in ADC1[board]  # ADC2 is blocked by Wi-Fi
    assert len(_gpios(roles["motors"])) == 4


def test_report_has_pins_and_safety_in_both_languages():
    r = evaluate(load_build("local_a2212_3s"), samples=0, fly=False)
    en, ru = _report(r), _report(r, "ru")
    en_words = ("props OFF", "smoke stopper", "LiPo bag", "only one ESC's red BEC")
    ru_words = ("винты СНЯТЫ", "стоп-дым", "сумке для LiPo", "только одного ESC")
    for text, words in ((en, en_words), (ru, ru_words)):
        for w in words:
            assert w in text, w
    assert "GPIO 25, 26, 27, 33" in en and "GPIO 0, 2, 5, 12, 15" in en
    micro = evaluate(load_build("micro_coreless_1s"), samples=0, fly=False)
    assert not any("BEC" in line for line in safety(micro.assembly, "en"))  # no ESCs there
    assert pin_map(micro.assembly, "ru")[1].startswith("Выводы для ESP32-S3 SuperMini")


def test_firmware_hint_follows_the_board():
    c3 = _brushless(controller={"board": "esp32_c3_mini", "powered_from": "battery",
                                "regulator": None})  # fmt: skip
    r = evaluate(c3, samples=0, fly=False)
    fw = next(c.en for c in r.checks if c.topic == "firmware")
    assert "ESP-Drone" not in fw and "experimental" in fw
    brushed = evaluate(load_build("micro_coreless_1s"), samples=0, fly=False)  # S3 SuperMini
    fw = next(c.en for c in brushed.checks if c.topic == "firmware")
    assert "ESP-Drone" not in fw  # its preset lists esp-fc only


def test_no_contradicting_supply_lines_without_a_bec():
    r = evaluate(_brushless(driver={"preset": "esc_blheli_s_30a"}), samples=0, fly=False)
    power = [c for c in r.checks if c.topic == "power"]
    assert any(c.level == "fail" and "has none" in c.en for c in power)
    assert not any(c.level == "ok" for c in power)


def test_mpu9250_is_a_known_imu():
    r = evaluate(_brushless(controller={"imu": "mpu9250"}), samples=0, fly=False)
    assert any("MPU9250" in name for name, _ in r.profile.mass_breakdown_g())


def test_every_report_line_is_translated():
    r = evaluate(load_build("local_a2212_3s"), samples=0, fly=False)
    ru = _report(r, "ru")
    tail = ru[ru.index("Список покупок") :]
    leftovers = [ln for ln in tail.splitlines() if re.search(r"\b(the|and|with|from|keep)\b", ln)]
    assert not leftovers, leftovers
