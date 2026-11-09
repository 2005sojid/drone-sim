"""Checks against published measurements that were NOT used to tune the simulator
(docs/validation.md). If one of these fails after a model change, re-measure and update
that page: the numbers there are quoted from here."""

from __future__ import annotations

import copy
import dataclasses
import math

import pytest
import yaml

from drone_sim.build import assemble, parse_build
from drone_sim.build.spec import BUILDS_DIR
from drone_sim.calc import analyze
from drone_sim.companion.devices import DEVICES
from drone_sim.config import load_profile

G_PER_N = 1000 / 9.80665


def _build(auw_g: float, **changes):
    """builds/local_a2212_3s.yaml with some parts changed, ballasted to the reported weight."""
    raw = yaml.safe_load((BUILDS_DIR / "local_a2212_3s.yaml").read_text(encoding="utf-8"))
    raw = copy.deepcopy(raw)
    for path, v in changes.items():
        sec, key = path.split("__")
        raw.setdefault(sec, {})[key] = v
    cfg = assemble(parse_build(raw)).profile()
    extra = auw_g - cfg.mass_kg * 1000
    assert extra >= 0
    raw["extras"] = [{"name": "to the reported weight", "mass_g": round(extra, 1)}]
    return assemble(parse_build(raw)).profile()


def test_crazyflie_class_flight_time():
    """Bitcraze datasheet: 27-29 g, 250 mAh, 7 min."""
    mini = load_profile("esp32_mini")
    cf = dataclasses.replace(
        mini,
        battery=dataclasses.replace(mini.battery, capacity_mah=250, mass_g=7.1),
        frame=dataclasses.replace(mini.frame, mass_g=mini.frame.mass_g - 5.5),
    )
    assert 27 <= cf.mass_kg * 1000 <= 29
    p = analyze(cf)
    to_empty = p.flight_time_min / 0.8  # analyze stops at 20 % left
    assert to_empty == pytest.approx(7.0, rel=0.15)
    assert p.flight_time_min == pytest.approx(6.1, abs=0.3)  # as quoted in validation.md


def test_dji_e310_class_max_thrust():
    """DJI E310 spec: 2312 960 kV with 9.4x5.0 props, max 800 g per rotor at 12 V."""
    cfg = _build(1400, motor__size="2312", motor__kv=960, motor__mass_g=60,
                 propeller__size="9450", battery__capacity_mah=2200,
                 battery__c_rating=30)  # fmt: skip
    thrust = analyze(cfg).max_thrust_per_motor_n * G_PER_N
    assert thrust == pytest.approx(800, rel=0.10)
    assert thrust == pytest.approx(741, abs=25)


def test_f450_920kv_4s_hover_current():
    """ArduPilot forum: 0.94 kg, 920 kV, 10x3.8, 4S 2200: hover 6-7 A, 20+ min."""
    cfg = _build(940, motor__kv=920, propeller__size="1038", battery__cells=4,
                 battery__capacity_mah=2200, battery__c_rating=30,
                 driver__preset="esc_blheli_s_30a",
                 controller__powered_from="battery")  # fmt: skip
    p = analyze(cfg)
    assert 6.0 <= p.hover_current_a <= 7.0 * 1.25
    assert p.hover_current_a == pytest.approx(7.2, abs=0.3)
    assert p.flight_time_min == pytest.approx(14.8, abs=0.6)


def test_f450_a2212_1045_is_optimistic_as_documented():
    """ArduPilot forum: A2212 1000 kV, 1045, ~1.2 kg + 3S 5000: 7-10 min. The model says
    ~12 min: optimistic, and validation.md says so. This pins that statement."""
    cfg = _build(1600, propeller__size="1045", battery__capacity_mah=5000,
                 battery__c_rating=30)  # fmt: skip
    p = analyze(cfg)
    assert p.flight_time_min == pytest.approx(12.0, abs=0.6)
    assert p.flight_time_min > 10.0  # if this fails, the model got better: update the docs


# ---- vision computers ----------------------------------------------------------------------

# Espressif ESP-DL READMEs: (preprocess, model, postprocess) ms; esp-detection: GFLOPs.
YOLO11N_320_GFLOPS = 1.63
ESPDET_224_GFLOPS, ESPDET_416_GFLOPS = 0.17, 0.60


@pytest.mark.parametrize(
    ("board", "measured_model_ms"),
    [("esp32s3", (418.4, 422.7)), ("esp32p4", (174.1, 177.2))],  # cat .. dog detect, 416
)
def test_espdet_pico_scales_with_its_size(board, measured_model_ms):
    dev = DEVICES[board]
    predicted = ESPDET_416_GFLOPS * dev.ms_per_gflop("pico")
    # the model-zoo figures exclude pre/post-processing (5-15 ms at this size)
    lo, hi = measured_model_ms[0], measured_model_ms[1] + 15
    assert lo * 0.95 <= predicted <= hi * 1.06


@pytest.mark.parametrize(
    ("board", "measured_640_ms", "tol"),
    [("esp32s3", 51.5 + 3906.3 + 48.0, 0.03), ("esp32p4", 15.3 + 1366.0 + 14.6, 0.10)],
)
def test_yolo11n_scales_from_320_to_640(board, measured_640_ms, tol):
    predicted = 4 * YOLO11N_320_GFLOPS * DEVICES[board].ms_per_gflop("yolo11n")
    assert predicted == pytest.approx(measured_640_ms, rel=tol)


def test_pi_zero_rate_is_between_its_two_published_runs():
    """Rovai, ncnn: YOLOv8n 320 (2.18 GFLOPs) 519 ms; YOLO11n 640 (6.55 GFLOPs) 2748 ms."""
    rate = DEVICES["pizero2w"].ms_per_gflop("pico")
    assert 519 / 2.18 < rate < 2748 / 6.55
    assert rate == pytest.approx(math.sqrt(519 / 2.18 * 2748 / 6.55), rel=0.05)


# ---- wind ----------------------------------------------------------------------------------


def test_gusts_are_stronger_than_the_dryden_low_altitude_model():
    """MIL-F-8785C: sigma_w = 0.1 W20, sigma_u = sigma_w / (0.177 + 0.000823 h_ft)^0.4."""
    from drone_sim.physics.wind import shear_factor

    w20_over_w10 = shear_factor(6.1)
    for h_m in (1.0, 3.0):
        h_ft = h_m / 0.3048
        dryden = 0.1 / (0.177 + 0.000823 * h_ft) ** 0.4 * w20_over_w10
        assert dryden == pytest.approx(0.18, abs=0.01)  # of the 10 m wind
        assert 1.3 < 0.25 / dryden < 1.5  # the CLI's default gusts: 25 % of the 10 m wind
