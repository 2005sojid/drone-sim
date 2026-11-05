"""The propulsion model against measured data (tests/data/bench, sources in each file).

These tests pin the shipped profiles to the bench tests they were calibrated on, and show
that the parts of the model added for realism (ESC losses, inflow) are needed: the older
ideal model fails the same checks.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import math
from pathlib import Path

import numpy as np
import pytest

from drone_sim.calc import analyze
from drone_sim.config import ESCConfig, load_profile
from drone_sim.physics.propulsion import (
    J0_PER_PITCH_RATIO,
    RotorModel,
    inflow_factors,
)

BENCH = Path(__file__).parent / "data" / "bench"
GRAM = 9.81e-3


def _rows(name: str) -> list[dict[str, str]]:
    text = "".join(
        line
        for line in (BENCH / name).read_text(encoding="utf-8").splitlines(keepends=True)
        if not line.startswith("#")
    )
    return list(csv.DictReader(io.StringIO(text)))


def _power_error(rotor: RotorModel, thrust_n: float, voltage: float, measured_w: float) -> float:
    """Relative error of the model's battery power for the measured thrust and voltage."""
    u = float(rotor.throttle_for_thrust(thrust_n, voltage))
    op = rotor.operating_point(u, voltage)
    return op["battery_current_a"] * voltage / measured_w - 1.0


# ---- shipped profiles vs the bench tests they were calibrated on ------------------------


def test_quad5_matches_its_bench_test():
    rotor = RotorModel.from_config(load_profile("quad5_pi5_hailo"))
    rows = {
        r["throttle_pct"]: r
        for r in _rows("mqtb_geprc_gr2306_2430kv.csv")
        if r["prop"] == "T-Motor 5.1x4.3x3"
    }
    for level in ("25", "50", "75"):  # hover (~30 %) to fast cruise
        r = rows[level]
        err = _power_error(
            rotor,
            float(r["thrust_g"]) * GRAM,
            float(r["voltage_v"]),
            float(r["current_a"]) * float(r["voltage_v"]),
        )
        assert abs(err) < 0.08, (level, err)
        u = float(rotor.throttle_for_thrust(float(r["thrust_g"]) * GRAM, float(r["voltage_v"])))
        rpm = rotor.operating_point(u, float(r["voltage_v"]))["rpm"]
        assert abs(rpm / float(r["rpm"]) - 1) < 0.08, (level, rpm)
    full = rows["100"]
    op = rotor.operating_point(1.0, float(full["voltage_v"]))
    assert abs(op["thrust_n"] / (float(full["thrust_g"]) * GRAM) - 1) < 0.06
    assert abs(op["battery_current_a"] / float(full["current_a"]) - 1) < 0.05
    assert abs(op["rpm"] / float(full["rpm"]) - 1) < 0.03


def test_quad450_matches_tmotor_data():
    rotor = RotorModel.from_config(load_profile("quad450_jetson"))
    rows = [r for r in _rows("tmotor_mn2212_v2.csv") if r["motor"] == "KV780" and r["bad"] == "0"]
    for r in rows:
        v = float(r["voltage_v"])
        if r["throttle_pct"] == "100":
            op = rotor.operating_point(1.0, v)
            assert abs(op["thrust_n"] / (float(r["thrust_g"]) * GRAM) - 1) < 0.03
            assert abs(op["battery_current_a"] / float(r["current_a"]) - 1) < 0.03
        else:
            err = _power_error(rotor, float(r["thrust_g"]) * GRAM, v, float(r["current_a"]) * v)
            assert abs(err) < 0.03, (r["throttle_pct"], err)


def test_esp32_mini_matches_crazyflie_data_around_its_hover():
    rotor = RotorModel.from_config(load_profile("esp32_mini"))
    errs = {}
    for r in _rows("bitcraze_crazyflie2.csv"):
        pwm = float(r["pwm_pct"])
        if pwm <= 0:
            continue
        thrust = float(r["thrust_g"]) / 4 * GRAM  # the data are for the whole quad
        motor_w = (float(r["current_a"]) - 0.24) / 4 * float(r["voltage_v"])
        errs[pwm] = _power_error(rotor, thrust, float(r["voltage_v"]), motor_w)
    # This drone hovers at ~60-70 % PWM: there the model is within 10 %.
    for pwm in (56.25, 62.5, 68.75, 75.0):
        assert abs(errs[pwm]) < 0.10, (pwm, errs[pwm])
    # Over the whole useful range (20-90 % PWM) within 20 % (low-Reynolds props).
    assert max(abs(e) for p, e in errs.items() if 18 < p < 90) < 0.20


# ---- the ESC loss term is needed --------------------------------------------------------


def _mqtb_errors(name: str, kv: float, loss_k: float) -> list[float]:
    """Power errors in the hover band (duty 0.3-0.7) when the motor and prop are taken from
    the full-throttle point only (as one would from a datasheet), with ESC loss ``loss_k``
    (dimensionless, ``P = loss_k V^2 / R 2 sqrt(d (1 - d))``)."""
    groups: dict[str, list[dict[str, str]]] = {}
    for r in _rows(name):
        groups.setdefault(r["prop"], []).append(r)
    kv_rad = kv * 2 * math.pi / 60
    errors = []
    for rows in groups.values():
        full = next(r for r in rows if r["throttle_pct"] == "100")
        w = float(full["rpm"]) * 2 * math.pi / 60
        v, i = float(full["voltage_v"]), float(full["current_a"])
        i0 = 1.0
        resistance = (v - w / kv_rad) / i
        rotor = RotorModel(
            kt=float(full["thrust_g"]) * GRAM / w**2,
            kq=(i - i0) / kv_rad / w**2,
            kv_rad=kv_rad,
            resistance=resistance,
            no_load_current=i0,
            time_constant=0.02,
            radius=0.0635,
            esc_loss_k=loss_k / resistance,
        )
        for r in rows:
            if r["throttle_pct"] in ("25", "50", "75"):
                # Measured rpm -> the thrust the model would make there; compare power.
                w = float(r["rpm"]) * 2 * math.pi / 60
                thrust = float(rotor.thrust(w))
                vv = float(r["voltage_v"])
                if 0.3 <= float(rotor.throttle_for_thrust(thrust, vv)) <= 0.7:
                    errors.append(_power_error(rotor, thrust, vv, float(r["current_a"]) * vv))
    return errors


@pytest.mark.parametrize(
    "name, kv", [("mqtb_tmotor_f60pro_2280kv.csv", 2280), ("mqtb_geprc_gr2306_2430kv.csv", 2430)]
)
def test_partial_throttle_power_needs_esc_losses(name, kv):
    ideal = np.array(_mqtb_errors(name, kv, 0.0))
    assert len(ideal) >= 8
    default = np.array(_mqtb_errors(name, kv, ESCConfig().loss_coefficient(brushed=False)))
    # Ideal motor + ideal ESC under-predicts power badly (flight time far too long) ...
    assert ideal.mean() < -0.18
    # ... the default loss term brings it within ~12 % on average, ~25 % worst case.
    assert abs(default.mean()) < 0.13
    assert np.abs(default).max() < 0.27
    assert np.abs(ideal).mean() > 2 * np.abs(default).mean()


# ---- inflow model vs the UIUC wind tunnel -------------------------------------------------


def test_inflow_model_matches_uiuc_wind_tunnel_data():
    rows = _rows("uiuc_5in_inflow.csv")
    err_t, err_p, static_t = [], [], []
    for r in rows:
        j0 = J0_PER_PITCH_RATIO * float(r["pitch_in"]) / float(r["diameter_in"])
        x = float(r["J"]) / j0
        if x >= 0.95:
            continue
        ct0, cp0 = float(r["ct0"]), float(r["cp0"])
        kt, kq = inflow_factors(x)
        err_t.append((ct0 * float(kt) - float(r["CT"])) / ct0)
        err_p.append((cp0 * float(kq) - float(r["CP"])) / cp0)
        static_t.append((ct0 - float(r["CT"])) / ct0)
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
    assert len(err_t) > 50
    assert rms(err_t) < 0.08 and rms(err_p) < 0.09
    # Ignoring inflow (static coefficients) is far worse.
    assert rms(static_t) > 3 * rms(err_t)


def test_inflow_factors_shape():
    kt, kq = inflow_factors(np.array([0.0, 0.5, 1.0, 2.0, -0.3, -5.0]))
    assert kt[0] == pytest.approx(1.0) and kq[0] == pytest.approx(1.0)
    assert 0 < kt[1] < 1 and 0 < kq[1] < 1
    assert kt[2] == pytest.approx(0.0, abs=1e-12)  # zero thrust at J0
    assert kt[3] == kt[2] and kq[3] == kq[2]  # clamped beyond the measured range
    assert kt[4] > 1 and kq[4] > 1  # descending: more angle of attack
    assert kt[5] == pytest.approx(1 + 0.19 * 0.5)  # extrapolation capped


def test_rotor_from_profile_uses_pitch_for_j0():
    cfg = load_profile("quad5_pi5_hailo")
    rotor = RotorModel.from_config(cfg)
    assert rotor.j0 == pytest.approx(0.93 * 4.3 / 5.1)
    # The profile's loss_k (dimensionless) becomes W/V^2 for this motor: 0.078 at 64 mOhm,
    # the value fitted directly to the bench data.
    assert rotor.esc_loss_k == pytest.approx(0.078, rel=0.01)
    assert ESCConfig().loss_coefficient(brushed=True) == pytest.approx(0.02)
    assert ESCConfig().loss_coefficient(brushed=False) == pytest.approx(0.0045)
    assert ESCConfig(loss_k=0.0).loss_coefficient(brushed=False) == 0.0  # an ideal ESC
    brushed = RotorModel.from_config(
        dataclasses.replace(
            cfg,
            motor=dataclasses.replace(cfg.motor, type="brushed"),
            esc=dataclasses.replace(cfg.esc, loss_k=None),
        )
    )
    assert brushed.esc_loss_k == pytest.approx(0.02 / cfg.motor.resistance)


def test_esc_loss_does_not_punish_a_higher_voltage_build():
    """The same 5" airframe on 6S with a motor wound for it (kv x 4/6, R x (6/4)^2) hovers
    on about the same power as on 4S, as real 6S builds do."""
    cfg = load_profile("quad5_pi5_hailo")
    six = dataclasses.replace(
        cfg,
        motor=dataclasses.replace(
            cfg.motor, kv=cfg.motor.kv * 4 / 6, resistance_mohm=cfg.motor.resistance_mohm * 2.25
        ),
        battery=dataclasses.replace(cfg.battery, cells=6),
    )
    p4, p6 = analyze(cfg).hover_power_w, analyze(six).hover_power_w
    assert p6 == pytest.approx(p4, rel=0.10)
