"""Build spec (characteristics) -> simulator profile, with every guess and its uncertainty.

``Assembly`` holds the nominal values of everything the simulator needs, each as an ``Est``
(value, 1-sigma relative uncertainty, where it came from). ``profile(factors)`` turns them
into a regular drone profile; ``factors`` multiplies chosen estimates, which is how the
Monte Carlo spread in ``drone_sim.build.analysis`` is made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from drone_sim.build import parts
from drone_sim.build.parts import Est, given
from drone_sim.build.spec import BuildSpec, DriverSpec
from drone_sim.config import CUSTOM_LAYOUT, LAYOUTS, DroneConfig, parse_profile

GPIO_V = 3.3  # ESP32 output high: what drives a MOSFET gate
WIRING_SHARE = 0.04  # leads, connectors, solder, straps: of everything else [E]
LEADS_OHM = 0.03  # thin motor leads + solder joints of a micro build [E]
NO_CAP_MARGIN_V = 0.15  # motor current spikes the averaged model does not see [E]


@dataclass(frozen=True)
class Driver:
    """The driver with every characteristic resolved (preset values, then the user's)."""

    kind: str
    label: str
    max_current_a: float | None
    peak_a: float | None
    rds_on_mohm: float | None
    rds_at_v: float | None
    gate_threshold_max_v: float | None
    drop_v: float | None
    min_supply_v: float | None
    max_supply_v: float | None
    flyback_diode: bool | None
    cells: tuple[int, int] | None
    signal: str | None
    bec_v: float | None
    bec_a: float | None
    mass_g: float
    source: str


def resolve_driver(d: DriverSpec) -> Driver:
    preset = None
    if d.preset is not None:
        if d.preset not in parts.DRIVERS:
            known = ", ".join(sorted(parts.DRIVERS))
            raise ValueError(f"unknown driver preset {d.preset!r} (known: {known})")
        preset = parts.DRIVERS[d.preset]

    def pick(name: str, preset_name: str | None = None):
        own = getattr(d, name)
        if own is not None:
            return own
        return getattr(preset, preset_name or name) if preset is not None else None

    kind = d.type or preset.kind
    if kind not in ("mosfet", "h_bridge", "esc"):
        raise ValueError(f"driver type must be mosfet, h_bridge or esc, got {kind!r}")
    return Driver(
        kind=kind,
        label=preset.label if preset else f"{kind} (your characteristics)",
        max_current_a=pick("max_current_a"),
        peak_a=pick("peak_current_a", "peak_a"),
        rds_on_mohm=pick("rds_on_mohm"),
        rds_at_v=pick("rds_at_v"),
        gate_threshold_max_v=pick("gate_threshold_max_v"),
        drop_v=pick("drop_v"),
        min_supply_v=pick("min_supply_v"),
        max_supply_v=pick("max_supply_v"),
        flyback_diode=d.flyback_diode,
        cells=pick("cells"),
        signal=pick("signal"),
        bec_v=pick("bec_v"),
        bec_a=pick("bec_a"),
        mass_g=pick("mass_g") if pick("mass_g") is not None else 0.5,
        source=preset.source if preset else "your listing",
    )


def mosfet_on_resistance(drv: Driver, gate_v: float = GPIO_V) -> float | None:
    """On-resistance (ohm) at the ESP32's 3.3 V gate drive.

    In the ohmic region Rds ~ 1 / (Vgs - Vth). Vth typical ~ 0.75 x the datasheet maximum
    [E]. A gate barely above the threshold makes the "switch" a resistor of ohms: the motor
    hardly turns (the IRF520-module trap)."""
    if drv.rds_on_mohm is None or drv.rds_at_v is None:
        return None
    rds = drv.rds_on_mohm / 1000.0
    vth = 0.75 * (drv.gate_threshold_max_v or 2.0)
    over_ref = max(drv.rds_at_v - vth, 0.1)
    over = gate_v - vth
    if over <= 0.05:
        return 50.0  # practically off
    return max(rds * over_ref / over, 0.6 * rds)


def driver_series_resistance(drv: Driver) -> Est:
    """Resistance the driver and its leads put in series with one motor. Brushless motors:
    already inside the bench-anchored resistance. Coreless motors: their datasheet winding
    resistance does not include it."""
    if drv.kind == "esc":
        return Est(0.0, 0.0, "included in the motor's bench-anchored resistance")
    if drv.kind == "mosfet":
        r = mosfet_on_resistance(drv)
        if r is None:
            return Est(0.05 + LEADS_OHM, 0.5, "MOSFET Rds(on) not given: 50 mOhm assumed")
        return Est(r + LEADS_OHM, 0.3, f"Rds(on) at a {GPIO_V} V gate + leads")
    # H-bridge: high + low side switch, or a bipolar drop expressed at ~1 A.
    if drv.rds_on_mohm is not None:
        return Est(drv.rds_on_mohm / 1000.0 + LEADS_OHM, 0.25, "bridge on-resistance + leads")
    if drv.drop_v is not None:
        return Est(drv.drop_v / 1.0, 0.3, "bipolar bridge: its voltage drop at ~1 A")
    return Est(0.6, 0.5, "bridge resistance not given: 0.6 ohm assumed")


@dataclass
class Assembly:
    spec: BuildSpec
    driver: Driver
    board: parts.BoardPreset
    regulator: parts.RegulatorPreset
    n_motors: int
    est: dict[str, Est] = field(default_factory=dict)  # every number that feeds the profile
    facts: dict[str, Any] = field(default_factory=dict)  # derived, for checks / report

    # ---- profile -----------------------------------------------------------------------
    def value(self, key: str, factors: dict[str, float] | None = None) -> float:
        f = (factors or {}).get(key, 1.0)
        return self.est[key].value * f

    def uncertain_keys(self) -> list[str]:
        return [k for k, e in self.est.items() if e.rel > 0]

    def profile_raw(self, factors: dict[str, float] | None = None) -> dict[str, Any]:
        s, v = self.spec, (lambda k: self.value(k, factors))
        brushed = s.motor.type == "brushed"
        frame: dict[str, Any] = {
            "layout": s.frame.layout,
            "body_size_mm": list(self.facts["body_size_mm"]),
            "leg_height_mm": self.facts["leg_height_mm"],
            "mass_g": round(v("frame_mass_g"), 2),
        }
        if s.frame.layout == CUSTOM_LAYOUT:
            frame["motors"] = [dict(m) for m in s.frame.motors]
        else:
            frame["motor_spacing_mm"] = s.frame.motor_spacing_mm
        resistance = v("motor_r_ohm") + v("driver_r_ohm")
        rated = self.facts.get("motor_max_current_a")
        motor = {
            "type": s.motor.type,
            "kv": round(v("motor_kv"), 1),
            "resistance_mohm": round(resistance * 1000.0, 2),
            "no_load_current_a": round(v("motor_i0_a"), 4),
            "time_constant_ms": round(v("motor_tau_ms"), 2),
            "mass_g": round(v("motor_mass_g"), 2),
            "diameter_mm": self.facts["motor_diameter_mm"],
        }
        if rated is not None:
            motor["max_current_a"] = rated
        esc: dict[str, Any] = {"name": self.driver.label, "loss_k": round(v("esc_loss_k"), 6)}
        if self.driver.kind == "esc":
            if self.driver.max_current_a:
                esc["current_a"] = self.driver.max_current_a
            if self.driver.peak_a:
                esc["burst_a"] = self.driver.peak_a
        elif self.driver.max_current_a:
            esc["current_a"] = self.driver.max_current_a
            if self.driver.peak_a:
                esc["burst_a"] = self.driver.peak_a
        hz = self.facts["esc_update_hz"]
        if hz:
            esc["update_hz"] = hz
        bat = s.battery
        battery = {
            "cells": bat.cells,
            "capacity_mah": round(v("battery_capacity_mah"), 1),
            "internal_resistance_mohm": round(v("battery_ir_mohm"), 2),
            "mass_g": round(v("battery_mass_g"), 2),
            "chemistry": bat.chemistry,
            "max_continuous_a": round(self.facts["battery_max_a"], 2),
        }
        prop = {
            "diameter_in": round(self.facts["prop_d_in"], 4),
            "pitch_in": round(self.facts["prop_pitch_in"], 4),
            "blades": s.propeller.blades,
            "mass_g": round(v("prop_mass_g"), 3),
            "ct": round(v("prop_ct"), 5),
            "cp": round(v("prop_cp"), 5),
        }
        c = s.controller
        components = [
            {
                "name": f"flight controller: {self.board.label}",
                "mass_g": round(v("board_mass_g"), 2),
                "power_w": self.board.avg_power_w,
            },
            {"name": f"IMU: {parts.IMUS[c.imu][0]}", "mass_g": parts.IMUS[c.imu][1]},
            {
                "name": f"motor drivers x{self.n_motors}: {self.driver.label}",
                "mass_g": round(self.driver.mass_g * self.n_motors, 2),
            },
            {"name": "wiring, connectors, solder", "mass_g": round(v("wiring_mass_g"), 2)},
        ]
        if c.baro:
            components.append({"name": "barometer", "mass_g": 1.0, "power_w": 0.01})
        if c.rangefinder_max_m > 0:
            components.append({"name": "ToF rangefinder", "mass_g": 1.0, "power_w": 0.1})
        if c.optical_flow:
            components.append({"name": "optical-flow sensor", "mass_g": 1.0, "power_w": 0.15})
        if c.gps:
            components.append({"name": "GPS", "mass_g": 10.0, "power_w": 0.3})
        if c.capacitor_uf > 0:
            components.append({"name": f"{c.capacitor_uf:g} uF capacitor", "mass_g": 1.0})
        for e in s.extras:
            components.append({"name": e.name, "mass_g": e.mass_g, "power_w": e.power_w})
        velocity = "gps" if c.gps else ("flow" if c.optical_flow else "none")
        sensors: dict[str, Any] = {"velocity_source": velocity, "baro": c.baro}
        if c.rangefinder_max_m > 0:
            sensors["rangefinder_max_m"] = c.rangefinder_max_m
        if c.imu in ("mpu6050",) and not c.soft_mounted:
            sensors["attitude_noise_deg"] = 0.8  # vibration on a hard-mounted cheap IMU [E]
            sensors["gyro_noise_dps"] = 0.4
        span = self.facts["span_mm"]
        fc = {
            "max_angle_deg": 30,
            "max_yaw_rate_dps": 180,
            "max_climb_mps": 1.5 if span < 200 else 2.5,
            "max_descent_mps": 1.0 if span < 200 else 1.5,
            "takeoff_altitude_m": 1.0,
            "land_speed_mps": 0.4 if span < 200 else 0.6,
            "idle_throttle": 0.08 if brushed else 0.05,
            "brownout_v": round(self.facts["brownout_v"], 3),
        }
        return {
            "name": s.name,
            "description": s.description or f"built from {s.source.name if s.source else s.name}",
            "frame": frame,
            "motor": motor,
            "esc": esc,
            "propeller": prop,
            "battery": battery,
            "camera": {
                "name": "no camera (simulator view only)",
                "mass_g": 0,
                "tilt_deg": 0,
                "fov_deg": 90,
                "resolution": [320, 240],
            },
            "compute": None,
            "components": components,
            "sensors": sensors,
            "fc": fc,
        }

    def profile(self, factors: dict[str, float] | None = None) -> DroneConfig:
        return parse_profile(self.profile_raw(factors))


# ---- assembly ----------------------------------------------------------------------------


def _motor(spec: BuildSpec, est: dict[str, Est], facts: dict[str, Any]) -> None:
    m = spec.motor
    brushed = m.type == "brushed"
    d_mm = l_mm = None
    if m.size is not None:
        d_mm, l_mm = parts.coreless_size(m.size) if brushed else parts.parse_size(m.size)
    facts["motor_size"] = (d_mm, l_mm)

    if m.kv is not None:
        est["motor_kv"] = Est(m.kv, 0.05 if not brushed else 0.08, "listing kv (+-5-8 %) [S]")
    if brushed:
        ref = parts.CORELESS_REF
        km = parts.km_coreless(d_mm, l_mm) if d_mm else None
        # Brushed motors are sold by voltage + no-load rpm. kv = rpm / (V - I0 R).
        i0 = (
            Est(m.no_load_current_a, 0.0, "given")
            if m.no_load_current_a is not None
            else Est(
                ref["i0"] * ((d_mm * d_mm * l_mm / ref["vol"]) ** ref["i0_exp"] if d_mm else 1.0),
                parts.CORELESS_I0_REL,
                "coreless datasheets, scaled by can volume [S]+[E]",
            )
        )
        est["motor_i0_a"] = i0
        if m.kv is None:
            kv_nl = m.no_load_rpm / m.voltage_v
            r_guess = parts.resistance_from_km(kv_nl, km) if km else 1.0
            kv = m.no_load_rpm / max(m.voltage_v - i0.value * r_guess, 0.5 * m.voltage_v)
            est["motor_kv"] = Est(kv, 0.08, "no-load rpm / volts from the listing [S]")
        kv = est["motor_kv"].value
        if m.resistance_mohm is not None:
            est["motor_r_ohm"] = given(m.resistance_mohm / 1000.0)
        elif m.stall_current_a is not None and m.voltage_v:
            est["motor_r_ohm"] = Est(
                m.voltage_v / m.stall_current_a, 0.15, "voltage / stall current [S]"
            )
        else:
            est["motor_r_ohm"] = Est(
                parts.resistance_from_km(kv, km),
                parts.CORELESS_R_REL,
                "motor constant of coreless datasheets, scaled by can volume [DS]+[E]",
            )
        mass = (
            given(m.mass_g)
            if m.mass_g is not None
            else Est(
                ref["mass"] * (d_mm * d_mm * l_mm) / ref["vol"],
                parts.CORELESS_MASS_REL,
                "coreless listings, mass ~ can volume [S]+[E]",
            )
        )
        est["motor_mass_g"] = mass
        facts["motor_diameter_mm"] = d_mm or 8.0
        facts["motor_rated_v"] = m.voltage_v
    else:
        kv = m.kv
        if d_mm:
            vol = d_mm * d_mm * l_mm
        else:  # no size: resistance and mass are given; the mass stands in for the volume
            m_ref, v_ref = parts.BRUSHLESS_MASS_REF
            vol = v_ref * (m.mass_g / m_ref) ** 1.25
        budget = m.quality == "budget"
        kr = parts.BUDGET_R_FACTOR if budget else 1.0
        ki = parts.BUDGET_I0_FACTOR if budget else 1.0
        tag = ", budget-clone losses" if budget else ""
        if m.resistance_mohm is not None:
            est["motor_r_ohm"] = given(m.resistance_mohm / 1000.0)
        else:
            est["motor_r_ohm"] = Est(
                kr * parts.resistance_from_km(kv, parts.km_brushless(d_mm, l_mm)),
                parts.BRUSHLESS_R_REL,
                f"from stator volume and kv (Km of bench-fitted motors){tag} [B]+[E]",
            )
        if m.no_load_current_a is not None:
            est["motor_i0_a"] = given(m.no_load_current_a)
        else:
            i0, kv_ref, vol_ref = parts.BRUSHLESS_I0_REF
            est["motor_i0_a"] = Est(
                ki * i0 * (kv / kv_ref) * math.sqrt(vol / vol_ref),
                parts.BRUSHLESS_I0_REL,
                f"I0 ~ kv * sqrt(stator volume) through bench-fitted motors{tag} [B]+[E]",
            )
        if m.mass_g is not None:
            est["motor_mass_g"] = given(m.mass_g)
        else:
            m_ref, v_ref = parts.BRUSHLESS_MASS_REF
            est["motor_mass_g"] = Est(
                m_ref * (vol / v_ref) ** 0.8,
                parts.BRUSHLESS_MASS_REL,
                "mass ~ stator volume^0.8 [S]+[E]",
            )
        facts["motor_diameter_mm"] = (d_mm + 6.0) if d_mm else 28.0
        facts["motor_rated_v"] = None
    facts["motor_max_current_a"] = m.max_current_a


def _propeller(spec: BuildSpec, est: dict[str, Est], facts: dict[str, Any]) -> None:
    p = spec.propeller
    if p.size is not None:
        d_in, pitch = parts.parse_prop(p.size)
    else:
        d_in, pitch = p.diameter_mm / 25.4, None
    if p.pitch_in is not None:
        pitch = p.pitch_in
    ct, cp, cls = parts.prop_coefficients(d_in, pitch, p.blades)
    if p.ct is not None:
        ct = given(p.ct)
    if p.cp is not None:
        cp = given(p.cp)
    est["prop_ct"], est["prop_cp"] = ct, cp
    est["prop_mass_g"] = (
        given(p.mass_g) if p.mass_g is not None else parts.prop_mass_g(d_in, p.blades)
    )
    facts["prop_d_in"] = d_in
    # Unknown pitch: micro props are ~0.55 P/D, larger ones ~0.45 (assumed, Est above).
    facts["prop_pitch_in"] = pitch if pitch is not None else d_in * (0.56 if d_in < 3 else 0.45)
    facts["prop_class"] = cls
    brushed = spec.motor.type == "brushed"
    # Brushed: from the Crazyflie 2.1's 7x16 motors with 45 mm props, 72 ms (flight-data
    # identification, Eschmann et al. 2024; Bitcraze's step response ~73 ms) [M], scaled
    # with the prop. Brushless: 5" class ~15 ms [E].
    tau = 72.0 * d_in / 1.77 if brushed else 15.0 * (d_in / 5.1) ** 1.55
    est["motor_tau_ms"] = Est(tau, 0.3, "spin-up time scaled from bench-fitted rotors [E]")


def _battery(spec: BuildSpec, est: dict[str, Est], facts: dict[str, Any]) -> None:
    b = spec.battery
    cap = b.capacity_mah * b.parallel
    notes = []
    if b.chemistry == "liion":
        cell = parts.LIION_CELLS[b.cell_size]
        real = min(b.capacity_mah, cell["max_mah"])
        if b.capacity_mah > cell["max_mah"]:
            notes.append("fake_label")
            real = 800.0  # "9900 mAh" no-name cells measure 240-1100 mAh [M]
            est["battery_capacity_mah"] = Est(
                real * b.parallel, 0.5, "fake label: measured no-name cells [M]"
            )
        else:
            est["battery_capacity_mah"] = given(real * b.parallel)
        ir_cell = cell["ir_mohm"] if "fake_label" not in notes else 150.0
        mass = cell["mass_g"] * b.cells * b.parallel + 3.0 * b.cells
        if b.cell_max_current_a is not None:
            imax = b.cell_max_current_a * b.parallel
        else:
            imax = 2.0 * real / 1000.0 * b.parallel  # unknown cell: ~2C (no-name ~2 A) [M]
            notes.append("max_current_assumed")
    else:
        est["battery_capacity_mah"] = given(cap)
        ir_cell = parts.LIPO_IR_MOHM_AH / max(b.capacity_mah / 1000.0, 0.05)
        wh = 3.7 * b.cells * cap / 1000.0
        mass = parts.LIPO_G_PER_WH * wh + 1.5 * b.cells
        if b.c_rating is not None:
            # The resistance from the C a pack really gives: a "100C" label is no lower
            # resistance than a real 30C pack (it was 0.66x, sag ~30 % optimistic).
            ir_cell *= (25.0 / min(b.c_rating, parts.LIPO_REAL_C_MAX)) ** 0.3
            imax = min(b.c_rating, parts.LIPO_REAL_C_MAX) * cap / 1000.0
            facts["battery_label_a"] = b.c_rating * cap / 1000.0
            if b.c_rating > parts.LIPO_REAL_C_MAX:
                notes.append("c_derated")
        else:
            # No C rating on the listing: a pouch cell made for gadgets, 1-2 C, high
            # resistance. Not for motors. [E]
            ir_cell *= 3.0
            imax = parts.GADGET_LIPO_C * cap / 1000.0
            notes.append("no_c_rating")
    if b.internal_resistance_mohm is not None:
        est["battery_ir_mohm"] = given(b.internal_resistance_mohm)
    else:
        connector = 5.0 if cap >= 1000 else 15.0  # XT60 vs JST-PH leads [E]
        est["battery_ir_mohm"] = Est(
            ir_cell * b.cells / b.parallel + connector, 0.4, "typical for size and C rating [S]+[E]"
        )
    est["battery_mass_g"] = (
        given(b.mass_g) if b.mass_g is not None else Est(mass, 0.15, "typical g/Wh [S]")
    )
    facts["battery_max_a"] = imax
    facts["battery_notes"] = notes


def _frame(spec: BuildSpec, est: dict[str, Est], facts: dict[str, Any], board) -> None:
    f = spec.frame
    if f.layout == CUSTOM_LAYOUT:
        span = 2.0 * max(math.hypot(m["x_mm"], m["y_mm"]) for m in f.motors)
    else:
        if f.motor_spacing_mm is None:
            raise ValueError("frame.motor_spacing_mm is required for a symmetric layout")
        span = float(f.motor_spacing_mm)
    facts["span_mm"] = span
    if f.mass_g is not None:
        est["frame_mass_g"] = given(f.mass_g)
    else:
        k = parts.FRAME_MASS_250.get(f.material)
        if k is None:
            raise ValueError(
                f"unknown frame material {f.material!r} ({', '.join(parts.FRAME_MASS_250)})"
            )
        est["frame_mass_g"] = Est(
            k * (span / 250.0) ** 1.6,
            parts.FRAME_MASS_REL,
            f"typical {f.material} frame of this size [E]",
        )
    body = f.body_size_mm or (
        max(55.0, 0.28 * span),
        max(30.0, 0.22 * span),
        max(12.0, 0.08 * span),
    )
    facts["body_size_mm"] = tuple(float(x) for x in body)
    facts["leg_height_mm"] = (
        f.leg_height_mm if f.leg_height_mm is not None else max(6.0, 0.12 * span)
    )


def _power(spec: BuildSpec, asm: Assembly) -> None:
    """Where the flight controller's supply browns out, in battery volts."""
    c, facts = spec.controller, asm.facts
    rail_a = asm.board.peak_a + 0.01 + (0.15 if c.optical_flow else 0.0)
    drop = asm.regulator.dropout(rail_a)
    chain = drop
    if c.powered_from == "bec":
        chain += 1.0  # linear 5 V BEC needs ~1 V of headroom [E]
    margin = 0.0 if c.capacitor_uf >= 22 else NO_CAP_MARGIN_V
    facts["rail_a"] = rail_a
    facts["regulator_dropout_v"] = drop
    facts["supply_chain_drop_v"] = chain
    facts["brownout_v"] = parts.ESP32_BROWNOUT_V + chain + margin
    facts["out_of_spec_v"] = parts.ESP32_MIN_V + chain
    facts["supply_margin_v"] = margin
    # What the regulator sees at its input, and what a linear one turns into heat there.
    if c.powered_from == "bec":
        v_in = asm.driver.bec_v or 5.0
    else:
        v_in = parts.CELL_FULL_V * spec.battery.cells
    avg_a = asm.board.avg_power_w / 3.3 + (0.1 if c.optical_flow else 0.0)
    facts["regulator_in_v"] = v_in
    facts["regulator_heat_w"] = max(v_in - 3.3, 0.0) * avg_a if asm.regulator.linear else 0.0


def assemble(spec: BuildSpec) -> Assembly:
    c = spec.controller
    if c.board not in parts.BOARDS:
        raise ValueError(f"unknown board {c.board!r} (known: {', '.join(parts.BOARDS)})")
    board = parts.BOARDS[c.board]
    reg_key = c.regulator or board.regulator
    if reg_key not in parts.REGULATORS:
        raise ValueError(f"unknown regulator {reg_key!r} (known: {', '.join(parts.REGULATORS)})")
    if c.imu not in parts.IMUS:
        raise ValueError(f"unknown IMU {c.imu!r} (known: {', '.join(parts.IMUS)})")
    driver = resolve_driver(spec.driver)
    if spec.frame.layout == CUSTOM_LAYOUT:
        n = len(spec.frame.motors)
    else:
        n = LAYOUTS[spec.frame.layout][0]
    asm = Assembly(spec, driver, board, parts.REGULATORS[reg_key], n)
    est, facts = asm.est, asm.facts
    _frame(spec, est, facts, board)
    _motor(spec, est, facts)
    _propeller(spec, est, facts)
    _battery(spec, est, facts)
    est["driver_r_ohm"] = driver_series_resistance(driver)
    brushed = spec.motor.type == "brushed"
    est["esc_loss_k"] = Est(
        0.02 if brushed else 0.0045,
        0.4,
        "partial-throttle loss, spread of bench-fitted drivers [B]",
    )
    est["board_mass_g"] = (
        given(c.mass_g) if c.mass_g is not None else Est(board.mass_g, 0.2, "typical board [E]")
    )
    if driver.kind == "esc":
        # Not given: classic PWM ESCs take ~400 Hz from a flight controller (assumed, and
        # reported). DShot is only modelled when it is said.
        signal = driver.signal or "pwm400"
        facts["esc_signal_assumed"] = driver.signal is None
        facts["esc_update_hz"] = parts.ESC_UPDATE_HZ[signal]
    else:
        facts["esc_update_hz"] = None
    _power(spec, asm)
    # Wiring: a share of everything else.
    if spec.wiring_mass_g is not None:
        est["wiring_mass_g"] = given(spec.wiring_mass_g)
    else:
        dry = (
            est["frame_mass_g"].value
            + n * (est["motor_mass_g"].value + est["prop_mass_g"].value + driver.mass_g)
            + est["battery_mass_g"].value
            + est["board_mass_g"].value
            + sum(e.mass_g for e in spec.extras)
        )
        est["wiring_mass_g"] = Est(max(1.0, WIRING_SHARE * dry), 0.5, "~4 % of the rest [E]")
    return asm
