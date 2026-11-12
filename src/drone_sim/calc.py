"""Performance calculator: will this combination of parts fly, for how long, and does
anything overheat?

Uses the same propulsion, battery and thermal models as the simulator. Flight time is not
``capacity / current``: a hover is integrated second by second with the battery model,
so the draw rises as the voltage falls, the pack warms up, and the flight ends when the
pack reaches 20 % or a cell sags below 3.3 V under load, whichever comes first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from drone_sim.config import DroneConfig, G
from drone_sim.physics.battery import CELL_FLOOR_V, EMPTY_V, HOT_C, Battery
from drone_sim.physics.propulsion import RotorModel
from drone_sim.physics.thermal import ESC_FAIL_C, MOTOR_BURN_C, steady_state, time_to

RESERVE_SOC = 0.2  # land with ~20 % left, as LiPos like it
MAX_FLIGHT_S = 4 * 3600


@dataclass(frozen=True)
class Performance:
    mass_kg: float
    max_thrust_per_motor_n: float
    # Most-loaded motor's share of the weight x motor count: 1.0 on a symmetric frame. Above
    # 1 the thrust-to-weight is limited by that motor; hover numbers assume an even load.
    load_factor: float
    thrust_to_weight: float
    hover_throttle: float
    hover_current_a: float
    hover_power_w: float
    hover_esc_loss_w: float  # all ESCs
    max_current_a: float  # whole drone at full throttle, fresh pack
    max_motor_current_a: float  # one motor at full throttle
    full_cell_v: float  # per-cell voltage at full throttle on a fresh pack (the sag)
    avionics_power_w: float
    flight_time_min: float
    flight_end: str  # why the hover flight ended
    end_pack_temp_c: float
    hover_rpm: float
    max_rpm: float
    hover_motor_c: float  # steady temperatures in a long hover
    hover_esc_c: float
    full_motor_c: float  # where full throttle would settle (if nothing failed first)
    full_esc_c: float
    full_time_to_fail_s: float  # inf when full throttle is sustainable
    ambient_c: float
    warnings: tuple[str, ...]

    @property
    def avionics_share(self) -> float:
        return self.avionics_power_w / self.hover_power_w if self.hover_power_w else 0.0


def _load_factor(cfg: DroneConfig, rotor: RotorModel) -> float:
    from drone_sim.fc.mixer import UncontrollableLayoutError, check_allocation
    from drone_sim.physics.airframe import Airframe

    try:
        share = check_allocation(
            Airframe.from_config(cfg).allocation_matrix(rotor.torque_to_thrust)
        )
    except UncontrollableLayoutError:
        return 1.0  # reported elsewhere; no level hover at all
    return max(1.0, float(cfg.motor_count * share.max()))


def _solve(cfg: DroneConfig, rotor: RotorModel, battery: Battery, throttle: float):
    """Steady state at a throttle for the battery's present state (sag <-> draw)."""
    n = cfg.motor_count
    ocv, r0, v_rc = battery.open_circuit_voltage, battery.r0, battery.v_rc
    floor = cfg.battery.cells * CELL_FLOOR_V  # same collapse floor as the simulator
    voltage = ocv - v_rc
    for _ in range(60):
        op = rotor.operating_point(throttle, voltage)
        total = n * op["battery_current_a"] + cfg.avionics_power_w / voltage
        new = 0.5 * voltage + 0.5 * max(ocv - total * r0 - v_rc, floor)
        done = abs(new - voltage) < 1e-7 * voltage
        voltage = new
        if done:
            break
    op = rotor.operating_point(throttle, voltage)
    total = n * op["battery_current_a"] + cfg.avionics_power_w / voltage
    return op, voltage, total


def _hover(cfg: DroneConfig, rotor: RotorModel, battery: Battery, guess: float | None = None):
    """Hover throttle and steady state for the battery's present state.

    Bisection to 1e-6 of throttle; ``guess`` (the previous hover throttle in a flight)
    narrows the starting bracket when it really brackets the answer."""
    weight_per_motor = cfg.mass_kg * G / cfg.motor_count

    def short(u: float) -> bool:
        return _solve(cfg, rotor, battery, u)[0]["thrust_n"] < weight_per_motor

    lo, hi = 0.0, 1.0
    if guess is not None:
        a, b = max(guess - 0.02, 0.0), min(guess + 0.02, 1.0)
        if short(a) and (b >= 1.0 or not short(b)):
            lo, hi = a, b
    while hi - lo > 1e-6:
        mid = (lo + hi) / 2
        if short(mid):
            lo = mid
        else:
            hi = mid
    op, voltage, total = _solve(cfg, rotor, battery, hi)
    return hi, op, voltage, total


def simulate_hover_flight(cfg: DroneConfig, rotor: RotorModel, ambient_c: float = 25.0):
    """Hover from a full pack until it must land. Returns (seconds, reason, pack temp)."""
    battery = Battery(cfg.battery, ambient_c=ambient_c)
    dt = 2.0
    t = 0.0
    hover = None
    while t < MAX_FLIGHT_S:
        hover, op, voltage, total = _hover(cfg, rotor, battery, hover)
        if op["thrust_n"] < cfg.mass_kg * G / cfg.motor_count * 0.999:
            return t, "cannot hold a hover any more (voltage too low)", battery.temp_c
        if voltage / cfg.battery.cells < battery.cutoff_cell_v:
            return t, f"cells sag below {battery.cutoff_cell_v} V under load", battery.temp_c
        if battery.soc <= RESERVE_SOC:
            return t, f"{RESERVE_SOC:.0%} reserve reached", battery.temp_c
        battery.step(total, dt, smoothing_s=dt)
        t += dt
    return t, "time limit", battery.temp_c


def analyze(cfg: DroneConfig, ambient_c: float = 25.0) -> Performance:
    rotor = RotorModel.from_config(cfg, ambient_c)
    cells = cfg.battery.cells

    fresh = Battery(cfg.battery, soc=1.0, ambient_c=ambient_c)
    max_op, max_v, max_current = _solve(cfg, rotor, fresh, 1.0)
    weight = cfg.mass_kg * G
    load = _load_factor(cfg, rotor)
    twr = cfg.motor_count * max_op["thrust_n"] / weight / load

    mid = Battery(cfg.battery, soc=0.5, ambient_c=ambient_c)
    hover, hover_op, hover_v, hover_current = _hover(cfg, rotor, mid)
    hover_power = hover_current * hover_v
    seconds, end_reason, end_temp = simulate_hover_flight(cfg, rotor, ambient_c)

    hov = steady_state(cfg, rotor, hover, hover_v, ambient_c)
    full = steady_state(cfg, rotor, 1.0, max_v, ambient_c)
    hover_motor, hover_esc = hov["motor_c"], hov["esc_c"]
    full_motor, full_esc = full["motor_c"], full["esc_c"]
    # From a hover-warm start, as when a pilot punches out mid-flight.
    t_fail = min(
        time_to(hover_motor, full_motor, MOTOR_BURN_C, full["motor_capacity"], full["motor_g"]),
        time_to(hover_esc, full_esc, ESC_FAIL_C, full["esc_capacity"], full["esc_g"]),
    )

    warnings: list[str] = []
    if twr < 1.3:
        warnings.append("thrust-to-weight below 1.3: it will barely lift off, if at all")
    elif twr < 2.0:
        warnings.append("thrust-to-weight below 2: sluggish, little margin for wind")
    if hover > 0.7:
        warnings.append("hover throttle above 70 %: no headroom to climb or correct")
    imax = cfg.battery.max_current_a
    if imax is not None and max_current > imax:
        warnings.append(
            f"full-throttle current {max_current:.0f} A exceeds the battery's rating ({imax:.0f} A)"
        )
    if max_v / cells < EMPTY_V[cfg.battery.chemistry]:
        warnings.append(f"heavy voltage sag at full throttle ({max_v / cells:.2f} V/cell)")
    i_motor = max_op["motor_current_a"]
    if cfg.motor.max_current_a is not None and i_motor > cfg.motor.max_current_a:
        warnings.append(
            f"full-throttle motor current {i_motor:.1f} A exceeds the motor's rating "
            f"{cfg.motor.max_current_a:g} A: full throttle in short bursts only"
        )
    esc = cfg.esc
    if esc.burst_a is not None and i_motor > esc.burst_a:
        warnings.append(
            f"full-throttle current {i_motor:.1f} A exceeds the ESC burst rating "
            f"{esc.burst_a:g} A: expect the ESC to fail"
        )
    elif esc.current_a is not None and i_motor > esc.current_a:
        warnings.append(
            f"full-throttle current {i_motor:.1f} A exceeds the ESC's continuous rating "
            f"{esc.current_a:g} A (burst only)"
        )
    if hover_motor > 100 or hover_esc > 90:
        warnings.append(
            f"runs hot in a plain hover (motor {hover_motor:.0f} C, ESC {hover_esc:.0f} C)"
        )
    if math.isfinite(t_fail) and t_fail < 60:
        warnings.append(f"full throttle burns a motor or an ESC after ~{t_fail:.0f} s")
    if end_temp > HOT_C:
        warnings.append(f"the pack reaches {end_temp:.0f} C in a hover: it is too small")
    if ambient_c < 10:
        warnings.append("cold air: warm the pack before flight, expect more sag")

    return Performance(
        mass_kg=cfg.mass_kg,
        max_thrust_per_motor_n=max_op["thrust_n"],
        thrust_to_weight=twr,
        load_factor=load,
        hover_throttle=hover,
        hover_current_a=hover_current,
        hover_power_w=hover_power,
        hover_esc_loss_w=cfg.motor_count * hover_op["esc_loss_w"],
        max_current_a=max_current,
        max_motor_current_a=i_motor,
        full_cell_v=max_v / cells,
        avionics_power_w=cfg.avionics_power_w,
        flight_time_min=seconds / 60,
        flight_end=end_reason,
        end_pack_temp_c=end_temp,
        hover_rpm=hover_op["rpm"],
        max_rpm=max_op["rpm"],
        hover_motor_c=hover_motor,
        hover_esc_c=hover_esc,
        full_motor_c=full_motor,
        full_esc_c=full_esc,
        full_time_to_fail_s=t_fail,
        ambient_c=ambient_c,
        warnings=tuple(warnings),
    )


def _accuracy_note(cfg: DroneConfig) -> str:
    measured = (cfg.propeller.ct, cfg.propeller.cp, cfg.esc.loss_k)
    if all(v is not None for v in measured):
        return "ct, cp and esc loss_k given (bench-calibrated?): hover power ~+-5-10 %"
    return "estimated prop / ESC coefficients: hover power +-15-20 %"


def format_report(
    cfg: DroneConfig, perf: Performance | None = None, ambient_c: float = 25.0
) -> str:
    perf = perf or analyze(cfg, ambient_c)
    lines = [f"{cfg.name}: {cfg.description}", "", "Mass breakdown"]
    parts = cfg.mass_breakdown_g()
    width = max(44, *(len(name) for name, _ in parts))
    for name, grams in parts:
        lines.append(f"  {name:<{width}} {grams:7.1f} g")
    lines.append(f"  {'TOTAL':<{width}} {perf.mass_kg * 1000:7.1f} g")
    g_per_n = 1000 / G
    grams = perf.mass_kg * 1000
    if math.isfinite(perf.full_time_to_fail_s):
        full_note = f"fails after ~{perf.full_time_to_fail_s:.0f} s"
    else:
        full_note = f"settles at motor {perf.full_motor_c:.0f} C, ESC {perf.full_esc_c:.0f} C"
    lines += [
        "",
        f"Performance (steady state, sea level, {perf.ambient_c:.0f} C)",
        f"  max thrust per motor      {perf.max_thrust_per_motor_n * g_per_n:7.0f} g"
        f"   ({perf.max_rpm:,.0f} rpm)",
        f"  thrust-to-weight          {perf.thrust_to_weight:7.2f}",
        f"  hover throttle            {perf.hover_throttle * 100:7.0f} %"
        f"   ({perf.hover_rpm:,.0f} rpm)",
        f"  hover current / power     {perf.hover_current_a:7.1f} A  / {perf.hover_power_w:.0f} W"
        f"   ({grams / max(perf.hover_power_w, 1e-6):.1f} g/W)",
        f"    partial-throttle loss   {perf.hover_esc_loss_w:7.1f} W   (ESC switching + ripple)",
        f"  avionics + compute power  {perf.avionics_power_w:7.1f} W"
        f"   ({perf.avionics_share * 100:.0f} % of hover power)",
        f"  full-throttle current     {perf.max_current_a:7.0f} A"
        f"   ({perf.max_motor_current_a:.1f} A per motor)",
        f"  hover flight time         {perf.flight_time_min:7.1f} min   (until {perf.flight_end})",
        "",
        "Temperatures",
        f"  long hover                motor {perf.hover_motor_c:.0f} C,"
        f" ESC {perf.hover_esc_c:.0f} C, pack {perf.end_pack_temp_c:.0f} C at landing",
        f"  sustained full throttle   {full_note}",
        *(
            []
            if cfg.motor.max_current_a is not None
            else [
                f"  (motor rating estimated at {cfg.motor.rated_current_a:.1f} A from its mass and"
                " resistance:",
                "   set motor.max_current_a from the datasheet for real temperatures)",
            ]
        ),
        "",
        f"  Model accuracy: {_accuracy_note(cfg)}",
        "  (details: docs/propulsion-validation.md)",
    ]
    if perf.warnings:
        lines += ["", "Warnings"] + [f"  ! {w}" for w in perf.warnings]
    return "\n".join(lines)
