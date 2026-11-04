"""Performance calculator: will this combination of parts fly, and for how long?

Uses the same propulsion and battery models as the simulator, solved for steady state.
"""

from __future__ import annotations

from dataclasses import dataclass

from drone_sim.config import DroneConfig, G
from drone_sim.physics.battery import CELL_EMPTY_V, cell_ocv
from drone_sim.physics.propulsion import RotorModel

USABLE_CAPACITY = 0.8  # land with ~20 % left, as LiPos like it


@dataclass(frozen=True)
class Performance:
    mass_kg: float
    max_thrust_per_motor_n: float
    thrust_to_weight: float
    hover_throttle: float
    hover_current_a: float
    hover_power_w: float
    max_current_a: float
    avionics_power_w: float
    flight_time_min: float
    hover_rpm: float
    max_rpm: float
    warnings: tuple[str, ...]

    @property
    def avionics_share(self) -> float:
        return self.avionics_power_w / self.hover_power_w if self.hover_power_w else 0.0


def _solve_with_sag(cfg: DroneConfig, rotor: RotorModel, throttle: float, ocv: float):
    """Steady state at a throttle, iterating battery sag <-> current draw."""
    r_int = cfg.battery.internal_resistance_mohm / 1000.0
    voltage = ocv
    op = rotor.operating_point(throttle, voltage)
    for _ in range(30):
        total = 4 * op["battery_current_a"] + cfg.avionics_power_w / voltage
        voltage = max(ocv - total * r_int, 0.5 * ocv)
        op = rotor.operating_point(throttle, voltage)
    total = 4 * op["battery_current_a"] + cfg.avionics_power_w / voltage
    return op, voltage, total


def hover_throttle(cfg: DroneConfig, rotor: RotorModel, ocv: float) -> float:
    weight_per_motor = cfg.mass_kg * G / 4
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        op, _, _ = _solve_with_sag(cfg, rotor, mid, ocv)
        if op["thrust_n"] < weight_per_motor:
            lo = mid
        else:
            hi = mid
    return hi


def analyze(cfg: DroneConfig) -> Performance:
    rotor = RotorModel.from_config(cfg)
    cells = cfg.battery.cells
    full = cells * cell_ocv(1.0)
    nominal = cells * cell_ocv(0.5)

    max_op, _, max_current = _solve_with_sag(cfg, rotor, 1.0, full)
    weight = cfg.mass_kg * G
    twr = 4 * max_op["thrust_n"] / weight

    hover = hover_throttle(cfg, rotor, nominal)
    hover_op, hover_v, hover_current = _solve_with_sag(cfg, rotor, hover, nominal)
    hover_power = hover_current * hover_v
    flight_min = cfg.battery.capacity_ah * USABLE_CAPACITY / max(hover_current, 1e-6) * 60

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
            f"full-throttle current {max_current:.0f} A exceeds battery rating {imax:.0f} A"
        )
    sag_cell = (full - max_current * cfg.battery.internal_resistance_mohm / 1000) / cells
    if sag_cell < CELL_EMPTY_V:
        warnings.append(f"heavy voltage sag at full throttle ({sag_cell:.2f} V/cell)")

    return Performance(
        mass_kg=cfg.mass_kg,
        max_thrust_per_motor_n=max_op["thrust_n"],
        thrust_to_weight=twr,
        hover_throttle=hover,
        hover_current_a=hover_current,
        hover_power_w=hover_power,
        max_current_a=max_current,
        avionics_power_w=cfg.avionics_power_w,
        flight_time_min=flight_min,
        hover_rpm=hover_op["rpm"],
        max_rpm=max_op["rpm"],
        warnings=tuple(warnings),
    )


def format_report(cfg: DroneConfig, perf: Performance | None = None) -> str:
    perf = perf or analyze(cfg)
    lines = [f"{cfg.name}: {cfg.description}", "", "Mass breakdown"]
    parts = cfg.mass_breakdown_g()
    width = max(44, *(len(name) for name, _ in parts))
    for name, grams in parts:
        lines.append(f"  {name:<{width}} {grams:7.1f} g")
    lines.append(f"  {'TOTAL':<{width}} {perf.mass_kg * 1000:7.1f} g")
    g_per_n = 1000 / G
    lines += [
        "",
        "Performance (steady state, sea level)",
        f"  max thrust per motor      {perf.max_thrust_per_motor_n * g_per_n:7.0f} g"
        f"   ({perf.max_rpm:,.0f} rpm)",
        f"  thrust-to-weight          {perf.thrust_to_weight:7.2f}",
        f"  hover throttle            {perf.hover_throttle * 100:7.0f} %"
        f"   ({perf.hover_rpm:,.0f} rpm)",
        f"  hover current / power     {perf.hover_current_a:7.1f} A  / {perf.hover_power_w:.0f} W",
        f"  avionics + compute power  {perf.avionics_power_w:7.1f} W"
        f"   ({perf.avionics_share * 100:.0f} % of hover power)",
        f"  full-throttle current     {perf.max_current_a:7.0f} A",
        f"  hover flight time         {perf.flight_time_min:7.1f} min"
        f"   (using {USABLE_CAPACITY:.0%} of capacity)",
    ]
    if perf.warnings:
        lines += ["", "Warnings"] + [f"  ! {w}" for w in perf.warnings]
    return "\n".join(lines)
