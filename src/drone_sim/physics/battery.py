"""LiPo battery: open-circuit voltage curve + a Thevenin equivalent circuit + temperature.

    V = OCV(SoC) - I * R0 - V_rc,       dV_rc/dt = (I * R1 - V_rc) / tau

* ``R0`` is the pack resistance a charger reports (``internal_resistance_mohm``): the
  instant sag. ``R1`` / ``tau`` add the slower sag a pack shows under sustained load,
  which recovers when the load drops (typical LiPo equivalent-circuit values:
  R1 ~ 0.5 R0, tau ~ 20 s).
* Resistance rises near empty (below ~25 % SoC) and in the cold. Lithium cells follow an
  Arrhenius law; ~2x from 25 C to 0 C is typical of LiPo packs.
* The pack heats with I^2 R and cools to the air (better in flight). A cold pack sags more,
  warms up and then sags less, as pilots know; above ~60 C a LiPo is being damaged.
* A cold pack also gives less of its charge: ~85 % at 0 C, ~70 % at -20 C (typical LiPo
  datasheet curves), by the pack's own temperature, which self-heating raises in flight.
* Past empty the voltage collapses (over-discharge: the cells are being damaged).

The numbers are typical values, not one specific pack: replace ``internal_resistance_mohm``
with what your charger measures for the best match.
"""

from __future__ import annotations

import math

import numpy as np

from drone_sim.config import BatteryConfig
from drone_sim.fastmath import clamp

# Resting cell voltage vs state of charge. Typical curves; real cells differ by a few
# percent. Below 0: over-discharge, where the voltage collapses.
_SOC = np.array([-0.05, 0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
_OCV = {
    # LiPo RC pack (LiCoO2 pouch): flat around 3.7-3.8 V, steep below 10 %.
    "lipo": np.array(
        [2.70, 3.30, 3.50, 3.60, 3.68, 3.73, 3.77, 3.80, 3.85, 3.92, 4.00, 4.08, 4.20]
    ),
    # Li-ion 18650 / 21700 (NMC / NCA): lower and more sloped; rated down to 2.5 V.
    "liion": np.array(
        [2.60, 3.00, 3.30, 3.42, 3.53, 3.60, 3.66, 3.73, 3.80, 3.88, 3.96, 4.05, 4.20]
    ),
}
SOC_MIN = -0.05

# Under-load voltage at which a pilot should start landing, and at which the flight ends
# (the voltage is about to collapse). Li-ion cells are discharged deeper.
EMPTY_V = {"lipo": 3.5, "liion": 3.3}
CUTOFF_V = {"lipo": 3.3, "liion": 3.0}
CELL_EMPTY_V = EMPTY_V["lipo"]
CELL_CUTOFF_V = CUTOFF_V["lipo"]
CELL_FLOOR_V = 2.5  # the terminal voltage never reads lower (a collapsed pack)...
DEAD_CELL_V = 1.0  # ...until it is run past empty: then it collapses to this
R1_RATIO = 0.5  # slow (diffusion) resistance relative to R0
TAU_S = 20.0  # its time constant
ARRHENIUS_K = 2500.0  # activation energy / R, kelvin: ~2.2x resistance at 0 C vs 25 C
REF_C = 25.0
HEAT_CAPACITY = 1000.0  # J / (kg K), LiPo pouch cells
HOT_C = 60.0  # above this the pack is being damaged


def cell_ocv(soc: float, chemistry: str = "lipo") -> float:
    return float(np.interp(clamp(soc, SOC_MIN, 1.0), _SOC, _OCV[chemistry]))


def capacity_factor(temp_c: float) -> float:
    """Share of the rated capacity a pack at ``temp_c`` delivers (1 at 20 C and above)."""
    return clamp(1.0 - 0.0075 * (20.0 - temp_c), 0.6, 1.0)


def resistance_scale(soc: float, temp_c: float) -> float:
    """How much higher the resistance is than at 25 C and mid charge. Past empty it climbs
    steeply: an over-discharged cell cannot carry the current (x21 at -5 %)."""
    low = max(0.0, 0.25 - soc) / 0.25
    t = math.exp(ARRHENIUS_K * (1.0 / (temp_c + 273.15) - 1.0 / (REF_C + 273.15)))
    dead = 1.0 + 20.0 * max(0.0, -soc) / -SOC_MIN
    return (1.0 + low * low) * t * dead


class Battery:
    def __init__(self, cfg: BatteryConfig, soc: float = 1.0, ambient_c: float = REF_C) -> None:
        self.cfg = cfg
        self.soc = soc
        self.ambient_c = ambient_c
        self.temp_c = ambient_c
        self.current = 0.0  # A, smoothed: the value the voltage sag is computed from
        self.used_mah = 0.0
        self.v_rc = 0.0  # V, the slow part of the sag
        self.max_temp_c = ambient_c
        mass = cfg.mass_g / 1000.0
        self._heat_capacity = max(mass, 0.005) * HEAT_CAPACITY
        self._cooling = 0.05 + 1.5 * mass  # W/K in still air; airflow adds to it

    @property
    def r0(self) -> float:
        return self.cfg.internal_resistance_mohm / 1000.0 * resistance_scale(self.soc, self.temp_c)

    @property
    def open_circuit_voltage(self) -> float:
        return self.cfg.cells * cell_ocv(self.soc, self.cfg.chemistry)

    @property
    def empty_cell_v(self) -> float:
        return EMPTY_V[self.cfg.chemistry]

    @property
    def cutoff_cell_v(self) -> float:
        return CUTOFF_V[self.cfg.chemistry]

    @property
    def floor_cell_v(self) -> float:
        """The lowest the terminal reads: CELL_FLOOR_V down to empty, then falling to
        DEAD_CELL_V at SOC_MIN (it was 2.5 V for ever: a micro hovered on it for 3000 s)."""
        if self.soc >= 0.0:
            return CELL_FLOOR_V
        return CELL_FLOOR_V + (DEAD_CELL_V - CELL_FLOOR_V) * min(self.soc / SOC_MIN, 1.0)

    @property
    def voltage(self) -> float:
        sag = self.current * self.r0 + self.v_rc
        return max(self.open_circuit_voltage - sag, self.cfg.cells * self.floor_cell_v)

    @property
    def cell_voltage(self) -> float:
        return self.voltage / self.cfg.cells

    @property
    def remaining_fraction(self) -> float:
        return max(self.soc, 0.0)

    @property
    def c_rate(self) -> float:
        """Current in multiples of the capacity (a 1500 mAh pack at 30 A runs at 20 C)."""
        return self.current / max(self.cfg.capacity_ah, 1e-6)

    def step(
        self, current: float, dt: float, smoothing_s: float = 0.01, airspeed: float = 0.0
    ) -> None:
        current = max(current, 0.0)
        alpha = min(dt / smoothing_s, 1.0)
        self.current += (current - self.current) * alpha
        r0 = self.r0
        r1 = R1_RATIO * r0
        self.v_rc += (current * r1 - self.v_rc) * (1.0 - math.exp(-dt / TAU_S))
        # Heat: instant I^2 R0 plus what the slow branch dissipates (never more than the
        # voltage actually lost, when the collapse floor is active).
        heat = current * current * r0 + self.v_rc * self.v_rc / max(r1, 1e-9)
        floor_drop = max(self.open_circuit_voltage - self.cfg.cells * self.floor_cell_v, 0.0)
        if current * r0 + self.v_rc > floor_drop:
            heat = min(heat, current * floor_drop)
        cooling = self._cooling * (1.0 + 0.15 * airspeed)
        self.temp_c += (heat - cooling * (self.temp_c - self.ambient_c)) / self._heat_capacity * dt
        self.max_temp_c = max(self.max_temp_c, self.temp_c)
        drawn_ah = current * dt / 3600.0
        self.used_mah += drawn_ah * 1000.0
        usable_ah = self.cfg.capacity_ah * capacity_factor(self.temp_c)
        self.soc = max(self.soc - drawn_ah / usable_ah, SOC_MIN)
