"""LiPo battery: open-circuit voltage curve + internal resistance (voltage sag)."""

from __future__ import annotations

import numpy as np

from drone_sim.config import BatteryConfig
from drone_sim.fastmath import clamp

# Resting LiPo cell voltage vs state of charge. Typical curve, good enough for flight-time
# estimates; real packs differ by a few percent.
_SOC = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
_OCV = np.array([3.30, 3.50, 3.60, 3.68, 3.73, 3.77, 3.80, 3.85, 3.92, 4.00, 4.08, 4.20])

CELL_EMPTY_V = 3.5  # under-load voltage at which a pilot should land


def cell_ocv(soc: float) -> float:
    return float(np.interp(clamp(soc, 0.0, 1.0), _SOC, _OCV))


class Battery:
    def __init__(self, cfg: BatteryConfig, soc: float = 1.0) -> None:
        self.cfg = cfg
        self.soc = soc
        self.current = 0.0  # A, smoothed, the value the voltage sag is computed from
        self.used_mah = 0.0

    @property
    def open_circuit_voltage(self) -> float:
        return self.cfg.cells * cell_ocv(self.soc)

    @property
    def voltage(self) -> float:
        sag = self.current * self.cfg.internal_resistance_mohm / 1000.0
        return max(self.open_circuit_voltage - sag, self.cfg.cells * 2.5)

    @property
    def cell_voltage(self) -> float:
        return self.voltage / self.cfg.cells

    @property
    def remaining_fraction(self) -> float:
        return self.soc

    def step(self, current: float, dt: float, smoothing_s: float = 0.01) -> None:
        current = max(current, 0.0)
        alpha = min(dt / smoothing_s, 1.0)
        self.current += (current - self.current) * alpha
        drawn_ah = current * dt / 3600.0
        self.used_mah += drawn_ah * 1000.0
        self.soc = max(self.soc - drawn_ah / self.cfg.capacity_ah, 0.0)
