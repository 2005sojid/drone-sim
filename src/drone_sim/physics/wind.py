"""Wind: mean wind with altitude shear plus turbulent gusts.

* Mean wind follows the logarithmic boundary-layer profile used in meteorology: the speed
  you set is the speed at 10 m, and near the ground it is lower (about 70 % at 2 m over grass).
* Gusts are a first-order Gauss-Markov process per axis (a simple stand-in for the Dryden
  turbulence model): random, correlated over ``gust_timescale_s``, weaker vertically.

Direction is where the wind blows FROM, as a compass heading in this world: 0 = from +x,
90 = from -y (clockwise, like the HUD heading).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

REFERENCE_HEIGHT_M = 10.0
ROUGHNESS_M = 0.03  # short grass


@dataclass(frozen=True)
class WindConfig:
    speed_mps: float = 0.0
    direction_deg: float = 0.0
    gust_mps: float = 0.0  # 1-sigma gust strength
    gust_timescale_s: float = 2.0
    # Outdoors the wind is given at 10 m and weaker near the ground (log profile). Indoors
    # a draft (a fan, an air conditioner, an open window) is given where the drone is.
    shear: bool = True

    @property
    def calm(self) -> bool:
        return self.speed_mps == 0.0 and self.gust_mps == 0.0


def shear_factor(height: float) -> float:
    h = max(height, 0.2)
    return math.log(h / ROUGHNESS_M) / math.log(REFERENCE_HEIGHT_M / ROUGHNESS_M)


class Wind:
    def __init__(self, cfg: WindConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or WindConfig()
        self.rng = np.random.default_rng(seed)
        self.gust = np.zeros(3)
        towards = math.radians(-(self.cfg.direction_deg + 180.0))
        self._mean_dir = np.array([math.cos(towards), math.sin(towards), 0.0])

    def step(self, dt: float) -> None:
        if self.cfg.gust_mps <= 0:
            return
        tau = self.cfg.gust_timescale_s
        sigma = self.cfg.gust_mps * np.array([1.0, 1.0, 0.4])
        a = math.exp(-dt / tau)
        self.gust = a * self.gust + math.sqrt(1 - a * a) * sigma * self.rng.standard_normal(3)

    def velocity(self, height: float) -> np.ndarray:
        """Air velocity in the world frame at a height above ground (m/s)."""
        if self.cfg.calm:
            return np.zeros(3)
        k = shear_factor(height) if self.cfg.shear else 1.0
        mean = self.cfg.speed_mps * k * self._mean_dir
        return mean + self.gust * min(1.0, k + 0.3)
