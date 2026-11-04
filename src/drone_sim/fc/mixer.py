"""Mixer: turns "total thrust + three torques" into four motor thrusts, then throttles.

When the request is impossible (a motor would need more than 100 % or less than idle),
priorities are the same as in PX4/Betaflight: keep roll/pitch first, then collective
thrust, and give yaw only what headroom is left. That is why a quad stays level even when
you slam the throttle.
"""

from __future__ import annotations

import numpy as np

from drone_sim.fastmath import clip
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.propulsion import RotorModel


class Mixer:
    def __init__(self, airframe: Airframe, rotors: RotorModel, idle_throttle: float) -> None:
        self.rotors = rotors
        self.idle_throttle = idle_throttle
        self.allocation = airframe.allocation_matrix(rotors.torque_to_thrust)
        self.inverse = np.linalg.inv(self.allocation)

    def thrust_limits(self, voltage: float) -> tuple[float, float]:
        f_min = float(self.rotors.thrust(self.rotors.steady_omega(self.idle_throttle, voltage)))
        return f_min, self.rotors.max_thrust(voltage)

    def mix(self, collective: float, torque: np.ndarray, voltage: float) -> tuple[np.ndarray, dict]:
        """Returns ESC throttles (4,) and a dict describing saturation."""
        f_min, f_max = self.thrust_limits(voltage)
        inv = self.inverse
        d_rp = inv @ np.array([0.0, torque[0], torque[1], 0.0])
        d_yaw = inv @ np.array([0.0, 0.0, 0.0, torque[2]])

        span_avail = f_max - f_min
        span = float(d_rp.max() - d_rp.min())
        rp_scale = 1.0
        if span > span_avail:
            rp_scale = span_avail / span
            d_rp = d_rp * rp_scale

        base = collective / 4.0
        lo = f_min - float(d_rp.min())
        hi = f_max - float(d_rp.max())
        base_clamped = min(max(base, lo), hi)
        f = base_clamped + d_rp

        yaw_scale = 1.0
        for fi, dy in zip(f, d_yaw, strict=True):
            if dy > 1e-12:
                yaw_scale = min(yaw_scale, (f_max - fi) / dy)
            elif dy < -1e-12:
                yaw_scale = min(yaw_scale, (f_min - fi) / dy)
        yaw_scale = max(yaw_scale, 0.0)
        f = clip(f + yaw_scale * d_yaw, f_min, f_max)

        throttle = self.rotors.throttle_for_thrust(f, voltage)
        throttle = clip(throttle, self.idle_throttle, 1.0)
        info = {
            "thrusts": f,
            "rp_scale": rp_scale,
            "yaw_scale": yaw_scale,
            "collective_clipped": abs(base_clamped - base) > 1e-9,
            "f_max": f_max,
        }
        return throttle, info
