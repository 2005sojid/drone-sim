"""Motor + propeller model.

A brushless (or coreless brushed) motor behaves, to first order, like a DC motor:

    back-EMF   = omega / Kv
    current    = (u * V - omega / Kv) / R          (u = ESC throttle 0..1, V = battery voltage)
    torque     = (current - I0) / Kv               (Kt = 1 / Kv in SI units)

The propeller loads it with drag torque ``Q = kq * omega^2`` and produces thrust
``T = kt * omega^2`` (standard static coefficients Ct / Cp). Setting motor torque equal to
prop torque gives a quadratic for the steady-state speed. The rotor then approaches that
speed with a first-order lag (``time_constant``), which is what limits how fast a real
quad can react.

The same model is used by the simulator (to make the drone fly) and by the built-in flight
controller (to turn "I want X newtons" into a throttle value, like thrust linearisation in
PX4/ArduPilot).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from drone_sim.config import RHO_AIR, DroneConfig
from drone_sim.fastmath import clip

TWO_PI = 2 * math.pi


@dataclass(frozen=True)
class RotorModel:
    kt: float  # thrust per (rad/s)^2, N
    kq: float  # drag torque per (rad/s)^2, N*m
    kv_rad: float  # rad/s per volt
    resistance: float  # ohm
    no_load_current: float  # A
    time_constant: float  # s
    radius: float  # m, propeller radius

    @classmethod
    def from_config(cls, cfg: DroneConfig) -> RotorModel:
        d = cfg.propeller.diameter
        ct = cfg.propeller.thrust_coefficient
        cp = cfg.propeller.power_coefficient
        # T = Ct * rho * n^2 * D^4 and P = Cp * rho * n^3 * D^5 with n = omega / 2pi [rev/s];
        # Q = P / omega = Cp * rho * n^2 * D^5 / (2 pi).
        kt = ct * RHO_AIR * d**4 / TWO_PI**2
        kq = cp * RHO_AIR * d**5 / TWO_PI**3
        return cls(
            kt=kt,
            kq=kq,
            kv_rad=cfg.motor.kv_rad,
            resistance=cfg.motor.resistance,
            no_load_current=cfg.motor.no_load_current_a,
            time_constant=cfg.motor.time_constant,
            radius=d / 2,
        )

    @property
    def torque_to_thrust(self) -> float:
        """Yaw reaction torque per newton of thrust (m)."""
        return self.kq / self.kt

    # ---- forward model ---------------------------------------------------------------
    def steady_omega(self, throttle: np.ndarray | float, voltage: float) -> np.ndarray:
        """Rotor speed (rad/s) the motor settles at for a given throttle and voltage."""
        u = clip(np.asarray(throttle, dtype=float), 0.0, 1.0)
        kv, r = self.kv_rad, self.resistance
        a = self.kq
        b = 1.0 / (kv * kv * r)
        c = -(u * voltage / r - self.no_load_current) / kv
        disc = np.maximum(b * b - 4 * a * c, 0.0)
        omega = (-b + np.sqrt(disc)) / (2 * a)
        return np.where(c < 0, omega, 0.0)

    def thrust(self, omega: np.ndarray | float) -> np.ndarray:
        return self.kt * np.square(omega)

    def drag_torque(self, omega: np.ndarray | float) -> np.ndarray:
        return self.kq * np.square(omega)

    def current(
        self, throttle: np.ndarray | float, voltage: float, omega: np.ndarray
    ) -> np.ndarray:
        """Motor (phase) current. Battery current is roughly ``throttle * motor current``."""
        u = clip(np.asarray(throttle, dtype=float), 0.0, 1.0)
        return np.maximum((u * voltage - omega / self.kv_rad) / self.resistance, 0.0)

    def max_thrust(self, voltage: float) -> float:
        return float(self.thrust(self.steady_omega(1.0, voltage)))

    # ---- inverse model (used by the flight controller) -------------------------------
    def throttle_for_thrust(self, thrust: np.ndarray | float, voltage: float) -> np.ndarray:
        """Steady-state throttle that produces ``thrust`` newtons at ``voltage``."""
        f = np.maximum(np.asarray(thrust, dtype=float), 0.0)
        omega = np.sqrt(f / self.kt)
        current = self.drag_torque(omega) * self.kv_rad + self.no_load_current
        u = (current * self.resistance + omega / self.kv_rad) / max(voltage, 1e-3)
        return clip(np.where(f > 0, u, 0.0), 0.0, 1.0)

    def operating_point(self, throttle: float, voltage: float) -> dict[str, float]:
        """Steady-state numbers for one motor: handy for the calculator and for tests."""
        omega = float(self.steady_omega(throttle, voltage))
        current = float(self.current(throttle, voltage, np.array(omega)))
        return {
            "throttle": throttle,
            "omega": omega,
            "rpm": omega * 60 / TWO_PI,
            "thrust_n": float(self.thrust(omega)),
            "motor_current_a": current,
            "battery_current_a": throttle * current,
            "electrical_power_w": throttle * current * voltage,
        }


def ground_effect_factor(height: np.ndarray, rotor_radius: float) -> np.ndarray:
    """Thrust gain near the ground (Cheeseman-Bennett), capped for very low heights."""
    h = np.maximum(np.asarray(height, dtype=float), rotor_radius * 0.5)
    ratio = rotor_radius / (4.0 * h)
    return np.minimum(1.0 / (1.0 - ratio * ratio), 1.3)
