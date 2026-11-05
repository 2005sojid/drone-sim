"""Motor + ESC + propeller model, calibrated on bench and wind-tunnel data.

Motor (brushless or coreless brushed), to first order a DC motor:

    back-EMF   = omega / Kv
    current    = (d * V - omega / Kv) / R          (d = ESC duty 0..1, V = battery voltage)
    torque     = (current - I0) / Kv               (Kt = 1 / Kv in SI units)

The propeller loads it with drag torque ``Q = kq * omega^2`` and produces thrust
``T = kt * omega^2`` (coefficients Ct / Cp). Motor torque = prop torque gives a quadratic
for the steady-state speed; the rotor approaches it with a first-order lag.

Two effects that a plain DC-motor model misses, both measured (docs/propulsion-validation.md):

* **ESC losses at partial throttle.** PWM switching and current ripple cost a real ESC
  (or brushed MOSFET driver) power that vanishes at 100 % duty. Without them a 5" quad's
  hover power comes out ~20-25 % too low and its flight time far too long. Modelled as
  ``P = loss_k * V^2 / R * 2 sqrt(d (1 - d))`` per motor (``esc`` section of the profile).
* **Inflow.** Air flowing through the disc (climbing, or wind from above) lowers the blade
  angle of attack: thrust and torque fall with the advance ratio ``J = V / (n D)``. Fitted to
  UIUC wind-tunnel data of 5" props: thrust is zero at ``J0 = 0.93 P/D``. Descending
  does the opposite, up to the vortex ring state, where the rotor sinks into its own wake.

The same model runs the simulator and the flight controller's thrust linearisation (the
controller uses the static part only, like PX4/ArduPilot's thrust curve).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from drone_sim.config import DEFAULT_AMBIENT_C, DroneConfig, air_density
from drone_sim.fastmath import clip

TWO_PI = 2 * math.pi

# Axial inflow model, fitted to UIUC wind-tunnel data of four 5" props (rms 7 % / 8 %):
#   x = J / J0,  Ct = Ct0 (1 - a x - (1 - a) x^2),  Cp = Cp0 (1 - b x^2)
J0_PER_PITCH_RATIO = 0.93
INFLOW_A = 0.19
INFLOW_B = 0.76


def inflow_factors(x: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Thrust and torque multipliers for normalised advance ratio ``x = J / J0``.

    ``x > 0``: climbing / air from above (measured range). ``x < 0``: descending, a mild
    extrapolation (more angle of attack, more thrust and torque), capped."""
    x = np.asarray(x, dtype=float)
    xc = np.minimum(np.maximum(x, -0.5), 1.0)
    up = xc >= 0
    kt = np.where(up, 1.0 - INFLOW_A * xc - (1.0 - INFLOW_A) * xc * xc, 1.0 - INFLOW_A * xc)
    kq = np.where(up, 1.0 - INFLOW_B * xc * xc, 1.0 + 0.5 * INFLOW_B * xc * xc)
    return np.maximum(kt, 0.0), np.maximum(kq, 0.05)


def vortex_ring_severity(descent: float, lateral: float, v_hover: float) -> float:
    """0..1: how deep the rotor is in the vortex ring state.

    It sets in when the descent rate is comparable to the induced velocity in hover
    (``v_hover``), peaking around 1x, and is blown away by horizontal speed."""
    if v_hover <= 0 or descent <= 0.2 * v_hover:
        return 0.0
    r = descent / v_hover
    shape = math.exp(-(((r - 1.0) / 0.45) ** 2))
    return shape * max(0.0, 1.0 - lateral / (0.8 * v_hover))


@dataclass(frozen=True)
class RotorModel:
    kt: float  # thrust per (rad/s)^2, N (static)
    kq: float  # drag torque per (rad/s)^2, N*m (static)
    kv_rad: float  # rad/s per volt
    resistance: float  # ohm
    no_load_current: float  # A
    time_constant: float  # s
    radius: float  # m, propeller radius
    j0: float = 0.75  # zero-thrust advance ratio
    esc_loss_k: float = 0.0  # W per V^2 at 50 % duty (see module doc)
    phase_limit_a: float | None = None  # ESC phase-current limit (ESCConfig), None = none

    @classmethod
    def from_config(cls, cfg: DroneConfig, ambient_c: float = DEFAULT_AMBIENT_C) -> RotorModel:
        """Rotor model in air at ``ambient_c`` (cold air is denser: more thrust, more torque)."""
        d = cfg.propeller.diameter
        ct = cfg.propeller.thrust_coefficient
        cp = cfg.propeller.power_coefficient
        rho = air_density(ambient_c)
        # T = Ct * rho * n^2 * D^4 and P = Cp * rho * n^3 * D^5 with n = omega / 2pi [rev/s];
        # Q = P / omega = Cp * rho * n^2 * D^5 / (2 pi).
        kt = ct * rho * d**4 / TWO_PI**2
        kq = cp * rho * d**5 / TWO_PI**3
        pitch_ratio = cfg.propeller.pitch_in / cfg.propeller.diameter_in
        return cls(
            kt=kt,
            kq=kq,
            kv_rad=cfg.motor.kv_rad,
            resistance=cfg.motor.resistance,
            no_load_current=cfg.motor.no_load_current_a,
            time_constant=cfg.motor.time_constant,
            radius=d / 2,
            j0=J0_PER_PITCH_RATIO * pitch_ratio,
            esc_loss_k=cfg.esc.loss_coefficient(cfg.motor.brushed) / cfg.motor.resistance,
            phase_limit_a=cfg.esc.phase_current_limit(cfg.motor.brushed),
        )

    @property
    def torque_to_thrust(self) -> float:
        """Yaw reaction torque per newton of thrust (m)."""
        return self.kq / self.kt

    @property
    def disc_area(self) -> float:
        return math.pi * self.radius**2

    # ---- forward model ---------------------------------------------------------------
    def steady_omega(
        self, throttle: np.ndarray | float, voltage: float, torque_factor=1.0
    ) -> np.ndarray:
        """Rotor speed (rad/s) the motor settles at for a given duty and voltage.

        ``torque_factor`` scales the prop's drag torque (inflow, see ``inflow_factors``)."""
        u = clip(np.asarray(throttle, dtype=float), 0.0, 1.0)
        kv, r = self.kv_rad, self.resistance
        a = self.kq * np.asarray(torque_factor, dtype=float)
        b = 1.0 / (kv * kv * r)
        c = -(u * voltage / r - self.no_load_current) / kv
        disc = np.maximum(b * b - 4 * a * c, 0.0)
        omega = (-b + np.sqrt(disc)) / (2 * a)
        if self.phase_limit_a is not None:
            # The ESC holds the phase current at its limit: in steady state the prop then
            # turns where its drag needs exactly that current.
            omega = np.minimum(
                omega, np.sqrt(max(self.phase_limit_a - self.no_load_current, 0.0) / (a * kv))
            )
        return np.where(c < 0, omega, 0.0)

    def thrust(self, omega: np.ndarray | float) -> np.ndarray:
        return self.kt * np.square(omega)

    def drag_torque(self, omega: np.ndarray | float) -> np.ndarray:
        return self.kq * np.square(omega)

    def advance_ratio_x(self, axial_speed: float, omega: np.ndarray) -> np.ndarray:
        """Normalised advance ratio J / J0 for air moving through the disc at
        ``axial_speed`` (m/s, + = from above, i.e. climbing)."""
        n = np.maximum(np.asarray(omega, dtype=float), 50.0) / TWO_PI
        return axial_speed / (n * 2 * self.radius) / self.j0

    def current(
        self, throttle: np.ndarray | float, voltage: float, omega: np.ndarray
    ) -> np.ndarray:
        """Motor (phase) current from the voltage equation."""
        u = clip(np.asarray(throttle, dtype=float), 0.0, 1.0)
        return np.maximum((u * voltage - omega / self.kv_rad) / self.resistance, 0.0)

    def esc_loss(self, throttle: np.ndarray | float, voltage: float) -> np.ndarray:
        """ESC switching / ripple losses per motor, watts (zero at 0 and 100 % duty)."""
        u = clip(np.asarray(throttle, dtype=float), 0.0, 1.0)
        return self.esc_loss_k * voltage * voltage * 2.0 * np.sqrt(u * (1.0 - u))

    def battery_current(
        self, throttle: np.ndarray | float, voltage: float, omega: np.ndarray
    ) -> np.ndarray:
        """Current each motor + ESC draws from the battery."""
        u = clip(np.asarray(throttle, dtype=float), 0.0, 1.0)
        motor = self.current(u, voltage, omega)
        return u * motor + self.esc_loss(u, voltage) / max(voltage, 1e-3)

    def limited_throttle(self, throttle, voltage: float, omega):
        """The duty the ESC really applies: capped where the phase current hits its limit."""
        if self.phase_limit_a is None:
            return throttle
        cap = (np.asarray(omega) / self.kv_rad + self.phase_limit_a * self.resistance) / max(
            voltage, 1e-3
        )
        return np.minimum(throttle, cap) if np.ndim(throttle) else float(min(throttle, cap))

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
        """Steady-state numbers for one motor (static air): calculator and tests."""
        omega = float(self.steady_omega(throttle, voltage))
        u = self.limited_throttle(throttle, voltage, omega)
        current = float(self.current(u, voltage, np.array(omega)))
        esc = float(self.esc_loss(u, voltage))
        battery = u * current + esc / max(voltage, 1e-3)
        return {
            "throttle": throttle,
            "omega": omega,
            "rpm": omega * 60 / TWO_PI,
            "thrust_n": float(self.thrust(omega)),
            "motor_current_a": current,
            "battery_current_a": battery,
            "esc_loss_w": esc,
            "electrical_power_w": battery * voltage,
        }


def ground_effect_factor(height: np.ndarray, rotor_radius: float) -> np.ndarray:
    """Thrust gain near the ground (Cheeseman-Bennett), capped for very low heights."""
    h = np.maximum(np.asarray(height, dtype=float), rotor_radius * 0.5)
    ratio = rotor_radius / (4.0 * h)
    return np.minimum(1.0 / (1.0 - ratio * ratio), 1.3)
