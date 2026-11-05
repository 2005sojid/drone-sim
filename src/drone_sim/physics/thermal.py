"""Motor and ESC temperatures: one lumped thermal node per motor and per ESC channel.

    C dT/dt = P_heat - G(airflow) (T - T_ambient)

Heat sources (the same losses that the propulsion model charges to the battery):

* motor: copper ``I^2 R_winding`` (``R_winding`` = 75 % of the profile's resistance, the rest
  is the ESC and wiring), iron ``I0 * back-EMF`` and half of the partial-throttle ripple
  losses (``RotorModel.esc_loss``; ripple heats both the windings and the FETs);
* ESC: conduction ``I^2 R_fet`` (the other 25 %) and the other half of the ripple losses.

Cooling ``G`` is set so that a part at its rated current, at full rpm, settles a fixed
amount above ambient (motor +75 K, ESC +70 K: what a datasheet "max continuous" current
means in practice). Cooling comes from the prop wash (forced convection, ~ speed^0.6), so a
motor running slowly or a drone sitting on the ground at idle cools far worse.

These are lumped estimates for "is this combination safe": expect +-20 K, not a CFD
result. Copper resistance rising with temperature (+0.39 %/K) is not fed back into the
motor model: it changes efficiency by a few percent.

Limits: a winding's enamel and the magnets give up around 180 C (the motor burns out); an
ESC's FETs fail around 130 C. Real ESC firmware may cut power earlier (thermal protection);
the drone falls either way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from drone_sim.config import RHO_AIR, DroneConfig
from drone_sim.physics.propulsion import RotorModel

WINDING_SHARE = 0.75  # of the profile's resistance; the rest is the ESC + wiring
MOTOR_RISE_AT_RATED_K = 75.0
ESC_RISE_AT_RATED_K = 70.0
MOTOR_HEAT_CAPACITY = 500.0  # J / (kg K): copper, steel laminations, magnets, aluminium bell
ESC_TIME_CONSTANT_S = 30.0  # small FETs on a PCB heat up in tens of seconds
MOTOR_STILL_AIR = 0.15  # cooling without prop wash, fraction of the full-rpm value
ESC_STILL_AIR = 0.3  # the ESC also sheds heat into the frame and the power leads
CONVECTION_EXP = 0.6  # forced convection: heat transfer ~ air speed^0.6

MOTOR_WARN_C = (110.0, 150.0)
MOTOR_BURN_C = 180.0
ESC_WARN_C = (100.0,)
ESC_FAIL_C = 130.0


@dataclass(frozen=True)
class ThermalParams:
    motor_capacity: float  # J/K
    motor_g_full: float  # W/K at full rpm
    esc_capacity: float
    esc_g_full: float
    flow_ref: float  # m/s: prop-wash speed at full throttle (sets the cooling scale)

    @classmethod
    def from_config(cls, cfg: DroneConfig, rotor: RotorModel) -> ThermalParams:
        v_nom = cfg.battery.cells * 3.8
        omega_full = float(rotor.steady_omega(1.0, v_nom))
        back_emf = omega_full / rotor.kv_rad
        r = rotor.resistance
        i_motor = cfg.motor.rated_current_a
        motor_heat = i_motor**2 * WINDING_SHARE * r + rotor.no_load_current * back_emf
        # ESC rating from the profile, else assume it was sized with a 30 % margin.
        i_esc = cfg.esc.current_a or 1.3 * i_motor
        esc_heat = i_esc**2 * (1.0 - WINDING_SHARE) * r
        esc_g = esc_heat / ESC_RISE_AT_RATED_K
        return cls(
            motor_capacity=max(cfg.motor.mass_g / 1000.0, 0.001) * MOTOR_HEAT_CAPACITY,
            motor_g_full=motor_heat / MOTOR_RISE_AT_RATED_K,
            esc_capacity=esc_g * ESC_TIME_CONSTANT_S,
            esc_g_full=esc_g,
            flow_ref=induced_velocity(float(rotor.thrust(omega_full)), rotor.disc_area),
        )


def induced_velocity(
    thrust: np.ndarray | float, disc_area: float, rho: float = RHO_AIR
) -> np.ndarray:
    """Momentum-theory induced velocity in hover, m/s."""
    return np.sqrt(np.maximum(thrust, 0.0) / (2.0 * rho * disc_area))


class PowertrainThermal:
    """Temperatures and failures of every motor and ESC channel."""

    def __init__(self, cfg: DroneConfig, rotor: RotorModel, ambient_c: float = 25.0) -> None:
        self.rotor = rotor
        self.p = ThermalParams.from_config(cfg, rotor)
        self.ambient_c = ambient_c
        n = cfg.motor_count
        self.motor_c = np.full(n, ambient_c)
        self.esc_c = np.full(n, ambient_c)
        self.motor_dead = np.zeros(n, dtype=bool)
        self.esc_dead = np.zeros(n, dtype=bool)
        self.motor_max_c = ambient_c
        self.esc_max_c = ambient_c

    def cooling(self, thrust: np.ndarray, airspeed: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Conductance to the air (W/K) of each motor and ESC, from the prop wash."""
        p = self.p
        flow = (induced_velocity(thrust, self.rotor.disc_area) + 0.5 * airspeed) / p.flow_ref
        f = np.minimum(flow, 1.5) ** CONVECTION_EXP
        g_motor = p.motor_g_full * (MOTOR_STILL_AIR + (1.0 - MOTOR_STILL_AIR) * f)
        g_esc = p.esc_g_full * (ESC_STILL_AIR + (1.0 - ESC_STILL_AIR) * f)
        return g_motor, g_esc

    @property
    def working(self) -> np.ndarray:
        """Which motors still turn."""
        return ~(self.motor_dead | self.esc_dead)

    def heat(
        self, throttle: np.ndarray, voltage: float, omega: np.ndarray, motor_current: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Heat into each motor and each ESC channel, watts."""
        rot = self.rotor
        ripple = rot.esc_loss(throttle, voltage) * self.working
        copper = motor_current**2 * rot.resistance
        iron = rot.no_load_current * omega / rot.kv_rad
        motor = WINDING_SHARE * copper + iron + 0.5 * ripple
        esc = (1.0 - WINDING_SHARE) * copper + 0.5 * ripple
        return motor, esc

    def step(
        self,
        dt: float,
        throttle: np.ndarray,
        voltage: float,
        omega: np.ndarray,
        motor_current: np.ndarray,
        thrust: np.ndarray,
        airspeed: float = 0.0,
    ) -> list[str]:
        """Advance the temperatures; returns messages for the pilot (warnings, failures)."""
        p = self.p
        q_motor, q_esc = self.heat(throttle, voltage, omega, motor_current)
        g_motor, g_esc = self.cooling(thrust, airspeed)
        old_motor, old_esc = self.motor_c.copy(), self.esc_c.copy()
        self.motor_c = _relax(self.motor_c, q_motor, g_motor, p.motor_capacity, self.ambient_c, dt)
        self.esc_c = _relax(self.esc_c, q_esc, g_esc, p.esc_capacity, self.ambient_c, dt)
        self.motor_max_c = max(self.motor_max_c, float(self.motor_c.max()))
        self.esc_max_c = max(self.esc_max_c, float(self.esc_c.max()))

        events = []
        for i in range(len(self.motor_c)):
            for limit in MOTOR_WARN_C:
                if old_motor[i] < limit <= self.motor_c[i]:
                    events.append(f"motor {i + 1} hot: {limit:.0f} C")
            for limit in ESC_WARN_C:
                if old_esc[i] < limit <= self.esc_c[i]:
                    events.append(f"ESC {i + 1} hot: {limit:.0f} C")
            if not self.motor_dead[i] and self.motor_c[i] >= MOTOR_BURN_C:
                self.motor_dead[i] = True
                events.append(f"motor {i + 1} burned out ({MOTOR_BURN_C:.0f} C)")
            if not self.esc_dead[i] and self.esc_c[i] >= ESC_FAIL_C:
                self.esc_dead[i] = True
                events.append(f"ESC {i + 1} failed ({ESC_FAIL_C:.0f} C)")
        return events


def _relax(
    temp: np.ndarray, heat: np.ndarray, g: np.ndarray, capacity: float, ambient: float, dt: float
) -> np.ndarray:
    """Exact step of C dT/dt = Q - G (T - T_amb) with Q and G held over ``dt``."""
    steady = ambient + heat / g
    return steady + (temp - steady) * np.exp(-dt * g / capacity)


def steady_state(
    cfg: DroneConfig, rotor: RotorModel, throttle: float, voltage: float, ambient_c: float = 25.0
) -> dict[str, float]:
    """A long run at a steady throttle in still air: where the motor and ESC settle, and
    their conductances / heat capacities (for ``time_to``)."""
    th = PowertrainThermal(cfg, rotor, ambient_c)
    u = np.full(cfg.motor_count, throttle)
    omega = rotor.steady_omega(u, voltage)
    current = rotor.current(u, voltage, omega)
    q_m, q_e = th.heat(u, voltage, omega, current)
    g_m, g_e = th.cooling(rotor.thrust(omega))
    return {
        "motor_c": float(ambient_c + q_m[0] / g_m[0]),
        "esc_c": float(ambient_c + q_e[0] / g_e[0]),
        "motor_g": float(g_m[0]),
        "esc_g": float(g_e[0]),
        "motor_capacity": th.p.motor_capacity,
        "esc_capacity": th.p.esc_capacity,
    }


def time_to(temp_now: float, steady: float, limit: float, capacity: float, g: float) -> float:
    """Seconds until a node heading for ``steady`` reaches ``limit`` (inf if never)."""
    if steady <= limit or temp_now >= limit:
        return math.inf if steady <= limit else 0.0
    return capacity / g * math.log((steady - temp_now) / (steady - limit))
