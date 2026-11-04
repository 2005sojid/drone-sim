"""Built-in flight controller: the brain that keeps the drone in the air.

It is a classic cascade, the same structure as Betaflight, PX4 and ArduPilot:

    sticks --> desired angle --> desired rotation rate --> torque --.
                                                                    +--> mixer --> motors
    throttle --> desired climb rate --> desired thrust -------------'

Modes
-----
ANGLE     the sticks set the tilt angle, the throttle stick sets thrust directly
          (centre stick = hover thrust). The drone levels itself when you let go, but
          you manage height yourself, like in ArduPilot's Stabilize mode.
ALT_HOLD  like ANGLE, but the throttle stick sets climb/descent speed and the drone
          holds its height when the stick is centred. Easiest mode for a beginner.

Gains are derived from the airframe (motor time constant), so any reasonable profile flies
without hand tuning. A real flight controller would need tuning; the derived values are a
sane starting point for that too.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from drone_sim.config import DroneConfig, G
from drone_sim.fc.mixer import Mixer
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.propulsion import RotorModel
from drone_sim.physics.world import DroneState

THROTTLE_DEADBAND = 0.10  # around centre stick in ALT_HOLD


class FlightMode(StrEnum):
    ANGLE = "ANGLE"
    ALT_HOLD = "ALT_HOLD"


@dataclass
class Sticks:
    """Pilot input, normalised like an RC transmitter.

    roll, pitch, yaw: -1..1 (right / forward / right is positive);
    throttle: 0..1 (0.5 = centre).
    """

    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    throttle: float = 0.0

    def clamped(self) -> Sticks:
        c = lambda v: max(-1.0, min(1.0, float(v)))  # noqa: E731
        return Sticks(c(self.roll), c(self.pitch), c(self.yaw), max(0.0, min(1.0, self.throttle)))


@dataclass
class Gains:
    rate_kp: float
    rate_ki: float
    yaw_kp: float
    yaw_ki: float
    angle_kp: float
    vz_kp: float
    vz_ki: float
    z_kp: float
    max_rate: float  # rad/s, roll/pitch rate limit in self-levelling modes

    @classmethod
    def derive(cls, cfg: DroneConfig) -> Gains:
        tau = cfg.motor.time_constant
        rate_kp = 0.35 / tau  # damping ratio ~0.85 against the motor lag
        omega_n = math.sqrt(rate_kp / tau)
        gains = cls(
            rate_kp=rate_kp,
            rate_ki=rate_kp * 0.1 * omega_n,
            yaw_kp=rate_kp * 0.6,
            yaw_ki=rate_kp * 0.6 * 0.05 * omega_n,
            angle_kp=rate_kp / 2.5,
            vz_kp=4.0,
            vz_ki=2.0,
            z_kp=1.5,
            max_rate=math.radians(360.0),
        )
        for key, value in cfg.fc.gains.items():
            if not hasattr(gains, key):
                raise ValueError(f"unknown gain '{key}' in profile fc.gains")
            setattr(gains, key, float(value))
        return gains


# ---- quaternion helpers (w, x, y, z) ---------------------------------------------------


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ZYX convention, matches physics.world.quat_to_euler."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


class FlightController:
    def __init__(self, cfg: DroneConfig, airframe: Airframe | None = None) -> None:
        self.cfg = cfg
        self.limits = cfg.fc
        # The FC's internal model of the drone. Here it is the exact physics model; on real
        # hardware it would come from the profile + tuning, which is close but not exact.
        self.airframe = airframe or Airframe.from_config(cfg)
        self.rotors = RotorModel.from_config(cfg)
        self.mixer = Mixer(self.airframe, self.rotors, cfg.fc.idle_throttle)
        self.gains = Gains.derive(cfg)
        self.mass = self.airframe.mass
        self.inertia = self.airframe.inertia
        self.messages: deque[tuple[float, str]] = deque(maxlen=8)
        self.mode = FlightMode.ALT_HOLD
        self.reset()

    # ---- state -------------------------------------------------------------------------
    def reset(self) -> None:
        self.armed = False
        self.landed = True
        self.auto: str | None = None  # "takeoff" | "land" | None
        self.rate_i = np.zeros(3)
        self.vz_i = 0.0
        self.z_target = 0.0
        self.home_z = 0.0
        self.collective = 0.0
        self.vz_setpoint = 0.0
        self._landed_timer = 0.0
        self._disarm_timer = 0.0
        self._now = 0.0
        self.telemetry: dict = {}

    def say(self, text: str) -> None:
        self.messages.append((self._now, text))

    @property
    def weight(self) -> float:
        return self.mass * G

    # ---- pilot commands ----------------------------------------------------------------
    def arm(self, state: DroneState, sticks: Sticks) -> bool:
        if self.armed:
            return True
        if state.crashed:
            self.say("cannot arm: crashed (press R to reset)")
            return False
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, state.rotation[2, 2]))))
        if tilt > 30:
            self.say("cannot arm: not level")
            return False
        if self.mode is FlightMode.ANGLE and sticks.throttle > 0.1:
            self.say("cannot arm: throttle not low")
            return False
        self.armed = True
        self.landed = True
        self.auto = None
        self.home_z = state.position[2]
        self.z_target = state.position[2]
        self.rate_i[:] = 0.0
        self.vz_i = 0.0
        self.say("ARMED")
        return True

    def disarm(self, reason: str = "") -> None:
        if self.armed:
            self.say("DISARMED" + (f": {reason}" if reason else ""))
        self.armed = False
        self.auto = None
        self.landed = True

    def set_mode(self, mode: FlightMode, state: DroneState) -> None:
        if mode is self.mode:
            return
        if mode is FlightMode.ALT_HOLD:
            self.z_target = state.position[2]
            # Bumpless transfer: start the climb-rate integrator at the current thrust.
            tilt = max(state.rotation[2, 2], 0.5)
            accel = self.collective * tilt / self.mass - G
            self.vz_i = accel / self.gains.vz_ki if self.gains.vz_ki else 0.0
        if mode is FlightMode.ANGLE:
            self.auto = None
        self.mode = mode
        self.say(f"mode {mode.value}")

    def takeoff(self, state: DroneState, sticks: Sticks, altitude: float | None = None) -> None:
        if self.mode is not FlightMode.ALT_HOLD:
            self.set_mode(FlightMode.ALT_HOLD, state)
        if not self.armed and not self.arm(state, sticks):
            return
        alt = self.limits.takeoff_altitude_m if altitude is None else altitude
        self.z_target = state.position[2] + alt
        self.landed = False
        self.auto = "takeoff"
        self.say(f"takeoff to {alt:.1f} m")

    def land(self, state: DroneState) -> None:
        if not self.armed:
            return
        if self.mode is not FlightMode.ALT_HOLD:
            self.set_mode(FlightMode.ALT_HOLD, state)
        self.auto = "land"
        self.say("landing")

    # ---- control loop ------------------------------------------------------------------
    def update(self, state: DroneState, sticks: Sticks, dt: float) -> np.ndarray:
        """One control step. Returns ESC throttles (4,)."""
        self._now = state.time
        sticks = sticks.clamped()
        if state.crashed and self.armed:
            self.disarm(f"crash ({state.crash_reason})")
        if not self.armed:
            self.collective = 0.0
            self.telemetry = {"collective": 0.0}
            return np.zeros(4)

        voltage = state.battery_voltage
        _, f_max = self.mixer.thrust_limits(voltage)
        max_collective = 4 * f_max

        if self.mode is FlightMode.ANGLE:
            collective, spool = self._angle_throttle(state, sticks, max_collective, dt)
        else:
            collective, spool = self._alt_hold(state, sticks, max_collective, dt)
        if not self.armed:  # auto-disarm happened inside
            return np.zeros(4)

        self.collective = collective
        if spool:
            # On the ground at idle: no attitude control, so nothing winds up or tips over.
            self.rate_i[:] = 0.0
            self.telemetry = {"collective": 0.0, "spool": True}
            return np.full(4, self.limits.idle_throttle)

        torque, rate_sp = self._attitude(
            state, sticks, dt, integrate=collective > 0.4 * self.weight
        )
        throttle, info = self.mixer.mix(collective, torque, voltage)
        self.telemetry = {
            "collective": collective / max_collective,
            "rate_sp": rate_sp,
            "rp_scale": info["rp_scale"],
            "yaw_scale": info["yaw_scale"],
            "spool": False,
            "vz_setpoint": self.vz_setpoint if self.mode is FlightMode.ALT_HOLD else None,
        }
        return throttle

    def _angle_throttle(self, state, sticks, max_collective, dt):
        # Throttle curve like ArduPilot's Stabilize: centre stick = hover thrust, so the
        # same stick feel works for any drone. Plus "angle boost": more thrust when tilted.
        hover = min(max(self.weight / max_collective, 0.05), 0.95)
        t = sticks.throttle
        frac = t / 0.5 * hover if t <= 0.5 else hover + (t - 0.5) / 0.5 * (1 - hover)
        boost = 1.0 / max(state.rotation[2, 2], 0.7)
        collective = min(frac * boost, 1.0) * max_collective
        quiet = abs(state.velocity[2]) < 0.15 and np.linalg.norm(state.angular_velocity) < 0.5
        if sticks.throttle < 0.05 and quiet:
            self._disarm_timer += dt
            self.landed = True
            if self._disarm_timer > 3.0:
                self.disarm("auto (throttle low on the ground)")
            return 0.0, True
        self._disarm_timer = 0.0
        self.landed = False
        return collective, False

    def _alt_hold(self, state, sticks, max_collective, dt):
        lim, g = self.limits, self.gains
        z, vz = state.position[2], state.velocity[2]
        s = (sticks.throttle - 0.5) * 2.0
        pilot_active = abs(s) > THROTTLE_DEADBAND
        if pilot_active and self.auto is not None:
            self.say(f"{self.auto} cancelled by pilot")
            self.auto = None

        if pilot_active:
            k = (abs(s) - THROTTLE_DEADBAND) / (1 - THROTTLE_DEADBAND)
            vz_sp = k * (lim.max_climb_mps if s > 0 else -lim.max_descent_mps)
            self.z_target = z
        elif self.auto == "land":
            slow = state.altitude < 1.0
            vz_sp = -lim.land_speed_mps * (0.6 if slow else 1.0)
            self.z_target = z
        else:
            climb_cap = lim.max_climb_mps * (0.8 if self.auto == "takeoff" else 1.0)
            vz_sp = float(np.clip(g.z_kp * (self.z_target - z), -lim.max_descent_mps, climb_cap))
            if self.auto == "takeoff" and abs(self.z_target - z) < 0.15:
                self.auto = None
                self.say("takeoff complete, holding altitude")

        if self.landed:
            if vz_sp > 0.2 or self.auto == "takeoff":
                self.landed = False
                self.vz_i = 0.0
            else:
                self.vz_i = 0.0
                self.z_target = z
                return 0.0, True

        err = vz_sp - vz
        self.vz_i = float(np.clip(self.vz_i + err * dt, -4.0 / g.vz_ki, 4.0 / g.vz_ki))
        accel = g.vz_kp * err + g.vz_ki * self.vz_i
        tilt = max(state.rotation[2, 2], 0.6)
        collective = float(np.clip(self.mass * (G + accel) / tilt, 0.0, max_collective))

        # Landing detector (like ArduPilot's): we ask to go down but are not moving, so the
        # ground is in the way; or we barely need any thrust to stay put.
        blocked = vz_sp < -0.1 and abs(vz) < 0.08 and collective < 0.95 * self.weight
        idle = vz_sp <= 0.0 and abs(vz) < 0.15 and collective < 0.6 * self.weight
        if blocked or idle:
            self._landed_timer += dt
            if self._landed_timer > 0.7:
                self.landed = True
                self._landed_timer = 0.0
                if self.auto == "land":
                    self.auto = None
                    self.disarm("landed")
                return 0.0, True
        else:
            self._landed_timer = 0.0
        self.vz_setpoint = vz_sp
        return collective, False

    def _attitude(self, state, sticks, dt, integrate: bool):
        lim, g = self.limits, self.gains
        max_angle = math.radians(lim.max_angle_deg)
        roll_sp = sticks.roll * max_angle
        pitch_sp = sticks.pitch * max_angle
        yaw_rate_sp = -sticks.yaw * math.radians(lim.max_yaw_rate_dps)

        q = state.quaternion
        q_sp = quat_from_euler(roll_sp, pitch_sp, state.euler[2])
        q_err = quat_mul(quat_conj(q), q_sp)
        if q_err[0] < 0:
            q_err = -q_err
        rate_sp = g.angle_kp * 2.0 * q_err[1:]
        rate_sp[:2] = np.clip(rate_sp[:2], -g.max_rate, g.max_rate)
        rate_sp[2] += yaw_rate_sp

        omega = state.angular_velocity
        err = rate_sp - omega
        if integrate:
            self.rate_i = np.clip(self.rate_i + err * dt, -0.3, 0.3)
        kp = np.array([g.rate_kp, g.rate_kp, g.yaw_kp])
        ki = np.array([g.rate_ki, g.rate_ki, g.yaw_ki])
        alpha = kp * err + ki * self.rate_i
        torque = self.inertia * alpha + np.cross(omega, self.inertia * omega)
        return torque, rate_sp
