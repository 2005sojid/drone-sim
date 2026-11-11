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
LOITER    the sticks set the speed over the ground (full stick = fc.loiter_speed_mps), the
          throttle stick climbs and descends as in ALT_HOLD. Let go and the drone brakes
          and holds its position, against the wind too, like ArduPilot's Loiter, PX4's
          Position mode, a DJI or a Tello. Needs GPS or optical flow; with flow the held
          position drifts as the flow's dead reckoning does.
GUIDED    a companion computer sends velocity setpoints (like PX4 OFFBOARD or ArduPilot
          GUIDED). If they stop arriving for 0.5 s the drone holds still.
ACRO      the sticks set rotation rates (Betaflight "Actual" rates, its defaults: 70 deg/s
          at centre, 670 deg/s at full stick), nothing levels the drone, the throttle stick
          commands the motors directly (as Betaflight: hover is wherever it is for this drone
          and this battery charge). Airmode: once the throttle has been above 25 % the
          drone keeps control at zero throttle too. Needs only the gyro.

Gains are derived from the airframe (motor time constant), so any reasonable profile flies
without hand tuning. A real flight controller would need tuning; the derived values are a
sane starting point for that too.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from drone_sim.config import DroneConfig, G
from drone_sim.fastmath import clamp, clip, cross3
from drone_sim.fc.mixer import Mixer
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.propulsion import RotorModel
from drone_sim.physics.world import ROTOR_DRAG, DroneState

THROTTLE_DEADBAND = 0.10  # around centre stick in ALT_HOLD


SPOOL_IDLE_DEBOUNCE_S = 0.4  # ground idle this long before the next takeoff spools up again
# Hover thrust learning, as ArduPilot's MOT_HOVER_LEARN (AP_MotorsMulticopter): a 10 s time
# constant, only in a level hover (|vz| < 0.6 m/s, roll and pitch within 5 deg) under
# automatic throttle. Kept across a reset, as its "learn and save".
HOVER_LEARN_TC_S = 10.0


class FlightMode(StrEnum):
    ANGLE = "ANGLE"
    ALT_HOLD = "ALT_HOLD"
    GUIDED = "GUIDED"
    ACRO = "ACRO"
    LOITER = "LOITER"


PILOT_MODES = (FlightMode.ANGLE, FlightMode.ALT_HOLD, FlightMode.LOITER, FlightMode.ACRO)
# Modes with the climb-rate loop (the throttle stick, or the computer, sets a climb rate).
CLIMB_RATE_MODES = (FlightMode.ALT_HOLD, FlightMode.LOITER, FlightMode.GUIDED)
# LOITER: the stick inside this is "let go" (a gamepad's stick never rests at exactly 0).
LOITER_DEADBAND = 0.05
LOITER_POS_KP = 1.0  # 1/s: position error -> speed, ArduPilot's PSC_POSXY_P
LOITER_LEASH_M = 0.5  # the spot runs at most this far ahead of the drone (a wall, a gust)
# Modes whose throttle stick sets the motors' power directly (no climb-rate loop).
DIRECT_THROTTLE_MODES = (FlightMode.ANGLE, FlightMode.ACRO)
AIRMODE_START = 0.25  # Betaflight airmode_start_throttle_percent
RATE_LIMIT_DPS = 1998.0  # Betaflight's cap on a rate setpoint
GUIDED_TIMEOUT_S = 0.5
TIP_OVER = "tipping over on touchdown"
# ArduPilot's crash check (ArduCopter/crash_check.cpp): in a self-levelling mode, leaning
# over 15 deg and over 30 deg away from the commanded attitude for 2 s, while accelerating
# under 3 m/s^2 and slower than 10 m/s, is a drone stuck or tumbling: disarm.
CRASH_CHECK_S = 2.0
CRASH_ANGLE_ERROR_DEG = 30.0
CRASH_LEAN_MIN_DEG = 15.0
CRASH_ACCEL_MAX = 3.0
CRASH_SPEED_MAX = 10.0
CRASH_ACCEL_FILTER_HZ = 1.0
CRASHED = "crash check: 30 deg off the commanded attitude for 2 s"
V_STILL = 0.1  # m/s: below this the landing detector calls the drone "not moving vertically"


@dataclass
class VelocitySetpoint:
    """Velocity command from a companion computer, world frame (x, y horizontal, z up)."""

    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0  # rad/s, positive = counter-clockwise seen from above
    time: float = 0.0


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


def actual_rate(stick: float, center_dps: float, max_dps: float, expo: float) -> float:
    """Betaflight "Actual" rates (applyActualRates in its rc.c): deg/s for a stick -1..1."""
    a = abs(stick)
    e = a * (stick**5 * expo + stick * (1.0 - expo))
    return stick * center_dps + max(0.0, max_dps - center_dps) * e


@dataclass(frozen=True)
class ModelError:
    """How far the flight controller's idea of the drone is off, as fractions: +0.2 = it
    thinks the drone is 20 % heavier (or stiffer to turn, or its props 20 % stronger) than
    it is. A real one is never exact: a heavier battery, a bent prop, a guessed inertia."""

    mass: float = 0.0
    inertia: float = 0.0
    thrust: float = 0.0

    @classmethod
    def random(cls, size: float, seed: int) -> ModelError:
        """Each error drawn uniformly in [-size, size]."""
        rng = np.random.default_rng(seed + 57)
        m, i, t = rng.uniform(-size, size, 3)
        return cls(float(m), float(i), float(t))

    def __post_init__(self) -> None:
        if min(self.mass, self.inertia, self.thrust) <= -0.9:
            raise ValueError("a model error must stay above -90 %")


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
    vel_kp: float
    vel_ki: float
    max_rate: float  # rad/s, roll/pitch rate limit in self-levelling modes

    @classmethod
    def derive(cls, cfg: DroneConfig) -> Gains:
        tau = cfg.motor.time_constant
        rate_kp = 0.35 / tau  # damping ratio ~0.85 against the motor lag
        omega_n = math.sqrt(rate_kp / tau)
        angle_kp = rate_kp / 2.5
        vel_kp = min(1.8, angle_kp / 3.0)  # velocity loop well below the attitude loop
        gains = cls(
            rate_kp=rate_kp,
            rate_ki=rate_kp * 0.1 * omega_n,
            yaw_kp=rate_kp * 0.6,
            yaw_ki=rate_kp * 0.6 * 0.05 * omega_n,
            angle_kp=angle_kp,
            vz_kp=4.0,
            vz_ki=2.0,
            z_kp=1.5,
            vel_kp=vel_kp,
            vel_ki=vel_kp * 0.4,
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
    def __init__(
        self,
        cfg: DroneConfig,
        airframe: Airframe | None = None,
        model_error: ModelError | None = None,
    ) -> None:
        self.cfg = cfg
        self.limits = cfg.fc
        # The FC's internal model of the drone: the profile's, which the physics also uses,
        # unless ``model_error`` puts it off (on real hardware it is never exact).
        e = model_error or ModelError()
        self.model_error = e
        self.airframe = airframe or Airframe.from_config(cfg)
        self.rotors = RotorModel.from_config(cfg)
        if e.thrust:
            self.rotors = replace(self.rotors, kt=self.rotors.kt * (1.0 + e.thrust))
        self.mixer = Mixer(self.airframe, self.rotors, cfg.fc.idle_throttle)
        self.gains = Gains.derive(cfg)
        self.mass = self.airframe.mass * (1.0 + e.mass)
        self.inertia = self.airframe.inertia * (1.0 + e.inertia)
        # Learned: real hover thrust / the model's. An exact model has nothing to learn, so
        # it learns only when the model is off (old results stay as they were).
        self.learn_hover = model_error is not None
        self.hover_scale = 1.0
        self.messages: deque[tuple[float, str]] = deque(maxlen=8)
        s = cfg.sensors
        has_altitude = s.baro or s.rangefinder_max_m > 0
        self.available_modes: tuple[FlightMode, ...] = (FlightMode.ANGLE,)
        if has_altitude:
            self.available_modes += (FlightMode.ALT_HOLD,)
            if s.velocity_source != "none":
                self.available_modes += (FlightMode.LOITER, FlightMode.GUIDED)
        self.available_modes += (FlightMode.ACRO,)  # the gyro is enough
        self.mode = FlightMode.ALT_HOLD if has_altitude else FlightMode.ANGLE
        self.reset()

    # ---- state -------------------------------------------------------------------------
    def brownout(self, now: float) -> None:
        """The supply dipped: the board resets and boots disarmed, as a real one does."""
        self.reset()
        self._now = now
        self.rebooting_until = now + self.limits.reboot_s
        self.disarm_reason = "brownout reset"
        self.say("BROWNOUT: flight controller reset, motors stopped")

    def supply_low(self, now: float) -> None:
        """Still below the brownout level: the board stays in reset, and its boot time
        counts from when the supply comes back."""
        self.rebooting_until = max(self.rebooting_until, now + self.limits.reboot_s)

    def reset(self) -> None:
        self.rebooting_until = 0.0
        self.spool_start: float | None = None
        self.idle_since: float | None = None
        self.armed = False
        self.landed = True
        self.auto: str | None = None  # "takeoff" | "land" | None
        self.rate_i = np.zeros(3)
        self.vz_i = 0.0
        self.z_target = 0.0
        self.home_z = 0.0
        self.collective = 0.0
        self.vz_setpoint = 0.0
        self.vel_i = np.zeros(2)
        self.guided_sp = VelocitySetpoint()
        self._guided_timed_out = False
        self.loiter_v = np.zeros(2)  # LOITER: the speed setpoint, following the sticks
        self.loiter_pos: np.ndarray | None = None  # LOITER: the spot it flies to / holds
        self._landed_timer = 0.0
        self._descend_t = 0.0
        self.ground_contact = False
        self.airmode = False  # on once the throttle has been raised (see AIRMODE_START)
        self._quiet_t = 0.0  # ACRO: how long the throttle has been down and the drone still
        self._crash_t = 0.0  # how long the crash check's conditions have held
        self._accel_f = np.zeros(3)  # filtered acceleration vector, m/s^2
        self._prev_v: np.ndarray | None = None
        self.disarm_reason = ""
        self._disarm_timer = 0.0
        self._now = 0.0
        self.telemetry: dict = {}

    def say(self, text: str) -> None:
        self.messages.append((self._now, text))

    @property
    def hover_mass(self) -> float:
        """The mass as far as thrust goes: the model's, times what hovering has taught."""
        return self.mass * self.hover_scale

    @property
    def weight(self) -> float:
        return self.hover_mass * G

    # ---- pilot commands ----------------------------------------------------------------
    def arm(self, state: DroneState, sticks: Sticks) -> bool:
        if self.armed:
            return True
        if state.crashed:
            self.say("cannot arm: crashed (press R to reset)")
            return False
        if state.time < self.rebooting_until:
            self.say("cannot arm: flight controller is rebooting")
            return False
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, state.rotation[2, 2]))))
        if tilt > 30:
            self.say("cannot arm: not level")
            return False
        if self.mode in DIRECT_THROTTLE_MODES and sticks.throttle > 0.1:
            self.say("cannot arm: throttle not low")
            return False
        self.armed = True
        self.airmode = False
        self._quiet_t = 0.0
        self._crash_t = 0.0
        self._prev_v = None
        self._accel_f = np.zeros(3)
        self.spool_start = None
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
            self.disarm_reason = reason
        self.armed = False
        self.auto = None
        self.landed = True

    def set_mode(self, mode: FlightMode, state: DroneState) -> None:
        if mode is self.mode:
            return
        if mode not in self.available_modes:
            need = (
                "a barometer or rangefinder"
                if mode is FlightMode.ALT_HOLD
                else "an altitude sensor and GPS or optical flow"
            )
            self.say(f"no {mode.value}: needs {need}")
            return
        # The velocity integrator holds the wind (and, in GUIDED, the drag at the speed it
        # flies; LOITER feeds that forward instead). Between the two it carries over, the
        # drag moved in or out of it, so neither the wind estimate is lost nor the drag
        # counted twice.
        drag_i = ROTOR_DRAG * G * np.asarray(state.velocity[:2], float) / self.gains.vel_ki
        if mode is FlightMode.GUIDED:
            if self.mode is FlightMode.LOITER:
                self.vel_i = self.vel_i + drag_i
            else:
                self.vel_i[:] = 0.0
            self.guided_sp = VelocitySetpoint(time=state.time)
            self._guided_timed_out = False
        if mode is FlightMode.LOITER:
            # Start from the speed it is flying at and brake from there, as ArduPilot's
            # Loiter does.
            self.loiter_v = np.array(state.velocity[:2], float)
            self.loiter_pos = None
            if self.mode is FlightMode.GUIDED:
                self.vel_i = self.vel_i - drag_i
            else:
                self.vel_i[:] = 0.0
        if mode in CLIMB_RATE_MODES:
            self.z_target = state.position[2]
            if self.mode not in CLIMB_RATE_MODES and self.gains.vz_ki:
                # Bumpless transfer from ANGLE: choose the integrator so that the first
                # command (setpoint 0, so error = -vz) gives the thrust we have now.
                # Between ALT_HOLD, LOITER and GUIDED the loop is the same: keep it.
                tilt = max(state.rotation[2, 2], 0.6)
                accel = self.collective * tilt / self.hover_mass - G
                err = -float(state.velocity[2])
                self.vz_i = (accel - self.gains.vz_kp * err) / self.gains.vz_ki
        if mode in DIRECT_THROTTLE_MODES:
            self.auto = None
        self._prev_v = None  # the crash check's acceleration starts afresh in a new mode
        self._accel_f = np.zeros(3)
        self._crash_t = 0.0
        if mode is FlightMode.ACRO and self.armed and not self.landed:
            # Already flying: the throttle was up a moment ago in whatever mode, which is
            # when Betaflight's airmode latches. Without it a zero-throttle switch would
            # drop the drone with no attitude control.
            self.airmode = True
        self.mode = mode
        self.say(f"mode {mode.value}")

    def set_velocity(self, sp: VelocitySetpoint) -> None:
        """Companion-computer command; only acted on in GUIDED mode."""
        self.guided_sp = sp
        if self._guided_timed_out:
            self._guided_timed_out = False
            self.say("guided setpoints resumed")

    def takeoff(self, state: DroneState, sticks: Sticks, altitude: float | None = None) -> None:
        if FlightMode.ALT_HOLD not in self.available_modes:
            self.say("no auto takeoff without an altitude sensor: fly in ANGLE")
            return
        if self.mode not in (FlightMode.ALT_HOLD, FlightMode.LOITER):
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
        if FlightMode.ALT_HOLD not in self.available_modes:
            self.say("no auto landing without an altitude sensor")
            return
        if self.mode not in (FlightMode.ALT_HOLD, FlightMode.LOITER):
            self.set_mode(FlightMode.ALT_HOLD, state)
        self.auto = "land"
        self.say("landing")

    # ---- control loop ------------------------------------------------------------------
    def update(self, state: DroneState, sticks: Sticks, dt: float) -> np.ndarray:
        """One control step. Returns ESC throttles (one per motor)."""
        self._now = state.time
        sticks = sticks.clamped()
        if state.crashed and self.armed:
            self.disarm(f"crash ({state.crash_reason})")
        n = self.airframe.motor_count
        if not self.armed:
            self.collective = 0.0
            self.telemetry = {"collective": 0.0}
            return np.zeros(n)

        voltage = state.battery_voltage
        _, f_max = self.mixer.thrust_limits(voltage)
        max_collective = n * f_max

        roll_sp, pitch_sp, yaw_rate_sp = self._stick_attitude(sticks)
        rates = None
        raised = self.mode in DIRECT_THROTTLE_MODES and sticks.throttle > AIRMODE_START
        if raised and not self.airmode:  # Betaflight latches it in every mode, once armed
            self.airmode = True
            if self.mode is FlightMode.ACRO:
                self.say("airmode on")
        if self.mode is FlightMode.ACRO:
            collective, spool = self._acro_throttle(state, sticks, voltage, dt)
            rates = self._stick_rates(sticks)
        elif self.mode is FlightMode.ANGLE:
            collective, spool = self._angle_throttle(state, sticks, max_collective, dt)
        elif self.mode is FlightMode.ALT_HOLD:
            collective, spool = self._alt_hold(state, sticks, max_collective, dt)
        elif self.mode is FlightMode.LOITER and self._flow_blind(state):
            # Optical flow is scaled by the rangefinder's height: above its reach the
            # speed is a guess, and ArduPilot drops out of Loiter too.
            self.set_mode(FlightMode.ALT_HOLD, state)
            self.say("LOITER: no flow above the rangefinder's range, ALT_HOLD")
            collective, spool = self._alt_hold(state, sticks, max_collective, dt)
        elif self.mode is FlightMode.LOITER:
            collective, spool = self._alt_hold(state, sticks, max_collective, dt)
            roll_sp, pitch_sp = self._loiter(state, sticks, dt, flying=not spool)
        else:
            sp = self._guided_setpoint(state)
            collective, spool = self._vertical(state, sp.vz, max_collective, dt, guided=True)
            roll_sp, pitch_sp = self._velocity_to_tilt(
                state, sp, dt, active=not (spool or self.ground_contact)
            )
            if self.ground_contact:
                roll_sp = pitch_sp = 0.0
            yaw_rate_sp = sp.yaw_rate
        if not self.armed:  # auto-disarm happened inside
            return np.zeros(n)
        if rates is None and self._crash_check(state, roll_sp, pitch_sp, dt):
            return np.zeros(n)

        self.collective = collective
        if spool:
            # On the ground at idle: no attitude control, so nothing winds up or tips over.
            self.rate_i[:] = 0.0
            # Back to ground idle for good (ArduPilot debounces this by 0.4 s): the next
            # takeoff spools up again. A brief throttle chop in the air does not count.
            if self.idle_since is None:
                self.idle_since = state.time
            if state.time - self.idle_since >= SPOOL_IDLE_DEBOUNCE_S:
                self.spool_start = None
            self.telemetry = {"collective": 0.0, "spool": True}
            return np.full(n, self.limits.idle_throttle)

        self.idle_since = None
        if self.spool_start is None:
            self.spool_start = state.time
        ramp = self.cfg.fc.spool_up_s
        spooling = ramp > 0 and state.time - self.spool_start < ramp
        if rates is not None:  # ACRO: the sticks are the rate setpoint, nothing levels
            torque, rate_sp = self._rate_loop(state, rates, dt, integrate=not spooling)
        else:
            torque, rate_sp = self._attitude(
                state,
                roll_sp,
                pitch_sp,
                yaw_rate_sp,
                dt,
                integrate=collective > 0.4 * self.weight and not spooling,
            )
        throttle, info = self.mixer.mix(collective, torque, voltage)
        if spooling:
            idle = self.limits.idle_throttle
            cap = idle + (1.0 - idle) * (state.time - self.spool_start) / ramp
            throttle = np.minimum(throttle, cap)
        self.telemetry = {
            "collective": collective / max_collective,
            "rate_sp": rate_sp,
            "rp_scale": info["rp_scale"],
            "yaw_scale": info["yaw_scale"],
            "spool": False,
            "vz_setpoint": None if self.mode in DIRECT_THROTTLE_MODES else self.vz_setpoint,
            "tilt_sp": None if rates is not None else (roll_sp, pitch_sp),
        }
        return throttle

    def _crash_check(self, state, roll_sp, pitch_sp, dt) -> bool:
        """ArduPilot's crash check (see CRASH_CHECK_S). True when it disarmed."""
        v = np.asarray(state.velocity, float)
        if self._prev_v is not None and dt > 0:
            # As ArduPilot: low-pass (1 Hz) the acceleration vector, then take its length,
            # so the estimate's noise averages out instead of adding up.
            k = dt / (dt + 1.0 / (2 * math.pi * CRASH_ACCEL_FILTER_HZ))
            self._accel_f += ((v - self._prev_v) / dt - self._accel_f) * k
        self._prev_v = v.copy()
        rot = state.rotation
        lean = math.degrees(math.acos(max(-1.0, min(1.0, rot[2, 2]))))
        yaw = state.euler[2]
        cr, sr, cp, sp = (
            math.cos(roll_sp),
            math.sin(roll_sp),
            math.cos(pitch_sp),
            math.sin(pitch_sp),
        )
        cy, sy = math.cos(yaw), math.sin(yaw)
        z_sp = np.array([cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp])
        error = math.degrees(math.acos(max(-1.0, min(1.0, float(rot[:, 2] @ z_sp)))))
        if (
            self.landed
            or float(np.linalg.norm(self._accel_f)) >= CRASH_ACCEL_MAX
            or lean <= CRASH_LEAN_MIN_DEG
            or error <= CRASH_ANGLE_ERROR_DEG
            or float(np.linalg.norm(v)) >= CRASH_SPEED_MAX
        ):
            self._crash_t = 0.0
            return False
        self._crash_t += dt
        if self._crash_t < CRASH_CHECK_S:
            return False
        self._crash_t = 0.0
        self.disarm(CRASHED)
        return True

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

    def motor_command(self, stick: float) -> float:
        """ACRO throttle: Betaflight's defaults (thr_mid 50, thr_expo 0) are a straight
        line from idle at the bottom to full power at the top."""
        idle = self.limits.idle_throttle
        return idle + (1.0 - idle) * stick

    def hover_stick(self, voltage: float) -> float:
        """Where the throttle stick hovers this drone in ACRO, at this battery voltage."""
        f = self.weight * self.mixer.share  # each motor's share of the weight
        u = float(np.max(self.rotors.throttle_for_thrust(f, voltage)))
        idle = self.limits.idle_throttle
        return min(max((u - idle) / (1.0 - idle), 0.0), 1.0)

    def _acro_throttle(self, state, sticks, voltage, dt):
        """The same power to every motor; the mixer then adds the torques. No angle boost."""
        # "Landed" (for a switch to ALT_HOLD, the HUD, the flight timer): throttle down
        # and the drone still for half a second. A falling drone is never still that long,
        # and any throttle off the bottom means flying, as in ANGLE.
        low = sticks.throttle < 0.05
        quiet = abs(state.velocity[2]) < 0.15 and np.linalg.norm(state.angular_velocity) < 0.5
        self._quiet_t = self._quiet_t + dt if low and quiet else 0.0
        if not low or not quiet:
            self.landed = False
        elif self._quiet_t > 0.5:
            self.landed = True
        if not self.airmode and low:
            return 0.0, True  # on the ground at idle, the same as ANGLE
        u = self.motor_command(sticks.throttle)
        omega = self.rotors.steady_omega(np.full(self.airframe.motor_count, u), voltage)
        return float(np.sum(self.rotors.thrust(omega))), False

    def _stick_rates(self, sticks: Sticks) -> np.ndarray:
        """Body rates (rad/s) from the sticks: roll right, pitch nose down, yaw right."""
        lim = self.limits
        out = []
        for stick, (center, top, expo) in zip(
            (sticks.roll, sticks.pitch, -sticks.yaw), lim.acro_rates, strict=True
        ):
            dps = clamp(actual_rate(stick, center, top, expo), -RATE_LIMIT_DPS, RATE_LIMIT_DPS)
            out.append(math.radians(dps))
        return np.array(out)

    def _alt_hold(self, state, sticks, max_collective, dt):
        lim, g = self.limits, self.gains
        z, _vz = state.position[2], state.velocity[2]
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
            vz_sp = clamp(float(g.z_kp * (self.z_target - z)), -lim.max_descent_mps, climb_cap)
            if self.auto == "takeoff" and abs(self.z_target - z) < 0.15:
                self.auto = None
                self.say("takeoff complete, holding altitude")

        return self._vertical(state, vz_sp, max_collective, dt)

    def _vertical(self, state, vz_sp, max_collective, dt, guided: bool = False):
        """Climb-rate loop shared by ALT_HOLD and GUIDED, with the landing detector."""
        g = self.gains
        z, vz = state.position[2], state.velocity[2]
        if self.landed:
            if vz_sp > 0.2 or self.auto == "takeoff":
                self.landed = False
                self.vz_i = 0.0
            else:
                self.vz_i = 0.0
                self.z_target = z
                return 0.0, True

        err = vz_sp - vz
        self.vz_i = clamp(float(self.vz_i + err * dt), -4.0 / g.vz_ki, 4.0 / g.vz_ki)
        accel = g.vz_kp * err + g.vz_ki * self.vz_i
        tilt = max(state.rotation[2, 2], 0.6)
        collective = clamp(float(self.hover_mass * (G + accel) / tilt), 0.0, max_collective)

        # Landing detector (like PX4's / ArduPilot's). "Blocked": a clear descent has been
        # commanded for a while, but we are not moving and the thrust is already below
        # hover, so the ground is carrying us. The commanded descent must be well above
        # the "not moving" threshold, or a drone that simply tracks a slow descent in the
        # air would look blocked. "Idle": we barely need any thrust to stay put. With a
        # rangefinder, nothing counts above 1 m (PX4 does the same). The timer leaks
        # instead of resetting, so bounces and sensor noise do not restart it.
        need = self.hover_mass * (G + accel)
        self._descend_t = self._descend_t + dt if vz_sp < -2 * V_STILL else 0.0
        near_ground = not (self.cfg.sensors.rangefinder_max_m > 0 and state.altitude > 1.0)
        still = abs(vz) < V_STILL
        blocked = self._descend_t > 0.5 and still and need < 0.9 * self.weight
        idle = vz_sp <= 0.0 and still and need < 0.6 * self.weight
        if near_ground and (blocked or idle):
            self._landed_timer += dt
        else:
            self._landed_timer = max(0.0, self._landed_timer - 2 * dt)
        # "Ground contact" stage: stop fighting for position (that tips a skidding drone
        # over in wind), level out and let the thrust down so the legs settle.
        self.ground_contact = self._landed_timer > 0.15 and vz_sp < 0.1
        if self.ground_contact:
            # Throttle down fast (ArduPilot: "land complete maybe" -> spool down). A drone
            # light on its legs pivots over them, and its tilted thrust then pushes it over.
            k = max(0.25, 0.8 - 2.0 * (self._landed_timer - 0.15))
            collective = min(collective, k * self.weight)
            self.vz_i = min(self.vz_i, 0.0)
            if state.rotation[2, 2] < math.cos(math.radians(35)):
                self.landed = True
                self.ground_contact = False
                self._landed_timer = 0.0
                self.auto = None
                self.disarm(TIP_OVER)
                return 0.0, True
        if self._landed_timer > 0.7:
            self.landed = True
            self.ground_contact = False
            self._landed_timer = 0.0
            if self.auto == "land" or guided:
                self.auto = None
                self.disarm("landed")
            return 0.0, True
        self.vz_setpoint = vz_sp
        if self.learn_hover and not self.ground_contact:
            self._learn_hover(state, vz_sp, collective, dt)
        return collective, False

    def _learn_hover(self, state, vz_sp, collective, dt) -> None:
        roll, pitch = state.euler[:2]
        level = max(abs(roll), abs(pitch)) < math.radians(5)
        if abs(vz_sp) < 0.2 and abs(state.velocity[2]) < 0.6 and level and collective > 0:
            seen = collective * state.rotation[2, 2] / (self.mass * G)
            a = dt / (dt + HOVER_LEARN_TC_S)
            self.hover_scale = clamp(self.hover_scale + a * (seen - self.hover_scale), 0.5, 2.0)

    def _stick_attitude(self, sticks: Sticks) -> tuple[float, float, float]:
        lim = self.limits
        max_angle = math.radians(lim.max_angle_deg)
        return (
            sticks.roll * max_angle,
            sticks.pitch * max_angle,
            -sticks.yaw * math.radians(lim.max_yaw_rate_dps),
        )

    def _flow_blind(self, state) -> bool:
        s = self.cfg.sensors
        return s.velocity_source == "flow" and state.altitude > s.rangefinder_max_m

    def _loiter(self, state, sticks: Sticks, dt: float, flying: bool):
        """LOITER: sticks -> a speed over the ground; let go -> brake and hold the spot.

        As ArduPilot's Loiter: the sticks move a target spot at a speed that follows them
        at most ``loiter_accel_mps2`` (its LOIT_BRK_ACCEL is 2.5 m/s^2), so letting go is
        a firm stop, not a jolt. The drone flies that speed (with the acceleration as a
        feed-forward) plus a pull towards the spot, so it stops where the spot stops
        instead of overshooting and coming back. The spot stays within a leash of the
        drone: a wall or a gust does not wind it up. Positions are the estimate's: with
        optical flow the held spot drifts with the flow's dead reckoning, as on a real
        drone."""
        lim = self.limits
        here = np.array(state.position[:2], float)
        if not flying or self.ground_contact:
            # On the ground: nothing to hold yet, nothing winds up.
            self.loiter_v = np.zeros(2)
            self.loiter_pos = None
            return 0.0, 0.0
        if self.loiter_pos is None:
            self.loiter_pos = here
        yaw = state.euler[2]
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        right = np.array([math.sin(yaw), -math.cos(yaw)])
        if max(abs(sticks.roll), abs(sticks.pitch)) > LOITER_DEADBAND:
            want = lim.loiter_speed_mps * (sticks.pitch * fwd + sticks.roll * right)
            n = float(np.linalg.norm(want))
            if n > lim.loiter_speed_mps:  # a diagonal is no faster than straight
                want *= lim.loiter_speed_mps / n
        else:
            want = np.zeros(2)
        step = want - self.loiter_v
        n = float(np.linalg.norm(step))
        dv = lim.loiter_accel_mps2 * dt
        if n > dv:
            step *= dv / n
        self.loiter_v = self.loiter_v + step
        self.loiter_pos = self.loiter_pos + self.loiter_v * dt
        err = self.loiter_pos - here
        n = float(np.linalg.norm(err))
        leashed = n > LOITER_LEASH_M
        if leashed:
            err *= LOITER_LEASH_M / n
            self.loiter_pos = here + err
            # Something holds the drone back (a wall, a branch, a gust it cannot beat): as
            # ArduPilot's position controller does at its limit, the speed it asks for
            # runs no further ahead of the speed it makes, and the integrator stops
            # learning, or the drone would lurch off when freed.
            u = err / LOITER_LEASH_M
            ahead = float(self.loiter_v @ u) - max(float(state.velocity[:2] @ u), 0.0)
            if ahead > 0:
                self.loiter_v = self.loiter_v - ahead * u
        v_sp = self.loiter_v + LOITER_POS_KP * err
        accel_ff = step / dt if dt > 0 else np.zeros(2)
        # The rotor drag of this speed, from the FC's model of the drone (as its gains):
        # left to the integrator, the drag it learned at speed would still push after a
        # stop, and the drone would overshoot and creep back.
        accel_ff = accel_ff + ROTOR_DRAG * G * self.loiter_v
        sp = VelocitySetpoint(float(v_sp[0]), float(v_sp[1]), time=state.time)
        return self._velocity_to_tilt(state, sp, dt, active=not leashed, accel_ff=accel_ff)

    def _guided_setpoint(self, state) -> VelocitySetpoint:
        sp = self.guided_sp
        if state.time - sp.time > GUIDED_TIMEOUT_S:
            # Companion computer silent: stop and hold altitude (PX4 / ArduPilot failsafe
            # behaviour), instead of drifting on a zero climb rate.
            if not self._guided_timed_out:
                self._guided_timed_out = True
                self.z_target = state.position[2]
                self.say("guided: no setpoints, holding position")
            lim = self.limits
            vz = self.gains.z_kp * (self.z_target - state.position[2])
            vz = clamp(float(vz), -lim.max_descent_mps, lim.max_climb_mps)
            return VelocitySetpoint(vz=vz, time=state.time)
        return sp

    def _velocity_to_tilt(
        self, state, sp: VelocitySetpoint, dt: float, active: bool, accel_ff=None
    ):
        """Horizontal velocity loop: velocity error -> acceleration -> tilt angles."""
        g = self.gains
        max_tilt = math.radians(self.limits.max_angle_deg)
        err = np.array([sp.vx, sp.vy]) - state.velocity[:2]
        if active:  # the integrator learns the wind; capped at ~0.35 g
            self.vel_i = clip(self.vel_i + err * dt, -3.5 / g.vel_ki, 3.5 / g.vel_ki)
        accel = g.vel_kp * err + g.vel_ki * self.vel_i
        if accel_ff is not None:
            accel = accel + accel_ff
        a_max = G * math.tan(max_tilt)
        norm = float(np.linalg.norm(accel))
        if norm > a_max:
            accel *= a_max / norm
        yaw = state.euler[2]
        a_fwd = math.cos(yaw) * accel[0] + math.sin(yaw) * accel[1]
        a_left = -math.sin(yaw) * accel[0] + math.cos(yaw) * accel[1]
        pitch_sp = math.atan2(a_fwd, G)  # nose down accelerates forward (FLU)
        roll_sp = math.atan2(-a_left, G)  # right side down accelerates right (-y)
        return roll_sp, pitch_sp

    def _attitude(self, state, roll_sp, pitch_sp, yaw_rate_sp, dt, integrate: bool):
        g = self.gains
        q = state.quaternion
        q_sp = quat_from_euler(roll_sp, pitch_sp, state.euler[2])
        q_err = quat_mul(quat_conj(q), q_sp)
        if q_err[0] < 0:
            q_err = -q_err
        rate_sp = g.angle_kp * 2.0 * q_err[1:]
        rate_sp[:2] = clip(rate_sp[:2], -g.max_rate, g.max_rate)
        rate_sp[2] += yaw_rate_sp
        return self._rate_loop(state, rate_sp, dt, integrate)

    def _rate_loop(self, state, rate_sp, dt, integrate: bool):
        g = self.gains
        omega = state.angular_velocity
        err = rate_sp - omega
        if integrate:
            self.rate_i = clip(self.rate_i + err * dt, -0.3, 0.3)
        kp = np.array([g.rate_kp, g.rate_kp, g.yaw_kp])
        ki = np.array([g.rate_ki, g.rate_ki, g.yaw_ki])
        alpha = kp * err + ki * self.rate_i
        torque = self.inertia * alpha + cross3(omega, self.inertia * omega)
        return torque, rate_sp
