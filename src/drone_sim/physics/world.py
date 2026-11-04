"""The simulator: MuJoCo rigid-body dynamics + our propulsion, battery and aero models.

MuJoCo integrates the 6-DoF body and resolves contacts with the ground and obstacles.
Every step we compute rotor thrusts and torques ourselves and apply them as an external
wrench, because that is where all the drone-specific physics lives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from drone_sim.config import RHO_AIR, DroneConfig
from drone_sim.fastmath import clip
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.battery import Battery
from drone_sim.physics.propulsion import RotorModel, ground_effect_factor
from drone_sim.physics.scene import DRONE_BODY, build_mjcf, scene_assets
from drone_sim.physics.wind import Wind, WindConfig

CRASH_SPEED_MPS = 3.5  # hitting anything faster than this breaks props
FLIP_TIME_S = 0.5  # lying upside down this long counts as a crash


@dataclass
class DroneState:
    """Everything a pilot, a HUD or a future autopilot may want to know."""

    time: float
    position: np.ndarray  # world, m (z up)
    velocity: np.ndarray  # world, m/s
    velocity_body: np.ndarray  # body FLU, m/s
    quaternion: np.ndarray  # w, x, y, z (body -> world)
    rotation: np.ndarray  # 3x3 body -> world
    euler: np.ndarray  # roll, pitch, yaw (rad), ZYX; +pitch = nose down (FLU)
    angular_velocity: np.ndarray  # body FLU, rad/s
    altitude: float  # height above ground of the landing gear, m
    battery_voltage: float
    battery_current: float
    battery_soc: float
    battery_used_mah: float
    power_w: float
    motor_rpm: np.ndarray
    motor_thrust: np.ndarray  # N
    throttle: np.ndarray  # ESC commands actually applied
    in_contact: bool
    crashed: bool
    crash_reason: str = ""
    wind: np.ndarray = field(default_factory=lambda: np.zeros(3))  # air velocity at the drone
    extras: dict = field(default_factory=dict)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def ground_speed(self) -> float:
        return float(np.linalg.norm(self.velocity[:2]))

    @property
    def heading_deg(self) -> float:
        """Compass-like heading: 0 = +x, increasing clockwise."""
        return round(-math.degrees(self.euler[2])) % 360


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


class DroneSim:
    def __init__(
        self,
        cfg: DroneConfig,
        timestep: float = 0.002,
        wind: WindConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.dt = timestep
        self.airframe = Airframe.from_config(cfg)
        self.rotors = RotorModel.from_config(cfg)
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(cfg, timestep), scene_assets())
        self.wind = Wind(wind, seed=seed + 1)
        # Electronics draw. The Vehicle updates it from the onboard computer's actual load.
        self.avionics_power_w = cfg.avionics_power_w
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, DRONE_BODY)
        self.drone_geoms = {
            g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.body_id
        }

        hx, hy, hz = self.airframe.body_half
        # Drag areas: body box plus a share of the rotor discs (blade flapping / disc drag).
        disc = math.pi * self.rotors.radius**2 * 4
        self._cda = np.array(
            [
                1.05 * (4 * hy * hz) + 0.05 * disc,
                1.05 * (4 * hx * hz) + 0.05 * disc,
                1.10 * (4 * hx * hy) + 0.35 * disc,
            ]
        )
        # Rotor (blade-flapping) drag: horizontal force per newton of thrust per m/s.
        # 0.03 makes a hovering quad lose ~30 % of its drift speed per second, as real ones do.
        self._rotor_drag = 0.03
        self.reset()

    # ---- lifecycle ---------------------------------------------------------------------
    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.battery = Battery(self.cfg.battery)
        self.omega = np.zeros(4)
        self.throttle = np.zeros(4)
        self.thrusts = np.zeros(4)
        self.crashed = False
        self.crash_reason = ""
        self._flipped_for = 0.0
        self._prev_speed = 0.0
        self._in_contact = self._touching()
        self.wind.gust[:] = 0.0
        self._air = np.zeros(3)

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ---- physics step ------------------------------------------------------------------
    def step(self, throttle: np.ndarray) -> None:
        """Advance one timestep with ESC commands ``throttle`` (4 values, 0..1)."""
        u = np.zeros(4) if self.crashed else clip(np.asarray(throttle, float), 0.0, 1.0)
        self.throttle = u
        d, dt, rot = self.data, self.dt, self.rotors

        voltage = self.battery.voltage
        omega_ss = rot.steady_omega(u, voltage)
        alpha = 1.0 - math.exp(-dt / rot.time_constant)
        self.omega += (omega_ss - self.omega) * alpha

        R = d.xmat[self.body_id].reshape(3, 3)
        pos = d.xpos[self.body_id]

        # Height of each rotor above the ground plane, for ground effect.
        motors_body = np.column_stack([self.airframe.motor_xy, np.zeros(4)])
        rotor_z = pos[2] + motors_body @ R[2, :]
        thrust = rot.thrust(self.omega) * ground_effect_factor(rotor_z, rot.radius)
        self.thrusts = thrust
        q_drag = rot.drag_torque(self.omega)

        motor_current = rot.current(u, voltage, self.omega)
        battery_current = float(np.sum(u * motor_current))
        battery_current += self.avionics_power_w / max(voltage, 1e-3)
        self.battery.step(battery_current, dt)

        # Body-frame wrench.
        x, y = self.airframe.motor_xy[:, 0], self.airframe.motor_xy[:, 1]
        total = float(np.sum(thrust))
        torque_b = np.array(
            [
                np.sum(y * thrust),
                np.sum(-x * thrust),
                np.sum(-self.airframe.spin_dirs * q_drag),
            ]
        )
        vel_w = self._linear_velocity_world()
        # Drag depends on airspeed, not ground speed: in wind a hovering drone feels drag.
        self.wind.step(dt)
        self._air = self.wind.velocity(pos[2] - self.airframe.rest_height)
        v_b = R.T @ (vel_w - self._air)
        drag_b = -0.5 * RHO_AIR * self._cda * v_b * np.abs(v_b)
        drag_b[:2] -= self._rotor_drag * total * v_b[:2]
        force_b = np.array([0.0, 0.0, total]) + drag_b

        d.xfrc_applied[self.body_id, :3] = R @ force_b
        d.xfrc_applied[self.body_id, 3:] = R @ torque_b

        self._prev_speed = float(np.linalg.norm(vel_w))
        mujoco.mj_step(self.model, d)
        self._check_crash()

    # ---- helpers -----------------------------------------------------------------------
    def _linear_velocity_world(self) -> np.ndarray:
        res = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.body_id, res, 0
        )
        return res[3:].copy()

    def _angular_velocity_body(self) -> np.ndarray:
        res = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.body_id, res, 1
        )
        return res[:3].copy()

    def _touching(self) -> bool:
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in self.drone_geoms) != (c.geom2 in self.drone_geoms):
                return True
        return False

    def _check_crash(self) -> None:
        touching = self._touching()
        if self.crashed:
            self._in_contact = touching
            return
        if touching and not self._in_contact and self._prev_speed > CRASH_SPEED_MPS:
            self._crash(f"impact at {self._prev_speed:.1f} m/s")
        R = self.data.xmat[self.body_id].reshape(3, 3)
        if touching and R[2, 2] < 0.0:
            self._flipped_for += self.dt
            if self._flipped_for > FLIP_TIME_S:
                self._crash("flipped over")
        else:
            self._flipped_for = 0.0
        self._in_contact = touching

    def _crash(self, reason: str) -> None:
        self.crashed = True
        self.crash_reason = reason

    # ---- state -------------------------------------------------------------------------
    def state(self) -> DroneState:
        d = self.data
        q = d.xquat[self.body_id].copy()
        R = d.xmat[self.body_id].reshape(3, 3).copy()
        pos = d.xpos[self.body_id].copy()
        vel = self._linear_velocity_world()
        v = self.battery.voltage
        return DroneState(
            time=self.time,
            position=pos,
            velocity=vel,
            velocity_body=R.T @ vel,
            quaternion=q,
            rotation=R,
            euler=quat_to_euler(q),
            angular_velocity=self._angular_velocity_body(),
            altitude=float(pos[2] - self.airframe.rest_height),
            battery_voltage=v,
            battery_current=self.battery.current,
            battery_soc=self.battery.soc,
            battery_used_mah=self.battery.used_mah,
            power_w=v * self.battery.current,
            motor_rpm=self.omega * 60 / (2 * math.pi),
            motor_thrust=self.thrusts.copy(),
            throttle=self.throttle.copy(),
            in_contact=self._in_contact,
            crashed=self.crashed,
            crash_reason=self.crash_reason,
            wind=self._air.copy(),
        )
