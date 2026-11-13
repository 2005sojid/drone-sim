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

from drone_sim.config import DroneConfig, air_density
from drone_sim.fastmath import clip
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.arm import ArmDriver
from drone_sim.physics.battery import Battery
from drone_sim.physics.propulsion import (
    RotorModel,
    ground_effect_factor,
    inflow_factors,
    vortex_ring_severity,
)
from drone_sim.physics.scene import DRONE_BODY, build_mjcf, scene_assets
from drone_sim.physics.thermal import PowertrainThermal, induced_velocity
from drone_sim.physics.wind import Wind, WindConfig

CRASH_SPEED_MPS = 3.5  # hitting anything faster than this breaks props
FLIP_TIME_S = 0.5  # lying upside down this long counts as a crash
VRS_THRUST_LOSS = 0.3  # mean thrust lost deep in the vortex ring state
VRS_FLUCTUATION = 0.15  # and how much it flickers, per rotor (1 sigma)
VRS_NOISE_TAU_S = 0.15
BATTERY_WARN_C = (60.0, 75.0)
BROWNOUT = "flight controller brownout reset"
# Rotor (blade-flapping) drag: horizontal force per newton of thrust per m/s. 0.03 makes a
# hovering quad lose ~30 % of its drift speed per second, as real ones do.
ROTOR_DRAG = 0.03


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
    battery_temp_c: float = 25.0
    motor_temp_c: np.ndarray = field(default_factory=lambda: np.full(4, 25.0))
    esc_temp_c: np.ndarray = field(default_factory=lambda: np.full(4, 25.0))
    motor_ok: np.ndarray = field(default_factory=lambda: np.ones(4, dtype=bool))
    extras: dict = field(default_factory=dict)
    # What a downward rangefinder would see: distance from the body origin along the body's
    # -z axis to the first surface (floor, table, dock), sampled at RANGE_HZ; nan if none
    # within RANGE_MAX_M. Times the tilt cosine it is the height of that surface below.
    range_down: float = float("nan")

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


def _stowed_balance(model: mujoco.MjModel, cfg: DroneConfig) -> tuple[float, float, float]:
    """Where the frame's own centre of mass must sit (body frame) for the whole drone's to
    be at the body origin with the arm stowed."""
    data = mujoco.MjData(model)
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, DRONE_BODY)
    ArmDriver(model, data, cfg.arm)  # (its reset puts the arm stowed)
    mujoco.mj_forward(model, data)
    rot = data.xmat[b].reshape(3, 3)
    moment = np.zeros(3)
    for body in range(model.nbody):
        if body != b and model.body_rootid[body] == b:
            moment += model.body_mass[body] * (rot.T @ (data.xipos[body] - data.xpos[b]))
    com = -moment / model.body_mass[b]
    return float(com[0]), float(com[1]), float(com[2])


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


SURFACE_RAY_S = 0.02
RANGE_HZ = 50.0  # VL53L1X: 20 ms timing budget at its fastest [DS]
RANGE_MAX_M = 12.0
FURNITURE_MIN_M = 0.03
_DOWN = np.array([0.0, 0.0, -1.0])
_RAY_GROUPS = np.array([1, 1, 0, 1, 1, 1], np.uint8)  # not group 2: a world's drawn meshes


class DroneSim:
    def __init__(
        self,
        cfg: DroneConfig,
        timestep: float = 0.002,
        wind: WindConfig | None = None,
        seed: int = 0,
        ambient_c: float = 25.0,
        scene=None,
    ) -> None:
        """``scene``: a ``physics.room.SceneParts`` (a room with a dock...); None: the
        training field."""
        self.cfg = cfg
        self.dt = timestep
        self.scene = scene
        self.ambient_c = ambient_c
        self.rho = air_density(ambient_c)
        self.seed = seed
        self.airframe = Airframe.from_config(cfg)
        self.n = self.airframe.motor_count
        self.rotors = RotorModel.from_config(cfg, ambient_c)

        def compile_scene(com=(0.0, 0.0, 0.0)) -> mujoco.MjModel:
            if scene is None:
                return mujoco.MjModel.from_xml_string(
                    build_mjcf(cfg, timestep, drone_com=com), scene_assets()
                )
            xml = build_mjcf(
                cfg,
                timestep,
                spawn_xy=scene.spawn_xy,
                scenery=scene.scenery_xml,
                ground_texture=scene.ground_texture,
                ground_repeat=scene.ground_repeat,
                sun_dir=scene.sun_dir,
                sun_diffuse=scene.sun_diffuse,
                ambient=scene.ambient,
                assets_xml=scene.assets_xml,
                spawn_z=scene.spawn_z,
                spawn_yaw_deg=scene.spawn_yaw_deg,
                headlight=scene.headlight,
                sky=scene.sky,
                fill=scene.fill,
                drone_com=com,
            )
            return mujoco.MjModel.from_xml_string(xml, scene_assets() | scene.assets)

        self.model = compile_scene()
        if cfg.arm is not None:
            # A builder balances a drone with an arm on one side (the battery slides the
            # other way): the centre of mass is under the rotors' centre with the arm
            # stowed. Moved out, the arm moves it, and the controller has to hold that.
            # (In the XML, compiled again: MuJoCo's collision tree lives in that frame.)
            self.model = compile_scene(_stowed_balance(self.model, cfg))
        self.wind_cfg = wind
        # Induced velocity in hover: the scale of the vortex ring state.
        self._v_hover = float(
            induced_velocity(cfg.mass_kg * 9.81 / self.n, math.pi * self.rotors.radius**2, self.rho)
        )
        # Electronics draw. The Vehicle updates it from the onboard computer's actual load.
        self.avionics_power_w = cfg.avionics_power_w
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, DRONE_BODY)
        m = self.model
        # The frame's own geoms (legs, body, props), and the drone with its arm: an arm
        # hitting something fast is a crash too, but only the frame on something is "on
        # the ground" to the estimator (a claw on a box is not a landing).
        self.frame_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.body_id}
        self.drone_geoms = {
            g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == self.body_id
        }
        self.arm = ArmDriver(m, self.data, cfg.arm) if cfg.arm is not None else None
        geom = mujoco.mjtObj.mjOBJ_GEOM  # prop geom -> its motor
        self.prop_geoms = {
            mujoco.mj_name2id(self.model, geom, f"prop{i}"): i for i in range(self.n)
        }
        self.prop_guards = cfg.frame.prop_guards
        # Spinning: 5 % of the hover speed. Ground idle is 9-18 % of it on the shipped
        # profiles, and a prop at idle on the ground strikes it too.
        self._spin_omega = 0.05 * math.sqrt(cfg.mass_kg * 9.81 / self.n / self.rotors.kt)

        hx, hy, hz = self.airframe.body_half
        # Drag areas: body box plus a share of the rotor discs (blade flapping / disc drag).
        disc = math.pi * self.rotors.radius**2 * self.n
        self._cda = np.array(
            [
                1.05 * (4 * hy * hz) + 0.05 * disc,
                1.05 * (4 * hx * hz) + 0.05 * disc,
                1.10 * (4 * hx * hy) + 0.35 * disc,
            ]
        )
        self._rotor_drag = ROTOR_DRAG
        self.reset()

    # ---- lifecycle ---------------------------------------------------------------------
    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        if self.arm is not None:
            self.arm.reset()
        mujoco.mj_forward(self.model, self.data)
        self.battery = Battery(self.cfg.battery, ambient_c=self.ambient_c)
        self.thermal = PowertrainThermal(self.cfg, self.rotors, self.ambient_c)
        self.events: list[tuple[float, str]] = []  # failures and warnings for the pilot
        n = self.n
        self._vrs_noise = np.zeros(n)
        self.vrs = 0.0
        self.omega = np.zeros(n)
        self.motor_current = np.zeros(n)
        self.throttle = np.zeros(n)
        self.thrusts = np.zeros(n)
        self.crashed = False
        self.crash_reason = ""
        self.brownouts = 0  # flight-controller resets from a sagging supply
        self._supply_ok = True
        self._esc_cmd = np.zeros(n)
        self._esc_next = 0.0
        self._flipped_for = 0.0
        self._surface = np.zeros(self.n)  # top of what is under each rotor (furniture)
        self._surface_next = 0.0
        self._range = float("nan")  # the downward rangefinder's last sample
        self._range_next = 0.0
        self._prev_speed = 0.0
        self._in_contact = self._touching(self.drone_geoms)
        self._frame_contact = self._touching(self.frame_geoms)
        # Random processes restart from the seed: a reset run repeats a fresh one exactly.
        self.wind = Wind(self.wind_cfg, seed=self.seed + 1)
        self._rng = np.random.default_rng(self.seed + 7)  # vortex-ring buffeting
        self._air = np.zeros(3)

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ---- physics step ------------------------------------------------------------------
    def step(self, throttle: np.ndarray) -> None:
        """Advance one timestep with ESC commands ``throttle`` (one per motor, 0..1)."""
        u = np.zeros(self.n) if self.crashed else clip(np.asarray(throttle, float), 0.0, 1.0)
        hz = self.cfg.esc.update_hz
        if hz:
            # The ESC acts on the last pulse it received: a 50 Hz servo signal holds each
            # command for 20 ms, a lag the attitude loop has to live with.
            if self.time + 1e-9 >= self._esc_next:
                self._esc_cmd = u
                self._esc_next = max(self._esc_next + 1.0 / hz, self.time)
            u = self._esc_cmd
        u = u * self.thermal.working  # a burned motor or a dead ESC does nothing
        self.throttle = u
        d, dt, rot = self.data, self.dt, self.rotors
        # ESC startup / ramp-up: the duty is held where the phase current stays at the
        # limit until the back-EMF of the spinning motor catches up.
        u = rot.limited_throttle(u, self.battery.voltage, self.omega)

        R = d.xmat[self.body_id].reshape(3, 3)
        pos = d.xpos[self.body_id]
        vel_w = self._linear_velocity_world()
        # Aerodynamics depend on airspeed, not ground speed: in wind a hovering drone feels it.
        self.wind.step(dt)
        self._air = self.wind.velocity(pos[2] - self.airframe.rest_height)
        v_b = R.T @ (vel_w - self._air)
        airspeed = float(np.linalg.norm(v_b))

        # Air through the rotor discs (body z is the rotor axis): + = from above (climbing).
        kt_f, kq_f = inflow_factors(rot.advance_ratio_x(float(v_b[2]), self.omega))

        voltage = self.battery.voltage
        omega_ss = rot.steady_omega(u, voltage, kq_f)
        alpha = 1.0 - math.exp(-dt / rot.time_constant)
        self.omega += (omega_ss - self.omega) * alpha

        # Height of each rotor above the ground plane, for ground effect.
        motors_body = np.column_stack([self.airframe.motor_xy, np.zeros(self.n)])
        rotor_z = pos[2] + motors_body @ R[2, :]
        thrust = rot.thrust(self.omega) * kt_f * self._ground_effect(rotor_z, pos, R)
        thrust *= self._vortex_ring(float(-v_b[2]), float(np.hypot(v_b[0], v_b[1])), dt)
        self.thrusts = thrust
        q_drag = rot.drag_torque(self.omega) * kq_f

        motor_current = rot.current(u, voltage, self.omega)
        self.motor_current = motor_current
        battery_current = float(np.sum(rot.battery_current(u, voltage, self.omega)))
        battery_current += self.avionics_power_w / max(voltage, 1e-3)
        if self.arm is not None:
            self.arm.step(dt, self.time)
            battery_current += self.arm.power_w / max(voltage, 1e-3)
            for text in self.arm.events:
                self._event(text)
            self.arm.events.clear()
        was_hot = self.battery.temp_c
        self.battery.step(battery_current, dt, airspeed=airspeed)
        for limit in BATTERY_WARN_C:
            if was_hot < limit <= self.battery.temp_c:
                self._event(f"battery hot: {limit:.0f} C")
        for text in self.thermal.step(dt, u, voltage, self.omega, motor_current, thrust, airspeed):
            self._event(text)
        self._check_supply()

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
        drag_b = -0.5 * self.rho * self._cda * v_b * np.abs(v_b)
        drag_b[:2] -= self._rotor_drag * total * v_b[:2]
        force_b = np.array([0.0, 0.0, total]) + drag_b

        force_w = R @ force_b
        d.xfrc_applied[self.body_id, :3] = force_w
        # MuJoCo applies it at the body's centre of mass; the rotors' torques are about
        # the body origin (they differ on a frame balanced for its arm).
        lever = pos - d.xipos[self.body_id]
        d.xfrc_applied[self.body_id, 3:] = R @ torque_b + np.cross(lever, force_w)

        self._prev_speed = float(np.linalg.norm(vel_w))
        mujoco.mj_step(self.model, d)
        self._check_crash()

    def _vortex_ring(self, descent: float, lateral: float, dt: float) -> np.ndarray:
        """Per-rotor thrust multiplier in the vortex ring state: a loss plus buffeting."""
        a = math.exp(-dt / VRS_NOISE_TAU_S)
        noise = self._rng.standard_normal(self.n)
        self._vrs_noise = a * self._vrs_noise + math.sqrt(1 - a * a) * noise
        self.vrs = vortex_ring_severity(descent, lateral, self._v_hover)
        if self.vrs <= 0.0:
            return np.ones(self.n)
        loss = self.vrs * (VRS_THRUST_LOSS + VRS_FLUCTUATION * self._vrs_noise)
        return np.clip(1.0 - loss, 0.3, 1.1)

    def fail_motor(self, motor: int) -> None:
        """Motor ``motor`` (0-based) stops: a burned winding, a dead ESC, a cut wire."""
        self.thermal.motor_dead[motor] = True
        self._event(f"motor {motor + 1} stopped")

    def _event(self, text: str) -> None:
        self.events.append((self.time, text))

    def _check_supply(self) -> None:
        """Flight-controller brownout: its regulator's input sank below what it needs."""
        limit = self.cfg.fc.brownout_v
        if limit <= 0:
            return
        ok = self.battery.voltage >= limit
        if self._supply_ok and not ok:
            self.brownouts += 1
            self._event(f"{BROWNOUT}: battery {self.battery.voltage:.2f} V < {limit:.2f} V")
        self._supply_ok = ok

    @property
    def supply_ok(self) -> bool:
        return self._supply_ok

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

    def _ground_effect(self, rotor_z: np.ndarray, pos: np.ndarray, rot_m: np.ndarray) -> np.ndarray:
        """Ground effect from the floor, and from a table or a sofa under a rotor. What is
        under each rotor is looked up by a ray every 20 ms (it changes slowly). Only
        surfaces more than 3 cm above the floor count as furniture, and only within four
        rotor radii, where the effect is above 0.4 %: elsewhere it is the floor's alone, as
        before (a dock board, a pad, a tree far below change nothing)."""
        r = self.rotors.radius
        floor = ground_effect_factor(rotor_z, r)
        if self.time >= self._surface_next:
            self._surface_next = self.time + SURFACE_RAY_S
            motors = np.column_stack([self.airframe.motor_xy, np.zeros(self.n)])
            gid = np.zeros(1, np.int32)
            for i, m in enumerate(motors):
                p = pos + rot_m @ m
                dist = mujoco.mj_ray(self.model, self.data, p, _DOWN, _RAY_GROUPS, 1,
                                     self.body_id, gid)  # fmt: skip
                self._surface[i] = p[2] - dist if dist >= 0 else 0.0
        above = rotor_z - self._surface
        near = (self._surface > FURNITURE_MIN_M) & (above < 4 * r) & (above > -r)
        if not near.any():
            return floor
        return np.where(near, np.maximum(floor, ground_effect_factor(above, r)), floor)

    def _touching(self, geoms: set[int], drone: set[int] | None = None) -> bool:
        """Some of ``geoms`` touch something that is not the drone (``drone``: what counts
        as the drone, by default its own geoms)."""
        d = self.data
        drone = self.drone_geoms if drone is None else drone
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1, c.geom2
            if (a in geoms and b not in drone) or (b in geoms and a not in drone):
                return True
        return False

    def _prop_strike(self) -> bool:
        """An unguarded prop that is spinning touches something outside the drone."""
        if self.prop_guards:
            return False
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            for prop, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                motor = self.prop_geoms.get(prop)
                spinning = motor is not None and self.omega[motor] > self._spin_omega
                if spinning and other not in self.drone_geoms:
                    return True
        return False

    def _check_crash(self) -> None:
        # A box held in the claw is part of the drone: its fingers touch it all the time,
        # and that must not hide the drone (or the box) hitting something.
        ours = self.drone_geoms
        if self.arm is not None and self.arm.holding:
            ours = ours | self.arm.cargo_geoms
        touching = self._touching(ours, ours)
        self._frame_contact = touching if self.arm is None else self._touching(self.frame_geoms)
        if self.crashed:
            self._in_contact = touching
            return
        if touching and not self._in_contact and self._prev_speed > CRASH_SPEED_MPS:
            self._crash(f"impact at {self._prev_speed:.1f} m/s")
        elif touching and self._prop_strike():
            self._crash("prop strike")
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

    def _range_down(self, pos: np.ndarray, rot: np.ndarray) -> float:
        """The downward range, sampled at the sensor's own rate (held in between)."""
        if self.time >= self._range_next:
            self._range_next = self.time + 1.0 / RANGE_HZ
            gid = np.zeros(1, np.int32)
            axis = -np.ascontiguousarray(rot[:, 2])
            dist = mujoco.mj_ray(self.model, self.data, pos, axis, _RAY_GROUPS, 1,
                                 self.body_id, gid)  # fmt: skip
            self._range = float(dist) if 0 <= dist <= RANGE_MAX_M else float("nan")
        return self._range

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
            battery_soc=self.battery.remaining_fraction,
            battery_used_mah=self.battery.used_mah,
            power_w=v * self.battery.current,
            motor_rpm=self.omega * 60 / (2 * math.pi),
            motor_thrust=self.thrusts.copy(),
            throttle=self.throttle.copy(),
            in_contact=self._frame_contact,
            crashed=self.crashed,
            crash_reason=self.crash_reason,
            wind=self._air.copy(),
            battery_temp_c=self.battery.temp_c,
            motor_temp_c=self.thermal.motor_c.copy(),
            esc_temp_c=self.thermal.esc_c.copy(),
            motor_ok=self.thermal.working.copy(),
            range_down=self._range_down(pos, R),
        )
