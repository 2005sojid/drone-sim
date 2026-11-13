"""A robot arm under the drone: two joint servos (shoulder, elbow) and a claw.

What is simulated, and from what:

* The arm is a chain of MuJoCo bodies hanging from the drone (shoulder and elbow hinges
  pitching about the body's y axis), so its weight, its swing and the reaction torques of
  moving it act on the drone: an arm swung forward pitches the frame, as on a real one.
* Each joint servo is a DC motor behind a gearbox, driven by the servo's own position
  loop: full torque a few degrees from the command, the datasheet's stall torque at
  most, falling linearly to zero at the datasheet's no-load speed (back-EMF), nothing
  inside the deadband. A servo asked to lift more than it can stalls and the arm sags.
* The claw: two fingers on slides, pushed by the claw servo's torque over the finger's
  length. They stop on whatever they meet: a box gripped off-centre is pushed until both
  fingers touch it (a claw centres what it grips), one landing on the box's top grips
  nothing.
* Grasp: once both fingers press the cargo from its sides, it is held (a weld at the
  pose it is in). It stays held while the force it needs (its weight plus its
  acceleration) is below what friction on the two fingers can give; above, it slips out
  and is not gripped again until the claw has opened. The finger pads' friction rules
  their contacts in MuJoCo too, so a slipped box slides out instead of being held there.

Datasheet values are at the servo's lowest rated voltage, the worse one. [V] vendor
datasheet, [E] estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from drone_sim.config import ArmConfig, ConfigError

KGCM = 0.0980665  # N m per kg cm


@dataclass(frozen=True)
class Servo:
    name: str
    stall_nm: float  # at ``volts``
    speed_dps: float  # no load, at ``volts`` (the datasheet's "s / 60 deg")
    mass_g: float
    deadband_deg: float  # a command closer than this does not move it
    volts: float
    stall_a: float  # current at stall (sets the draw holding a load)
    armature: float  # the gear train's inertia seen at the output shaft, kg m^2 [E]
    source: str


SERVOS: dict[str, Servo] = {
    "mg90s": Servo("TowerPro MG90S", 1.8 * KGCM, 60 / 0.10, 13.4, 0.5, 4.8, 0.7, 2e-4,
                   "[V] 1.8 kg cm, 0.10 s/60 deg at 4.8 V; deadband 5 us; stall current [E]"),
    "mg996r": Servo("TowerPro MG996R", 9.4 * KGCM, 60 / 0.17, 55.0, 0.5, 4.8, 2.5, 2e-3,
                    "[V] 9.4 kg cm, 0.17 s/60 deg at 4.8 V, stall 2.5 A; deadband 5 us"),
    "ds3218": Servo("DS3218", 19.0 * KGCM, 60 / 0.16, 60.0, 0.4, 5.0, 2.5, 2e-3,
                    "[V] 19 kg cm, 0.16 s/60 deg at 5 V; deadband 3 us; stall current [E]"),
    "sts3215": Servo("Feetech STS3215", 19.5 * KGCM, 60 / 0.192, 55.0, 0.088, 7.4, 2.7, 2e-3,
                     "[V] 19.5 kg cm, 0.192 s/60 deg at 7.4 V, 0.088 deg steps; current [E]"),
    "xl430": Servo("Dynamixel XL430-W250", 1.0, 47 * 6, 57.2, 0.088, 9.0, 1.0, 2e-3,
                   "[V] 1.0 N m, 47 rpm at 9 V, 0.088 deg steps; current [E]"),
}  # fmt: skip

# The servo's position loop: full torque this far from the command [E] (hobby servos
# reach their stall torque a few degrees off).
PROPORTIONAL_BAND_DEG = 3.0
GEAR_FRICTION = 0.08  # the gearbox's static friction at the output, x stall torque [E]
GRIP_FRICTION = 0.5  # rubber finger pads on cardboard or plastic [E]
FINGER_SHARE = 0.25  # of the claw's mass, each finger [E]
LINK_R = 0.008  # a 16 mm tube
FINGER_T = 0.006  # finger thickness (the closing direction)
FINGER_W = 0.02
PALM_HALF_Z = 0.015
CLAW_ARMATURE_KG = 0.5  # the claw's gears seen at a finger, as a mass [E]
SLIP_HOLD_S = 0.05  # over the friction limit this long: it slips out
CAMERA_BELOW_PALM = 0.003
BEC_EFFICIENCY = 0.9
# Joint angles (deg): 0 = hanging straight down, + swings it forward. Stowed: the upper
# link points back, the forearm and the claw hang down from its end, the claw's camera
# looking down (it is the drone's down camera: landing on a dock needs it too).
STOW_DEG = (-90.0, 90.0)
DOWN_DEG = (0.0, 0.0)
SHOULDER_RANGE = (-100.0, 100.0)
ELBOW_RANGE = (-10.0, 185.0)

ARM_BODIES = ("arm_upper", "arm_fore", "claw", "finger_l", "finger_r")
GRASP_EQ = "grasp"
CARGO_BODY = "cargo"
ARM_GROUP = 2  # drawn by the cameras (it hides what is behind it), not seen by the rays


def servo(name: str) -> Servo:
    try:
        return SERVOS[name]
    except KeyError:
        raise ConfigError(f"unknown servo {name!r}; known: {', '.join(SERVOS)}") from None


def check_arm(arm: ArmConfig, where: str) -> None:
    servo(arm.servo)
    servo(arm.claw_servo)
    for key in ("upper_mm", "fore_mm", "finger_mm", "opening_mm", "update_hz"):
        if not getattr(arm, key) > 0:
            raise ConfigError(f"{where}: {key} must be > 0")
    for key in ("link_g", "claw_g"):
        if not getattr(arm, key) >= 0:
            raise ConfigError(f"{where}: {key} must be >= 0")


def arm_parts_g(arm: ArmConfig) -> list[tuple[str, float]]:
    """The arm's share of the mass breakdown."""
    s, c = servo(arm.servo), servo(arm.claw_servo)
    return [
        (f"arm servos ({s.name}) x2", 2 * s.mass_g),
        ("arm links x2", 2 * arm.link_g),
        (f"claw + its servo ({c.name})", arm.claw_g + c.mass_g),
    ]


def moving_mass_kg(arm: ArmConfig) -> float:
    """What hangs on the shoulder joint (the shoulder servo is bolted to the frame)."""
    s, c = servo(arm.servo), servo(arm.claw_servo)
    return (2 * arm.link_g + s.mass_g + arm.claw_g + c.mass_g) / 1000.0


def grip_force_n(arm: ArmConfig) -> float:
    """The squeeze at the finger tips: the claw servo's stall torque over the finger."""
    return servo(arm.claw_servo).stall_nm / (arm.finger_mm / 1000.0)


def hold_force_n(arm: ArmConfig) -> float:
    """The most the claw holds before the cargo slips: friction on both fingers."""
    return 2 * GRIP_FRICTION * grip_force_n(arm)


@dataclass(frozen=True)
class ArmGeometry:
    shoulder: tuple[float, float, float]  # in the drone body frame, m
    upper: float
    fore: float
    elbow_dy: float  # the forearm runs beside the upper link (it folds back over it)
    finger: float
    opening: float

    @property
    def claw_drop(self) -> float:
        """Shoulder to the finger tips, hanging straight down."""
        return self.upper + self.fore + 2 * PALM_HALF_Z + self.finger

    @property
    def claw_xy(self) -> tuple[float, float]:
        """The claw's centre in the body frame (x, y), hanging straight down."""
        return self.shoulder[0], self.shoulder[1] + self.elbow_dy


def geometry(arm: ArmConfig, body_half: tuple[float, float, float]) -> ArmGeometry:
    """The shoulder sits under the body's side edge; the arm swings in the x-z plane
    beside the body's centre line, the down camera riding on the claw."""
    _hx, hy, hz = body_half
    return ArmGeometry(
        shoulder=(arm.mount_x_mm / 1000.0, hy, -hz - LINK_R - 0.004),
        upper=arm.upper_mm / 1000.0,
        fore=arm.fore_mm / 1000.0,
        elbow_dy=-2.5 * LINK_R,
        finger=arm.finger_mm / 1000.0,
        opening=arm.opening_mm / 1000.0,
    )


def _f(v) -> str:
    return " ".join(f"{x:.5g}" for x in v)


def arm_xml(arm: ArmConfig, g: ArmGeometry, camera: str = "") -> str:
    """The arm's bodies, to go inside the drone's body. ``camera``: the attributes of a
    camera under the claw's palm (its pose is the body's when the arm hangs straight)."""
    s, c = servo(arm.servo), servo(arm.claw_servo)
    fric = GEAR_FRICTION * s.stall_nm
    link_kg = arm.link_g / 1000.0
    finger_kg = FINGER_SHARE * arm.claw_g / 1000.0
    palm_kg = (arm.claw_g + c.mass_g) / 1000.0 - 2 * finger_kg
    half_open = g.opening / 2
    palm = (0.02, half_open + FINGER_T, PALM_HALF_Z)
    fz = -2 * PALM_HALF_Z - g.finger / 2
    common = f'group="{ARM_GROUP}" friction="1.0 0.01 0.001"'
    # The pads' friction rules a finger's contacts (priority), so the friction MuJoCo
    # gives the squeezed cargo is the hold the slip model assumes.
    pad = f'group="{ARM_GROUP}" friction="{GRIP_FRICTION} 0.01 0.001" priority="1"'
    joint = f'armature="{s.armature:.4g}" frictionloss="{fric:.4g}"'
    finger = (
        f'type="slide" range="0 {half_open:.5g}" armature="{CLAW_ARMATURE_KG:.3g}" '
        f'damping="{2 * math.sqrt(_finger_kp(arm) * CLAW_ARMATURE_KG) * 0.7:.4g}"'
    )
    fsize = _f((FINGER_W / 2, FINGER_T / 2, g.finger / 2))
    cam_z = -2 * PALM_HALF_Z - CAMERA_BELOW_PALM
    cam = f'<camera {camera} pos="0 0 {cam_z:.5g}"/>' if camera else ""
    return f"""
      <body name="arm_upper" pos="{_f(g.shoulder)}">
        <joint name="arm_shoulder" type="hinge" axis="0 -1 0" range="{_f(SHOULDER_RANGE)}"
               {joint}/>
        <geom type="capsule" fromto="0 0 0 0 0 {-g.upper:.5g}" size="{LINK_R}"
              mass="{link_kg:.5g}" rgba="0.15 0.15 0.15 1" {common}/>
        <geom type="box" pos="0 {g.elbow_dy / 2:.5g} {-g.upper:.5g}" size="0.02 0.01 0.02"
              mass="{s.mass_g / 1000:.5g}" rgba="0.1 0.1 0.12 1" {common}/>
        <body name="arm_fore" pos="0 {g.elbow_dy:.5g} {-g.upper:.5g}">
          <joint name="arm_elbow" type="hinge" axis="0 -1 0" range="{_f(ELBOW_RANGE)}"
                 {joint}/>
          <geom type="capsule" fromto="0 0 0 0 0 {-g.fore:.5g}" size="{LINK_R}"
                mass="{link_kg:.5g}" rgba="0.15 0.15 0.15 1" {common}/>
          <body name="claw" pos="0 0 {-g.fore:.5g}">
            <geom name="claw_palm" type="box" pos="0 0 {-PALM_HALF_Z:.5g}" size="{_f(palm)}"
                  mass="{palm_kg:.5g}" rgba="0.75 0.75 0.78 1" {common}/>
            {cam}
            <body name="finger_l" pos="0 {half_open + FINGER_T / 2:.5g} {fz:.5g}">
              <joint name="finger_l" axis="0 -1 0" {finger}/>
              <geom name="finger_l" type="box" size="{fsize}" mass="{finger_kg:.5g}"
                    rgba="0.9 0.5 0.1 1" {pad}/>
            </body>
            <body name="finger_r" pos="0 {-half_open - FINGER_T / 2:.5g} {fz:.5g}">
              <joint name="finger_r" axis="0 1 0" {finger}/>
              <geom name="finger_r" type="box" size="{fsize}" mass="{finger_kg:.5g}"
                    rgba="0.9 0.5 0.1 1" {pad}/>
            </body>
          </body>
        </body>
      </body>"""


def _finger_kp(arm: ArmConfig) -> float:
    """Full grip force 3 mm short of the command (a servo's proportional band, at a finger)."""
    return grip_force_n(arm) / 0.003


def arm_sections_xml(arm: ArmConfig, drone_body: str, cargo: bool) -> str:
    """Actuators, contact exclusions and (with cargo in the scene) the grasp weld; these go
    after </worldbody>."""
    s = servo(arm.servo)
    f = grip_force_n(arm)
    half_open = arm.opening_mm / 2000.0
    kp = _finger_kp(arm)
    finger = f'kp="{kp:.5g}" forcerange="{-f:.5g} {f:.5g}" ctrlrange="0 {half_open:.5g}"'
    excl = [(drone_body, b) for b in ARM_BODIES] + [
        ("arm_upper", "claw"), ("arm_upper", "finger_l"), ("arm_upper", "finger_r"),
        ("arm_fore", "finger_l"), ("arm_fore", "finger_r"), ("finger_l", "finger_r"),
    ]  # fmt: skip
    exclude = "\n    ".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in excl)
    weld = (
        f'<equality><weld name="{GRASP_EQ}" body1="claw" body2="{CARGO_BODY}" active="false" '
        'solref="0.01 1"/></equality>'
        if cargo
        else ""
    )
    return f"""  <actuator>
    <motor name="arm_shoulder" joint="arm_shoulder" ctrlrange="{-s.stall_nm:.5g} {s.stall_nm:.5g}"/>
    <motor name="arm_elbow" joint="arm_elbow" ctrlrange="{-s.stall_nm:.5g} {s.stall_nm:.5g}"/>
    <position name="finger_l" joint="finger_l" {finger}/>
    <position name="finger_r" joint="finger_r" {finger}/>
  </actuator>
  <contact>
    {exclude}
  </contact>
  {weld}
"""


class ArmDriver:
    """The arm's servos and claw, stepped with the physics. Commands come from the
    companion computer: joint angles (the servos slew there at their own speed unless
    ``move`` ramps them) and the claw open or closed."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, arm: ArmConfig) -> None:
        self.model, self.data, self.cfg = model, data, arm
        self.servo, self.claw_servo = servo(arm.servo), servo(arm.claw_servo)
        jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
               for n in ("arm_shoulder", "arm_elbow", "finger_l", "finger_r")]  # fmt: skip
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jid])
        act = mujoco.mjtObj.mjOBJ_ACTUATOR
        names = ("arm_shoulder", "arm_elbow", "finger_l", "finger_r")
        self.act = np.array([mujoco.mj_name2id(model, act, n) for n in names])
        geom = mujoco.mjtObj.mjOBJ_GEOM
        self.finger_geoms = (
            mujoco.mj_name2id(model, geom, "finger_l"),
            mujoco.mj_name2id(model, geom, "finger_r"),
        )
        self.claw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "claw")
        hand = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in ARM_BODIES[2:]}
        self.claw_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in hand}
        self.eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, GRASP_EQ)
        self.cargo = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, CARGO_BODY)
        self.cargo_geoms = (
            {g for g in range(model.ngeom) if model.geom_bodyid[g] == self.cargo}
            if self.cargo >= 0
            else set()
        )
        self.cargo_kg = float(model.body_mass[self.cargo]) if self.cargo >= 0 else 0.0
        self.half_open = arm.opening_mm / 2000.0
        # The claw servo turns ~90 deg from open to shut [E]: that sets the finger speed.
        self.finger_speed = self.half_open / (90.0 / self.claw_servo.speed_dps)
        self.hold_n = hold_force_n(arm)
        self.reset()

    def reset(self) -> None:
        """Stowed, claw open (after mj_resetData; MuJoCo measures a hinge from qpos0, so
        the pose is set here, not there)."""
        self.data.qpos[self.qadr[:2]] = np.radians(STOW_DEG)
        self.target = np.radians(STOW_DEG)  # where the companion wants the joints
        self._ramp_to: np.ndarray | None = None
        self._ramp_rate = 0.0
        self.command = self.target.copy()  # what the servos last received
        self._next_pulse = 0.0
        self.closed = False
        self.finger_sp = 0.0
        self.holding = False
        self._slipped = False  # it slipped out: no new grip until the claw opens
        self._over_for = 0.0
        self._v_prev: np.ndarray | None = None
        self.need_n = 0.0  # the force the held cargo needs from the fingers
        self.power_w = 0.0
        self.events: list[str] = []
        if self.eq >= 0:
            self.data.eq_active[self.eq] = 0

    # ---- commands ------------------------------------------------------------------------
    def move(self, shoulder_deg: float, elbow_deg: float, rate_dps: float | None = None) -> None:
        """Joint angles to go to; ``rate_dps``: ramp the command (gentler on the frame)
        instead of letting the servos slew at full speed."""
        goal = np.radians([shoulder_deg, elbow_deg])
        if rate_dps is None:
            self.target, self._ramp_to = goal, None
        else:
            self._ramp_to, self._ramp_rate = goal, math.radians(rate_dps)

    def grip(self, closed: bool) -> None:
        self.closed = closed

    # ---- what the companion can read -------------------------------------------------------
    @property
    def joints(self) -> np.ndarray:
        """Joint angles (rad). A hobby servo does not report these; a serial bus servo does."""
        return self.data.qpos[self.qadr[:2]].copy()

    def at_target(self, tol_deg: float = 3.0) -> bool:
        goal = self._ramp_to if self._ramp_to is not None else self.target
        return bool(np.all(np.abs(self.joints - goal) < math.radians(tol_deg)))

    @property
    def claw_shut(self) -> bool:
        """The fingers closed all the way: nothing between them (a claw servo's position,
        or a switch on the jaws)."""
        q = self.data.qpos[self.qadr[2:]]
        return bool(np.all(q > self.half_open - 0.004))

    # ---- physics ---------------------------------------------------------------------------
    def step(self, dt: float, t: float) -> None:
        d = self.data
        if self._ramp_to is not None:
            step = self._ramp_rate * dt
            self.target = self.target + np.clip(self._ramp_to - self.target, -step, step)
            if np.allclose(self.target, self._ramp_to):
                self._ramp_to = None
        if t + 1e-9 >= self._next_pulse:  # the servo gets a new command once per frame
            self.command = self.target.copy()
            self._next_pulse = max(self._next_pulse + 1.0 / self.cfg.update_hz, t)
        s = self.servo
        q = d.qpos[self.qadr[:2]]
        w = d.qvel[self.dadr[:2]]
        err = self.command - q
        u = np.clip(err / math.radians(PROPORTIONAL_BAND_DEG), -1.0, 1.0)
        u[np.abs(err) < math.radians(s.deadband_deg)] = 0.0
        w0 = math.radians(s.speed_dps)
        tau = np.clip(s.stall_nm * (u - w / w0), -s.stall_nm, s.stall_nm)
        d.ctrl[self.act[:2]] = tau
        # Claw: the finger command slews at the claw servo's speed.
        goal = self.half_open if self.closed else 0.0
        self.finger_sp += float(np.clip(goal - self.finger_sp, -self.finger_speed * dt,
                                        self.finger_speed * dt))  # fmt: skip
        if self.holding:  # holding: keep the fingers where they stopped, squeezing
            d.ctrl[self.act[2:]] = self.half_open
        else:
            d.ctrl[self.act[2:]] = self.finger_sp
        c = self.claw_servo
        squeeze = c.stall_a if self.holding or (self.closed and not self.claw_shut) else 0.05
        self.power_w = (s.volts * s.stall_a * float(np.sum(np.abs(tau))) / s.stall_nm
                        + c.volts * squeeze) / BEC_EFFICIENCY  # fmt: skip
        self._grasp(dt)

    def _pressing(self) -> tuple[bool, bool]:
        """Whether each finger presses the cargo from its side (not resting on its top)."""
        if not self.cargo_geoms:
            return False, False
        d = self.data
        y_claw = d.xmat[self.claw_id].reshape(3, 3)[:, 1]
        found = [False, False]
        for i in range(d.ncon):
            con = d.contact[i]
            for k, fg in enumerate(self.finger_geoms):
                if (fg in (con.geom1, con.geom2) and {con.geom1, con.geom2} & self.cargo_geoms
                        and abs(float(np.dot(con.frame[:3], y_claw))) > 0.7):  # fmt: skip
                    found[k] = True
        return found[0], found[1]

    def _grasp(self, dt: float) -> None:
        if self.eq < 0:
            return
        d, m = self.data, self.model
        if not self.closed:
            self._slipped = False
        if self.holding and not self.closed:
            self._release("released")
            return
        if not self.holding and self.closed and not self._slipped and all(self._pressing()):
            # Hold the cargo where it is relative to the claw.
            pc, qc = d.xpos[self.claw_id], d.xquat[self.claw_id]
            pb, qb = d.xpos[self.cargo], d.xquat[self.cargo]
            inv = np.zeros(4)
            mujoco.mju_negQuat(inv, qc)
            rel, qrel = np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(rel, pb - pc, inv)
            mujoco.mju_mulQuat(qrel, inv, qb)
            m.eq_data[self.eq, 3:6] = rel
            m.eq_data[self.eq, 6:10] = qrel
            d.eq_active[self.eq] = 1
            self.holding = True
            self._v_prev = None
            self.events.append("cargo gripped")
            return
        if self.holding:
            # The force the fingers must give: the cargo's weight plus its acceleration.
            res = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.cargo, res, 0)
            v = res[3:].copy()
            if self._v_prev is not None:
                a = (v - self._v_prev) / dt
                need = self.cargo_kg * float(np.linalg.norm(a - m.opt.gravity))
                self.need_n += (need - self.need_n) * min(1.0, dt / 0.02)  # 20 ms filter
            self._v_prev = v
            touching = self._cargo_supported()
            if self.need_n > self.hold_n and not touching:
                self._over_for += dt
                if self._over_for > SLIP_HOLD_S:
                    self._slipped = True
                    self._release(f"cargo slipped out of the claw ({self.need_n:.1f} N needed, "
                                  f"{self.hold_n:.1f} N held)")  # fmt: skip
            else:
                self._over_for = 0.0

    def _cargo_supported(self) -> bool:
        """The cargo rests on something other than the claw (it is still on the ground)."""
        d = self.data
        for i in range(d.ncon):
            con = d.contact[i]
            pair = {con.geom1, con.geom2}
            if pair & self.cargo_geoms and not pair & self.claw_geoms:
                return True
        return False

    def _release(self, why: str) -> None:
        self.data.eq_active[self.eq] = 0
        self.holding = False
        self.need_n = 0.0
        self._over_for = 0.0
        self.events.append(why)

    @property
    def cargo_position(self) -> np.ndarray | None:
        return self.data.xpos[self.cargo].copy() if self.cargo >= 0 else None
