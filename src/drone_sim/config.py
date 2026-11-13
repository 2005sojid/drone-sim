"""Drone profiles: a YAML description of the airframe, parsed into typed dataclasses.

Everything hardware-specific lives here. The physics, the flight controller and the
calculator read only these dataclasses, so swapping a motor or a battery is a YAML edit.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

INCH = 0.0254
G = 9.81
RHO_AIR = 1.225  # kg/m^3, sea level, 15 C
DEFAULT_AMBIENT_C = 25.0  # the simulator's default air temperature (and the bench data's)


def air_density(temp_c: float = DEFAULT_AMBIENT_C, pressure_pa: float = 101325.0) -> float:
    """Dry air, ideal gas: 1.225 kg/m^3 at 15 C, 1.184 at 25 C, 1.39 at -20 C."""
    return pressure_pa / (287.05 * (temp_c + 273.15))


# Repository-level folder with the shipped profiles (src/drone_sim/../../drones).
PROFILES_DIR = Path(__file__).resolve().parents[2] / "drones"


class ConfigError(ValueError):
    """Raised when a drone profile is missing a field or has an impossible value."""


# Symmetric layouts: number of motors and the angle of motor 1 from the nose (degrees,
# positive = to the left, FLU). "x" layouts have the nose between two arms, "plus" layouts
# have an arm pointing forward.
LAYOUTS: dict[str, tuple[int, float]] = {
    "quad_x": (4, -45.0),
    "quad_plus": (4, 0.0),
    "hex_x": (6, -30.0),
    "hex_plus": (6, 0.0),
    "octo_x": (8, -22.5),
    "octo_plus": (8, 0.0),
}
CUSTOM_LAYOUT = "custom"


@dataclass(frozen=True)
class MotorPosition:
    """One motor of a custom layout: body frame (x forward, y left), from the centre of mass."""

    x_mm: float
    y_mm: float
    spin: str  # "ccw" or "cw", seen from above

    @property
    def spin_sign(self) -> float:
        return 1.0 if self.spin == "ccw" else -1.0


@dataclass(frozen=True)
class FrameConfig:
    layout: str  # a key of LAYOUTS, or "custom" with an explicit ``motors`` list
    body_size_mm: tuple[float, float, float]  # length (x), width (y), height (z)
    leg_height_mm: float
    mass_g: float  # bare frame: plates, arms, screws, standoffs
    # Diagonal motor-to-motor distance ("wheelbase", what shops call "F450", "250 mm").
    # For a custom layout it is derived from the motor positions.
    motor_spacing_mm: float | None = None
    motors: tuple[MotorPosition, ...] = ()
    # Rings around the propellers (a Tiny Whoop's ducts, most toy drones' guards). Without
    # them a spinning prop that touches anything is a prop strike; with them the drone
    # bounces off, and only a hard impact counts.
    prop_guards: bool = False

    @property
    def motor_count(self) -> int:
        if self.layout == CUSTOM_LAYOUT:
            return len(self.motors)
        return LAYOUTS[self.layout][0]

    def motor_positions(self) -> list[tuple[float, float, float]]:
        """(x, y, spin) per motor, metres; spin +1 = counter-clockwise seen from above.

        Quad-X keeps the PX4 / ArduPilot order (FR, RL, FL, RR). Other symmetric layouts go
        clockwise seen from above from motor 1, with spins alternating so that every
        CCW rotor has a CW neighbour to cancel its torque.
        """
        if self.layout == CUSTOM_LAYOUT:
            return [(m.x_mm / 1000.0, m.y_mm / 1000.0, m.spin_sign) for m in self.motors]
        arm = self.arm_length
        if self.layout == "quad_x":
            angles, spins = (-45.0, 135.0, 45.0, -135.0), (1.0, 1.0, -1.0, -1.0)
        else:
            n, first = LAYOUTS[self.layout]
            angles = tuple(first - 360.0 * i / n for i in range(n))
            spins = tuple(1.0 if i % 2 == 0 else -1.0 for i in range(n))
        return [
            (arm * math.cos(math.radians(a)), arm * math.sin(math.radians(a)), s)
            for a, s in zip(angles, spins, strict=True)
        ]

    @property
    def arm_length(self) -> float:
        """Distance from the centre to the farthest motor axis, metres."""
        if self.layout == CUSTOM_LAYOUT:
            return max(math.hypot(m.x_mm, m.y_mm) for m in self.motors) / 1000.0
        return (self.motor_spacing_mm or 0.0) / 2000.0


@dataclass(frozen=True)
class PropellerConfig:
    diameter_in: float
    pitch_in: float
    blades: int
    mass_g: float
    ct: float | None = None  # thrust coefficient; estimated from geometry when omitted
    cp: float | None = None  # power coefficient; estimated from geometry when omitted

    @property
    def diameter(self) -> float:
        return self.diameter_in * INCH

    @property
    def thrust_coefficient(self) -> float:
        if self.ct is not None:
            return self.ct
        pd = self.pitch_in / self.diameter_in
        return 0.10 * (pd / 0.5) ** 0.5 * (self.blades / 2) ** 0.7

    @property
    def power_coefficient(self) -> float:
        if self.cp is not None:
            return self.cp
        pd = self.pitch_in / self.diameter_in
        return 0.040 * (pd / 0.5) ** 1.2 * (self.blades / 2) ** 0.8


@dataclass(frozen=True)
class MotorConfig:
    kv: float  # rpm per volt
    resistance_mohm: float  # winding + ESC + wiring (what a full-throttle bench test sees)
    no_load_current_a: float
    time_constant_ms: float  # how fast rpm follows a throttle change
    mass_g: float
    type: str = "brushless"  # "brushless" or "brushed" (sets the default driver losses)
    diameter_mm: float | None = None  # visual only
    # Datasheet maximum (continuous) current. Sets the thermal model: at this current the
    # motor settles ~75 K above ambient. Estimated from mass and resistance when omitted.
    max_current_a: float | None = None

    @property
    def brushed(self) -> bool:
        return self.type == "brushed"

    @property
    def rated_current_a(self) -> float:
        """Datasheet max current, or an estimate (~1.2 W of copper loss per gram)."""
        if self.max_current_a is not None:
            return self.max_current_a
        return math.sqrt(1.2 * self.mass_g / max(self.resistance, 1e-3))

    @property
    def kv_rad(self) -> float:
        """Speed constant in rad/s per volt."""
        return self.kv * 2 * math.pi / 60

    @property
    def resistance(self) -> float:
        return self.resistance_mohm / 1000.0

    @property
    def time_constant(self) -> float:
        return self.time_constant_ms / 1000.0


@dataclass(frozen=True)
class ESCConfig:
    """The speed controllers (or, for brushed motors, the MOSFET drivers).

    ``loss_k`` scales the switching / current-ripple losses that a real ESC and motor have at
    partial throttle (they vanish at 100 % duty), per motor:

        P = loss_k * V^2 / R * 2 sqrt(d (1 - d))       (R = motor.resistance_mohm)

    Current ripple goes as ``V / L`` and a motor's inductance as its resistance, so the loss
    scales with ``V^2 / R``: a 6S build with a lower-kv motor loses about what a 4S one does.
    Bench fits (docs/propulsion-validation.md): 0.002-0.009 for brushless ESCs, ~0.02 for a
    brushed MOSFET driver. Leave it out for the default (0.0045 / 0.02); 0 = ideal ESC.
    """

    name: str = "ESC"
    current_a: float | None = None  # continuous rating per motor (datasheet)
    burst_a: float | None = None  # short burst rating (~10 s)
    loss_k: float | None = None
    # How often the ESC takes a new command: 50 for classic servo PWM (a new pulse every
    # 20 ms), ~400-500 for fast PWM / OneShot, None = every control step (DShot, or a
    # brushed MOSFET driven straight from the flight controller's PWM).
    update_hz: float | None = None
    # Motor (phase) current the ESC lets through. A brushless ESC ramps the duty up while
    # the motor is slow (BLHeli "rampup power", AM32 current limit), so a standing motor
    # never sees its stall current. None = 1.25 x the burst (or continuous) rating for a
    # brushless ESC, and no limit for a brushed MOSFET driver, which simply switches on.
    current_limit_a: float | None = None

    def loss_coefficient(self, brushed: bool) -> float:
        if self.loss_k is not None:
            return self.loss_k
        return 0.02 if brushed else 0.0045

    def phase_current_limit(self, brushed: bool) -> float | None:
        if self.current_limit_a is not None:
            return self.current_limit_a
        rating = self.burst_a or self.current_a
        if brushed or not rating:
            return None
        return 1.25 * rating


@dataclass(frozen=True)
class BatteryConfig:
    cells: int
    capacity_mah: float
    internal_resistance_mohm: float  # whole pack
    mass_g: float
    c_rating: float | None = None
    # "lipo" (RC packs) or "liion" (18650 / 21700 cylindrical cells: lower voltage under
    # load, discharged deeper, usually much lower current ratings).
    chemistry: str = "lipo"
    # Continuous current limit of the whole pack, when it is not given as a C rating
    # (Li-ion cells are rated in amps: e.g. 20 A for a Samsung 25R).
    max_continuous_a: float | None = None

    @property
    def capacity_ah(self) -> float:
        return self.capacity_mah / 1000.0

    @property
    def max_current_a(self) -> float | None:
        if self.max_continuous_a is not None:
            return self.max_continuous_a
        return None if self.c_rating is None else self.c_rating * self.capacity_ah


@dataclass(frozen=True)
class ComputeConfig:
    """An onboard (or ground) computer that runs perception.

    ``benchmarks`` are milliseconds for one workload on one VGA (640x480) frame, measured on
    the real board. Latency scales with pixel count. Replace them with your own numbers
    once you have the hardware: the simulator then runs at its real speed.
    """

    name: str
    mass_g: float
    power_w: float  # under full CV load
    idle_power_w: float | None = None
    benchmarks: dict[str, float] = field(default_factory=dict)
    # A board from drone_sim.companion.devices ("esp32s3", "esp32p4", ...): its timing
    # model then prices classical CV and neural networks too, not just these benchmarks.
    device: str | None = None

    @property
    def idle_w(self) -> float:
        return self.power_w * 0.4 if self.idle_power_w is None else self.idle_power_w


@dataclass(frozen=True)
class CameraConfig:
    name: str
    mass_g: float
    tilt_deg: float  # 0 = horizon, +up (FPV uptilt), -90 = straight down
    fov_deg: float  # horizontal field of view
    resolution: tuple[int, int]  # width, height
    power_w: float = 0.0
    fps: float = 30.0
    exposure_ms: float = 8.0  # longer exposure = more motion blur
    noise_std: float = 2.0  # sensor noise, in 0..255 grey levels
    distortion_k1: float = 0.0  # radial lens distortion (negative = barrel, wide lenses)
    pipeline_latency_ms: float = 30.0  # sensor readout + ISP + driver, glass to memory
    # Auto exposure: in a darker scene the camera exposes longer (more blur), then raises
    # its gain (more noise), as a real one does; exposure_ms is the exposure in the scene
    # as drawn. Off by default: the shipped results were measured with a fixed exposure.
    auto_exposure: bool = False
    max_exposure_ms: float = 40.0  # ~1 / fps for a camera at 25 fps
    max_gain: float = 16.0  # analog gain, 24 dB (OV2640 class) [E]

    @property
    def vertical_fov_deg(self) -> float:
        w, h = self.resolution
        half = math.radians(self.fov_deg) / 2
        return math.degrees(2 * math.atan(math.tan(half) * h / w))


@dataclass(frozen=True)
class SensorsConfig:
    """How well the flight controller knows where it is. Defaults: GPS + barometer."""

    # "gps" (outdoors), "flow" (optical flow + rangefinder), "gps+flow" (both, as PX4's
    # EKF2 fuses them: GPS for position, the better of the two for velocity, flow low
    # down) or "none" (IMU only: no position hold, no GUIDED mode)
    velocity_source: str = "gps"
    baro: bool = True  # a barometer; without it (or a rangefinder) there is no ALT_HOLD
    gps_pos_noise_m: float = 0.7  # slowly wandering position error (1 sigma)
    gps_vel_noise_mps: float = 0.06
    flow_noise_per_m: float = 0.03  # optical-flow velocity error per metre of height
    baro_noise_m: float = 0.15  # slowly wandering altitude error (1 sigma)
    rangefinder_max_m: float = 0.0  # 0 = no rangefinder
    attitude_noise_deg: float = 0.3  # roll / pitch estimate error (1 sigma, slow)
    heading_noise_deg: float = 2.0  # heading error: magnetometer outdoors (1 sigma, slow)
    # Without a magnetometer nothing corrects the heading: it is the integral of the gyro's
    # residual bias, and wanders off without bound (a few degrees a minute).
    magnetometer: bool = True
    flow_min_m: float = 0.08  # optical flow is out of focus closer than this
    gyro_noise_dps: float = 0.15


@dataclass(frozen=True)
class LinkConfig:
    """Radio link between the drone and a ground station (used when CV runs on the ground)."""

    type: str = "wifi"
    video_latency_ms: float = 80.0  # encode + air + decode
    jitter_ms: float = 25.0
    loss: float = 0.02  # fraction of video frames lost
    loss_burst: float = 3.0  # mean length of a run of lost frames (Wi-Fi loses in bursts)
    stall_rate: float = 0.01  # fraction of frames held up by a stall (retries, interference)
    stall_ms: float = 200.0  # mean extra delay of a stall; later frames queue behind it
    jpeg_quality: int = 60
    video_fps: float = 15.0
    command_latency_ms: float = 20.0
    fc_latency_ms: float = 5.0  # companion computer <-> FC over UART (onboard CV)


GROUND_STATION = ComputeConfig(
    name="ground PC (desktop CPU + GPU)",
    mass_g=0.0,
    power_w=0.0,
    idle_power_w=0.0,
    benchmarks={"aruco_vga_ms": 2.0, "yolo11n_640_ms": 4.0},
)


@dataclass(frozen=True)
class ComponentConfig:
    name: str
    mass_g: float
    power_w: float = 0.0


@dataclass(frozen=True)
class ArmConfig:
    """A two-joint arm with a claw under the drone (physics/arm.py). Servos are named from
    physics.arm.SERVOS (their datasheet torque, speed, mass)."""

    servo: str = "ds3218"  # shoulder and elbow
    claw_servo: str = "mg996r"
    upper_mm: float = 150.0  # shoulder to elbow
    fore_mm: float = 150.0  # elbow to the claw
    link_g: float = 20.0  # each link: a 16 mm carbon tube and its brackets [E]
    claw_g: float = 60.0  # the claw without its servo, fingers included [E]
    finger_mm: float = 55.0
    opening_mm: float = 130.0  # jaws fully open
    mount_x_mm: float = 0.0  # the shoulder, forward of the body centre
    # Servo signal rate: 50 Hz PWM for hobby servos; a serial bus (STS, Dynamixel) is
    # faster, but the servo's own loop is what limits it.
    update_hz: float = 50.0


BF_RATES = (70.0, 670.0, 0.0)
RATE_AXES = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class FlightControllerConfig:
    """Pilot-facing limits. Control gains are derived from the airframe (see fc.gains)."""

    max_angle_deg: float = 35.0
    max_yaw_rate_dps: float = 200.0
    max_climb_mps: float = 3.0
    max_descent_mps: float = 2.0
    takeoff_altitude_m: float = 1.5
    land_speed_mps: float = 0.6
    # LOITER: the speed at full stick, and how fast the speed follows the stick (braking
    # too). ArduPilot's defaults are 12.5 m/s (LOIT_SPEED) and 2.5 m/s^2 (LOIT_BRK_ACCEL),
    # PX4's 10 m/s (MPC_VEL_MANUAL); 5 m/s suits a camera drone being learned on.
    loiter_speed_mps: float = 5.0
    loiter_accel_mps2: float = 2.5
    idle_throttle: float = 0.05
    # Battery voltage (under load) below which the flight controller's supply drops out
    # and it resets (brownout): after a reset it boots disarmed, so the drone falls.
    # 0 = powered by a regulator that never drops out in the pack's voltage range.
    brownout_v: float = 0.0
    reboot_s: float = 0.6  # boot time after a brownout before it can be armed again
    # Motors ramp from idle to full authority over this long when they first leave idle,
    # like ArduPilot's MOT_SPOOL_TIME (0.5 s) / PX4's spool-up: no current punch at takeoff.
    spool_up_s: float = 0.5
    # A stopped motor: with per-motor current telemetry (DShot / DroneCAN) the FC sees it
    # and flies on the others, as PX4's FD_ACT_EN + CA_FAILURE_MODE 1 (on a hexa the
    # opposite motor stops too). This is how long the current must be gone first; PX4:
    # "a few hundred milliseconds at best, and about a second in practice". 0: not
    # detected (PX4's and Betaflight's default; a quad cannot fly on three anyway).
    motor_failure_detect_s: float = 0.0
    # Optional manual overrides of the auto-derived gains, e.g. {"rate_kp": 20.0}.
    gains: dict[str, float] = field(default_factory=dict)
    # ACRO stick rates, Betaflight "Actual" style: (centre deg/s, max deg/s, expo 0..1) for
    # roll, pitch, yaw. Betaflight's defaults (4.3 and later): 70, 670, 0 on every axis. In a
    # profile: one [centre, max, expo] for all axes, or {roll: [...], yaw: [...]}.
    acro_rates: tuple = (BF_RATES, BF_RATES, BF_RATES)

    def __post_init__(self) -> None:
        if self.loiter_speed_mps <= 0 or self.loiter_accel_mps2 <= 0:
            raise ConfigError("fc: loiter_speed_mps and loiter_accel_mps2 must be above 0")


@dataclass(frozen=True)
class DroneConfig:
    name: str
    description: str
    frame: FrameConfig
    propeller: PropellerConfig
    motor: MotorConfig
    battery: BatteryConfig
    camera: CameraConfig
    compute: ComputeConfig | None
    components: tuple[ComponentConfig, ...]
    fc: FlightControllerConfig
    down_camera: CameraConfig | None = None
    esc: ESCConfig = field(default_factory=ESCConfig)
    sensors: SensorsConfig = field(default_factory=SensorsConfig)
    link: LinkConfig = field(default_factory=LinkConfig)
    ground_station: ComputeConfig = GROUND_STATION
    source: Path | None = None
    arm: ArmConfig | None = None

    @property
    def motor_count(self) -> int:
        return self.frame.motor_count

    # ---- derived quantities -------------------------------------------------------
    def mass_breakdown_g(self) -> list[tuple[str, float]]:
        n = self.motor_count
        items = [
            ("frame", self.frame.mass_g),
            (f"motors x{n}", self.motor.mass_g * n),
            (f"propellers x{n}", self.propeller.mass_g * n),
            ("battery", self.battery.mass_g),
            (f"camera ({self.camera.name})", self.camera.mass_g),
        ]
        if self.down_camera is not None:
            items.append((f"down camera ({self.down_camera.name})", self.down_camera.mass_g))
        if self.compute is not None:
            items.append((f"compute ({self.compute.name})", self.compute.mass_g))
        items.extend((c.name, c.mass_g) for c in self.components)
        if self.arm is not None:
            from drone_sim.physics.arm import arm_parts_g  # (it imports this module)

            items.extend(arm_parts_g(self.arm))
        return items

    @property
    def mass_kg(self) -> float:
        return sum(m for _, m in self.mass_breakdown_g()) / 1000.0

    @property
    def avionics_power_w(self) -> float:
        """Everything that is not a motor: compute, camera, FC, receiver, VTX..."""
        total = self.base_avionics_power_w
        if self.compute is not None:
            total += self.compute.power_w
        return total

    @property
    def base_avionics_power_w(self) -> float:
        """Avionics without the onboard computer (whose draw depends on its load)."""
        total = self.camera.power_w + sum(c.power_w for c in self.components)
        if self.down_camera is not None:
            total += self.down_camera.power_w
        return total

    @property
    def cv_compute(self) -> ComputeConfig:
        """Where perception runs: the onboard computer, or the ground station over the link."""
        return self.compute if self.compute is not None else self.ground_station

    @property
    def cv_onboard(self) -> bool:
        return self.compute is not None

    @property
    def landing_camera(self) -> CameraConfig | None:
        """Downward camera for marker landing: a dedicated one or a down-tilted main camera."""
        if self.down_camera is not None:
            return self.down_camera
        return self.camera if self.camera.tilt_deg <= -60 else None


# ---- parsing --------------------------------------------------------------------------


def _section(raw: dict[str, Any], key: str, where: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: section '{key}' is missing or not a mapping")
    return value


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
    try:
        return cls(**data)
    except TypeError as exc:  # unknown or missing keys
        raise ConfigError(f"{where}: {exc}") from None


def _check_compute(c: ComputeConfig, where: str) -> ComputeConfig:
    """Benchmarks are positive milliseconds; without a catalogue ``device`` they must
    include ``aruco_vga_ms``, which prices all classical CV on that computer."""
    from drone_sim.companion.devices import DEVICES, check_device  # (it imports this module)

    if c.benchmarks is None:  # "benchmarks:" with nothing after it
        c = dataclasses.replace(c, benchmarks={})
    if c.device is not None and not isinstance(c.device, str):
        raise ConfigError(f"{where}: device must be a board name, got {c.device!r}")
    if not isinstance(c.benchmarks, dict):
        raise ConfigError(f"{where}: benchmarks must be a mapping, e.g. {{aruco_vga_ms: 2.0}}")
    for key, ms in c.benchmarks.items():
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms):
            raise ConfigError(f"{where}: benchmark {key!r} must be a number of ms, got {ms!r}")
        if ms <= 0:
            raise ConfigError(f"{where}: benchmark {key!r} must be > 0 ms, got {ms!r}")
    fixed, yolo = c.benchmarks.get("dl_fixed_ms"), c.benchmarks.get("yolo11n_640_ms")
    if fixed is not None and (yolo is None or fixed >= yolo):
        raise ConfigError(
            f"{where}: benchmarks.dl_fixed_ms ({fixed:g}) is the part of yolo11n_640_ms that "
            "does not scale with the network: it needs yolo11n_640_ms, and must be smaller"
        )
    if c.device is not None:
        check_device(c)
    elif "aruco_vga_ms" not in c.benchmarks:
        raise ConfigError(
            f"{where}: benchmarks need aruco_vga_ms (ms per 640x480 frame; it prices "
            f"classical CV) - or set device to one of {', '.join(DEVICES)}"
        )
    return c


def _parse_rates(raw: Any, where: str) -> tuple:
    """acro_rates: one [centre, max, expo] for every axis, or a mapping by axis."""
    if isinstance(raw, dict):
        unknown = set(raw) - set(RATE_AXES)
        if unknown:
            raise ConfigError(
                f"{where}: acro_rates axes are roll, pitch, yaw; got {sorted(unknown)}"
            )
        rows = [raw.get(a, BF_RATES) for a in RATE_AXES]
    elif (
        isinstance(raw, (list, tuple))
        and len(raw) == 3
        and all(isinstance(r, (list, tuple)) for r in raw)
    ):
        rows = list(raw)
    else:
        rows = [raw] * 3
    out = []
    for axis, row in zip(RATE_AXES, rows, strict=True):
        ok = isinstance(row, (list, tuple)) and len(row) == 3
        ok = ok and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in row)
        if not ok:
            raise ConfigError(f"{where}: acro_rates {axis} must be [centre deg/s, max deg/s, expo]")
        center, top, expo = (float(v) for v in row)
        if not (0 < center <= top <= 1998 and 0 <= expo <= 1):
            raise ConfigError(
                f"{where}: acro_rates {axis}: need 0 < centre <= max <= 1998 deg/s and expo in "
                f"[0, 1], got {list(row)}"
            )
        out.append((center, top, expo))
    return tuple(out)


def _positive(where: str, **values: float) -> None:
    for key, value in values.items():
        if value is None or not value > 0:
            raise ConfigError(f"{where}: '{key}' must be > 0, got {value!r}")


def _parse_frame(raw: dict[str, Any], where: str) -> FrameConfig:
    data = dict(raw)
    data["body_size_mm"] = tuple(data.get("body_size_mm", ()))
    motors = data.get("motors") or ()
    if not isinstance(motors, (list, tuple)):
        raise ConfigError(f"{where}: 'motors' must be a list of {{x_mm, y_mm, spin}}")
    data["motors"] = tuple(_build(MotorPosition, dict(m), f"{where} [motors]") for m in motors)
    frame = _build(FrameConfig, data, where)
    if len(frame.body_size_mm) != 3:
        raise ConfigError(f"{where}: body_size_mm must be [length, width, height]")
    _positive(where, mass_g=frame.mass_g)
    known = ", ".join([*LAYOUTS, CUSTOM_LAYOUT])
    if frame.layout == CUSTOM_LAYOUT:
        if len(frame.motors) < 4:
            # One to three fixed rotors cannot hold all three axes: a tricopter tilts a
            # motor with a servo for yaw, a bicopter tilts both. Not modelled.
            raise ConfigError(
                f"{where}: a custom layout needs at least 4 motors (fixed rotors), got "
                f"{len(frame.motors)}; tricopters and bicopters need tilting motors (servos), "
                "which the simulator does not model"
            )
        for m in frame.motors:
            if m.spin not in ("cw", "ccw"):
                raise ConfigError(f"{where} [motors]: spin must be 'cw' or 'ccw', got {m.spin!r}")
        if frame.arm_length <= 0:
            raise ConfigError(f"{where} [motors]: motors cannot all sit at the centre")
    elif frame.layout in LAYOUTS:
        if frame.motors:
            raise ConfigError(f"{where}: 'motors' is only for layout 'custom'")
        _positive(where, motor_spacing_mm=frame.motor_spacing_mm)
    else:
        raise ConfigError(f"{where}: unknown layout {frame.layout!r} (known: {known})")
    return frame


def parse_profile(raw: dict[str, Any], source: Path | None = None) -> DroneConfig:
    where = str(source) if source else "profile"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: top level must be a mapping")

    frame = _parse_frame(_section(raw, "frame", where), f"{where} [frame]")

    prop = _build(PropellerConfig, _section(raw, "propeller", where), f"{where} [propeller]")
    _positive(f"{where} [propeller]", diameter_in=prop.diameter_in, pitch_in=prop.pitch_in)

    motor = _build(MotorConfig, _section(raw, "motor", where), f"{where} [motor]")
    _positive(
        f"{where} [motor]",
        kv=motor.kv,
        resistance_mohm=motor.resistance_mohm,
        time_constant_ms=motor.time_constant_ms,
    )

    if motor.type not in ("brushless", "brushed"):
        raise ConfigError(f"{where} [motor]: type must be 'brushless' or 'brushed'")
    if motor.max_current_a is not None:
        _positive(f"{where} [motor]", max_current_a=motor.max_current_a)

    esc = _build(ESCConfig, raw.get("esc", {}) or {}, f"{where} [esc]")
    for key in ("current_a", "burst_a"):
        value = getattr(esc, key)
        if value is not None and not value > 0:
            raise ConfigError(f"{where} [esc]: '{key}' must be > 0, got {value!r}")
    if esc.loss_k is not None and not esc.loss_k >= 0:
        raise ConfigError(f"{where} [esc]: 'loss_k' must be >= 0, got {esc.loss_k!r}")
    if esc.update_hz is not None and not esc.update_hz > 0:
        raise ConfigError(f"{where} [esc]: 'update_hz' must be > 0, got {esc.update_hz!r}")

    battery = _build(BatteryConfig, _section(raw, "battery", where), f"{where} [battery]")
    _positive(f"{where} [battery]", cells=battery.cells, capacity_mah=battery.capacity_mah)
    if battery.chemistry not in ("lipo", "liion"):
        raise ConfigError(f"{where} [battery]: chemistry must be 'lipo' or 'liion'")

    def camera_from(key: str) -> CameraConfig:
        cam_raw = dict(_section(raw, key, where))
        cam_raw["resolution"] = tuple(cam_raw.get("resolution", (640, 480)))
        cam = _build(CameraConfig, cam_raw, f"{where} [{key}]")
        _positive(f"{where} [{key}]", fov_deg=cam.fov_deg, fps=cam.fps)
        return cam

    camera = camera_from("camera")
    down_camera = camera_from("down_camera") if raw.get("down_camera") is not None else None

    compute = None
    if raw.get("compute") is not None:
        compute = _build(ComputeConfig, _section(raw, "compute", where), f"{where} [compute]")
        compute = _check_compute(compute, f"{where} [compute]")
    ground = GROUND_STATION
    if raw.get("ground_station") is not None:
        ground = _build(
            ComputeConfig, _section(raw, "ground_station", where), f"{where} [ground_station]"
        )
        ground = _check_compute(ground, f"{where} [ground_station]")
    sensors = _build(SensorsConfig, raw.get("sensors", {}) or {}, f"{where} [sensors]")
    if sensors.velocity_source not in ("gps", "flow", "gps+flow", "none"):
        raise ConfigError(
            f"{where} [sensors]: velocity_source must be 'gps', 'flow', 'gps+flow' or 'none'"
        )
    if "flow" in sensors.velocity_source and sensors.rangefinder_max_m <= 0:
        raise ConfigError(f"{where} [sensors]: optical flow needs a rangefinder_max_m > 0")
    link = _build(LinkConfig, raw.get("link", {}) or {}, f"{where} [link]")
    if link.loss_burst < 1:
        raise ConfigError(f"{where} [link]: loss_burst is a run length in frames, must be >= 1")
    max_loss = link.loss_burst / (link.loss_burst + 1)  # bursts of this mean length
    if not 0 <= link.loss < max_loss:
        raise ConfigError(
            f"{where} [link]: loss must be in [0, {max_loss:.2f}) for loss_burst "
            f"{link.loss_burst:g}, got {link.loss!r}"
        )
    if not 0 <= link.stall_rate <= 1:
        raise ConfigError(f"{where} [link]: stall_rate must be a fraction in [0, 1]")

    components = tuple(
        _build(ComponentConfig, c, f"{where} [components]") for c in raw.get("components", []) or []
    )
    arm = None
    if raw.get("arm") is not None:
        arm = _build(ArmConfig, _section(raw, "arm", where), f"{where} [arm]")
        from drone_sim.physics.arm import check_arm  # (it imports this module)

        check_arm(arm, f"{where} [arm]")
    fc = _build(FlightControllerConfig, raw.get("fc", {}) or {}, f"{where} [fc]")
    fc = dataclasses.replace(fc, acro_rates=_parse_rates(fc.acro_rates, f"{where} [fc]"))
    if fc.land_speed_mps < 0.4:
        # Below 1 m the descent slows to 60 %; it must stay clearly above the landing
        # detector's "not moving" threshold (0.1 m/s), or touchdown is detected late.
        raise ConfigError(f"{where} [fc]: land_speed_mps must be >= 0.4, got {fc.land_speed_mps}")

    return DroneConfig(
        name=str(raw.get("name") or (source.stem if source else "drone")),
        description=str(raw.get("description", "")),
        frame=frame,
        propeller=prop,
        motor=motor,
        battery=battery,
        camera=camera,
        compute=compute,
        components=components,
        fc=fc,
        down_camera=down_camera,
        esc=esc,
        sensors=sensors,
        link=link,
        ground_station=ground,
        source=source,
        arm=arm,
    )


def load_profile(name_or_path: str | Path) -> DroneConfig:
    """Load a profile by file path or by name from the shipped ``drones/`` folder."""
    path = Path(name_or_path)
    if not path.suffix:
        path = PROFILES_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        available = ", ".join(list_profiles()) or "none"
        raise ConfigError(f"profile '{name_or_path}' not found (available: {available})")
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return parse_profile(raw, source=path)


def list_profiles() -> list[str]:
    if not PROFILES_DIR.exists():
        return []
    return sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))
