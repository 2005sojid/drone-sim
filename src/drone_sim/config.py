"""Drone profiles: a YAML description of the airframe, parsed into typed dataclasses.

Everything hardware-specific lives here. The physics, the flight controller and the
calculator read only these dataclasses, so swapping a motor or a battery is a YAML edit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

INCH = 0.0254
G = 9.81
RHO_AIR = 1.225  # kg/m^3, sea level, 15 C

# Repository-level folder with the shipped profiles (src/drone_sim/../../drones).
PROFILES_DIR = Path(__file__).resolve().parents[2] / "drones"


class ConfigError(ValueError):
    """Raised when a drone profile is missing a field or has an impossible value."""


@dataclass(frozen=True)
class FrameConfig:
    layout: str  # only "quad_x" for now
    motor_spacing_mm: float  # diagonal motor-to-motor distance ("wheelbase")
    body_size_mm: tuple[float, float, float]  # length (x), width (y), height (z)
    leg_height_mm: float
    mass_g: float  # bare frame: plates, arms, screws, standoffs

    @property
    def arm_length(self) -> float:
        """Distance from the centre to a motor axis, metres."""
        return self.motor_spacing_mm / 2000.0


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
    resistance_mohm: float  # winding + ESC resistance
    no_load_current_a: float
    time_constant_ms: float  # how fast rpm follows a throttle change
    mass_g: float
    type: str = "brushless"  # "brushless" or "brushed": same DC-motor maths, cosmetic label
    diameter_mm: float | None = None  # visual only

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
class BatteryConfig:
    cells: int
    capacity_mah: float
    internal_resistance_mohm: float  # whole pack
    mass_g: float
    c_rating: float | None = None

    @property
    def capacity_ah(self) -> float:
        return self.capacity_mah / 1000.0

    @property
    def max_current_a(self) -> float | None:
        return None if self.c_rating is None else self.c_rating * self.capacity_ah


@dataclass(frozen=True)
class ComputeConfig:
    name: str
    mass_g: float
    power_w: float


@dataclass(frozen=True)
class CameraConfig:
    name: str
    mass_g: float
    tilt_deg: float  # 0 = horizon, +up (FPV uptilt), -90 = straight down
    fov_deg: float  # horizontal field of view
    resolution: tuple[int, int]  # width, height
    power_w: float = 0.0

    @property
    def vertical_fov_deg(self) -> float:
        w, h = self.resolution
        half = math.radians(self.fov_deg) / 2
        return math.degrees(2 * math.atan(math.tan(half) * h / w))


@dataclass(frozen=True)
class ComponentConfig:
    name: str
    mass_g: float
    power_w: float = 0.0


@dataclass(frozen=True)
class FlightControllerConfig:
    """Pilot-facing limits. Control gains are derived from the airframe (see fc.gains)."""

    max_angle_deg: float = 35.0
    max_yaw_rate_dps: float = 200.0
    max_climb_mps: float = 3.0
    max_descent_mps: float = 2.0
    takeoff_altitude_m: float = 1.5
    land_speed_mps: float = 0.6
    idle_throttle: float = 0.05
    # Optional manual overrides of the auto-derived gains, e.g. {"rate_kp": 20.0}.
    gains: dict[str, float] = field(default_factory=dict)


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
    source: Path | None = None

    motor_count: int = 4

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
        if self.compute is not None:
            items.append((f"compute ({self.compute.name})", self.compute.mass_g))
        items.extend((c.name, c.mass_g) for c in self.components)
        return items

    @property
    def mass_kg(self) -> float:
        return sum(m for _, m in self.mass_breakdown_g()) / 1000.0

    @property
    def avionics_power_w(self) -> float:
        """Everything that is not a motor: compute, camera, FC, receiver, VTX..."""
        total = self.camera.power_w + sum(c.power_w for c in self.components)
        if self.compute is not None:
            total += self.compute.power_w
        return total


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


def _positive(where: str, **values: float) -> None:
    for key, value in values.items():
        if value is None or not value > 0:
            raise ConfigError(f"{where}: '{key}' must be > 0, got {value!r}")


def parse_profile(raw: dict[str, Any], source: Path | None = None) -> DroneConfig:
    where = str(source) if source else "profile"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: top level must be a mapping")

    frame_raw = dict(_section(raw, "frame", where))
    frame_raw["body_size_mm"] = tuple(frame_raw.get("body_size_mm", ()))
    frame = _build(FrameConfig, frame_raw, f"{where} [frame]")
    if frame.layout != "quad_x":
        raise ConfigError(
            f"{where} [frame]: only layout 'quad_x' is supported, got {frame.layout!r}"
        )
    if len(frame.body_size_mm) != 3:
        raise ConfigError(f"{where} [frame]: body_size_mm must be [length, width, height]")
    _positive(f"{where} [frame]", motor_spacing_mm=frame.motor_spacing_mm, mass_g=frame.mass_g)

    prop = _build(PropellerConfig, _section(raw, "propeller", where), f"{where} [propeller]")
    _positive(f"{where} [propeller]", diameter_in=prop.diameter_in, pitch_in=prop.pitch_in)

    motor = _build(MotorConfig, _section(raw, "motor", where), f"{where} [motor]")
    _positive(
        f"{where} [motor]",
        kv=motor.kv,
        resistance_mohm=motor.resistance_mohm,
        time_constant_ms=motor.time_constant_ms,
    )

    battery = _build(BatteryConfig, _section(raw, "battery", where), f"{where} [battery]")
    _positive(f"{where} [battery]", cells=battery.cells, capacity_mah=battery.capacity_mah)

    cam_raw = dict(_section(raw, "camera", where))
    cam_raw["resolution"] = tuple(cam_raw.get("resolution", (640, 480)))
    camera = _build(CameraConfig, cam_raw, f"{where} [camera]")

    compute = None
    if raw.get("compute") is not None:
        compute = _build(ComputeConfig, _section(raw, "compute", where), f"{where} [compute]")

    components = tuple(
        _build(ComponentConfig, c, f"{where} [components]") for c in raw.get("components", []) or []
    )
    fc = _build(FlightControllerConfig, raw.get("fc", {}) or {}, f"{where} [fc]")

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
        source=source,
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
