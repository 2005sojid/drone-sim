"""A build spec: the drone as a shopping list of *characteristics*, not part names.

Everything a shop listing or a kitchen scale tells you goes in; whatever is missing is
estimated (with an uncertainty) by ``drone_sim.build.assemble``. See builds/*.yaml.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from drone_sim.build import parts
from drone_sim.config import CUSTOM_LAYOUT, LAYOUTS, ConfigError

BUILDS_DIR = Path(__file__).resolve().parents[3] / "builds"


@dataclass(frozen=True)
class FrameSpec:
    layout: str = "quad_x"
    motor_spacing_mm: float | None = None  # diagonal, motor shaft to motor shaft
    motors: tuple[dict, ...] = ()  # custom layout: [{x_mm, y_mm, spin}]
    mass_g: float | None = None  # weigh it; estimated from size and material otherwise
    material: str = "pla"  # carbon, glassfiber, pla, plywood, aluminium, pcb
    body_size_mm: tuple[float, float, float] | None = None
    leg_height_mm: float | None = None


@dataclass(frozen=True)
class MotorSpec:
    type: str  # "brushed" (coreless) or "brushless"
    size: str | None = None  # coreless "8520" (8.5 x 20 mm) / brushless stator "2212"
    kv: float | None = None  # brushless listings give kv
    voltage_v: float | None = None  # coreless listings: rated voltage ...
    no_load_rpm: float | None = None  # ... and no-load rpm at that voltage
    no_load_current_a: float | None = None
    stall_current_a: float | None = None  # at voltage_v; gives the resistance
    resistance_mohm: float | None = None
    mass_g: float | None = None
    max_current_a: float | None = None
    # "budget" (no-name / Arduino-shop clone, the default) or "branded" (T-Motor, Emax...):
    # clones have noticeably higher losses (parts.BUDGET_R_FACTOR).
    quality: str = "budget"


@dataclass(frozen=True)
class PropSpec:
    size: str | None = None  # "1045", "6035", "5x4.5", "5.1x4.3x3" (3 blades), "65mm"
    diameter_mm: float | None = None
    pitch_in: float | None = None
    blades: int | None = None  # 2 unless given here or in the size code
    mass_g: float | None = None
    ct: float | None = None  # bench-measured coefficients, if you have them
    cp: float | None = None


@dataclass(frozen=True)
class BatterySpec:
    cells: int  # in series ("3S" = 3)
    capacity_mah: float  # of one cell (= the pack for a LiPo labelled "3S 1500 mAh")
    chemistry: str = "lipo"  # "lipo" or "liion" (18650 / 21700)
    cell_size: str = "18650"  # Li-ion cell format: "18650" or "21700"
    parallel: int = 1  # cells in parallel (18650 packs: "2S2P" -> cells 2, parallel 2)
    c_rating: float | None = None  # LiPo continuous C rating
    cell_max_current_a: float | None = None  # Li-ion cells are rated in amps
    internal_resistance_mohm: float | None = None  # whole pack, as a charger measures it
    mass_g: float | None = None


@dataclass(frozen=True)
class DriverSpec:
    """Motor drivers: MOSFETs / H-bridges for brushed motors, ESCs for brushless ones."""

    type: str | None = None  # "mosfet", "h_bridge" or "esc"
    preset: str | None = None  # a key of parts.DRIVERS ("ao3400", "esc_30a", ...)
    max_current_a: float | None = None
    peak_current_a: float | None = None
    rds_on_mohm: float | None = None  # MOSFET / bridge on-resistance ...
    rds_at_v: float | None = None  # ... at this gate (MOSFET) or supply (bridge) voltage
    gate_threshold_max_v: float | None = None  # MOSFET Vgs(th) maximum
    drop_v: float | None = None  # bipolar bridges (L298N): voltage lost
    min_supply_v: float | None = None
    max_supply_v: float | None = None
    flyback_diode: bool | None = None  # across each brushed motor
    cells: tuple[int, int] | None = None  # ESC: allowed cell counts, e.g. [2, 3]
    signal: str | None = None  # ESC input: pwm50, pwm400, oneshot, dshot
    bec_v: float | None = None
    bec_a: float | None = None
    mass_g: float | None = None  # per motor


@dataclass(frozen=True)
class ControllerSpec:
    board: str = "esp32_devkit"  # a key of parts.BOARDS
    mass_g: float | None = None
    regulator: str | None = None  # parts.REGULATORS key; the board's own one by default
    powered_from: str = "battery"  # "battery" (through the regulator) or "bec" (ESC 5 V)
    imu: str = "mpu6050"
    baro: bool = False  # a barometer (BMP280...): altitude hold
    rangefinder_max_m: float = 0.0  # VL53L1X etc.: altitude hold near the ground
    optical_flow: bool = False  # PMW3901 etc.: position hold indoors (needs a rangefinder)
    gps: bool = False
    capacitor_uf: float = 0.0  # bulk capacitor on the controller's supply
    soft_mounted: bool = False  # IMU / board on vibration dampers


@dataclass(frozen=True)
class Extra:
    name: str
    mass_g: float
    power_w: float = 0.0
    price_usd: float = 0.0


@dataclass(frozen=True)
class BuildSpec:
    name: str
    frame: FrameSpec
    motor: MotorSpec
    propeller: PropSpec
    battery: BatterySpec
    driver: DriverSpec
    controller: ControllerSpec = field(default_factory=ControllerSpec)
    extras: tuple[Extra, ...] = ()
    description: str = ""
    budget_usd: float | None = None
    wiring_mass_g: float | None = None
    source: Path | None = None


# Plausible ranges, in each field's own unit: a value outside is a typo or a wrong unit.
_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "FrameSpec": {
        "motor_spacing_mm": (30, 2500),
        "mass_g": (0.5, 20000),
        "body_size_mm": (5, 1000),
        "leg_height_mm": (0, 500),
    },
    "MotorSpec": {
        "kv": (50, 100000),
        "voltage_v": (0.5, 60),
        "no_load_rpm": (500, 150000),
        "no_load_current_a": (0.001, 20),
        "stall_current_a": (0.05, 500),
        "resistance_mohm": (1, 50000),
        "mass_g": (0.3, 2000),
        "max_current_a": (0.05, 300),
    },
    "PropSpec": {
        "diameter_mm": (15, 1500),
        "pitch_in": (0.3, 30),
        "blades": (2, 8),
        "mass_g": (0.05, 500),
        "ct": (0.01, 0.5),
        "cp": (0.005, 0.5),
    },
    "BatterySpec": {
        "cells": (1, 14),
        "capacity_mah": (20, 100000),
        "parallel": (1, 20),
        "c_rating": (0.5, 300),
        "cell_max_current_a": (0.1, 100),
        "internal_resistance_mohm": (0.5, 10000),
        "mass_g": (1, 20000),
    },
    "DriverSpec": {
        "max_current_a": (0.05, 300),
        "peak_current_a": (0.05, 500),
        "rds_on_mohm": (0.1, 50000),
        "rds_at_v": (0.5, 20),
        "gate_threshold_max_v": (0.3, 10),
        "drop_v": (0, 10),
        "min_supply_v": (0, 60),
        "max_supply_v": (1, 100),
        "bec_v": (3, 12),
        "bec_a": (0.1, 20),
        "mass_g": (0, 500),
    },
    "ControllerSpec": {
        "mass_g": (0.1, 1000),
        "rangefinder_max_m": (0, 50),
        "capacitor_uf": (0, 100000),
    },
    "Extra": {"mass_g": (0, 10000), "power_w": (0, 1000), "price_usd": (0, 100000)},
    "BuildSpec": {"budget_usd": (0, 1e6), "wiring_mass_g": (0, 5000)},
}


# Keys whose values are names: matched without regard to case or surrounding spaces.
_NAME_KEYS = (
    "layout",
    "material",
    "type",
    "quality",
    "chemistry",
    "preset",
    "signal",
    "board",
    "regulator",
    "powered_from",
    "imu",
    "cell_size",
)
_NUMBER = re.compile(r"^\s*([-+]?(?:\d+(?:[.,]\d+)?|[.,]\d+))\s*(.*?)\s*$")
_THOUSANDS = re.compile(r"^\s*[-+]?[1-9]\d{0,2},\d{3}(?:\D|$)")
_TRUE = {"true", "yes", "y", "1", "on", "да"}
_FALSE = {"false", "no", "n", "0", "off", "нет"}

# Units a value may carry, by the field name's suffix, as factors to the field's own unit.
_UNITS: tuple[tuple[str, dict[str, float]], ...] = (
    ("_mohm", {"mohm": 1, "mω": 1, "мом": 1, "ohm": 1000, "ω": 1000, "ом": 1000}),
    (
        "_mah",
        {"mah": 1, "ma·h": 1, "ма·ч": 1, "мач": 1, "мач.": 1, "ah": 1000, "а·ч": 1000, "ач": 1000},
    ),
    ("_mm", {"mm": 1, "мм": 1, "cm": 10, "см": 10, "m": 1000, "м": 1000}),
    ("_ms", {"ms": 1, "мс": 1, "s": 1000, "с": 1000}),
    ("_uf", {"uf": 1, "µf": 1, "μf": 1, "мкф": 1}),
    ("_usd", {"usd": 1, "$": 1}),
    ("_in", {"in": 1, '"': 1, "inch": 1, "дюйм": 1}),
    ("_g", {"g": 1, "г": 1, "gr": 1, "гр": 1, "kg": 1000, "кг": 1000}),
    ("_v", {"v": 1, "в": 1, "mv": 0.001, "мв": 0.001}),
    ("_a", {"a": 1, "а": 1, "ma": 0.001, "ма": 0.001}),
    ("_w", {"w": 1, "вт": 1, "mw": 0.001, "мвт": 0.001}),
    ("_m", {"m": 1, "м": 1, "cm": 0.01, "см": 0.01, "mm": 0.001, "мм": 0.001}),
)
_KEY_UNITS: dict[str, dict[str, float]] = {
    "kv": {"kv": 1, "кв": 1, "rpm/v": 1, "об/мин/в": 1},
    "no_load_rpm": {"rpm": 1, "об/мин": 1},
    "c_rating": {"c": 1, "с": 1},  # Latin or Cyrillic C
    "cells": {"s": 1},
    "parallel": {"p": 1},
}


def _units_for(key: str) -> dict[str, float]:
    if key in _KEY_UNITS:
        return _KEY_UNITS[key]
    for suffix, units in _UNITS:
        if key.endswith(suffix):
            return units
    return {}


def _number(value: Any, kind: type, where: str, key: str):
    """25, "25", "25C", "1.1 kg", "40 cm", "1.5Ah" -> a number in the field's own unit.

    The unit must fit the field (a mass in g / kg, a length in mm / cm / m, ...); a comma
    is a decimal comma ("3,7"), but "50,000" is refused as ambiguous."""
    if isinstance(value, bool):
        raise ConfigError(f"{where}: {key} must be a number, got {value!r}")
    if isinstance(value, (int, float)):
        x = float(value)
        if not math.isfinite(x):
            raise ConfigError(f"{where}: {key} must be a number, got {value!r}")
    else:
        text = str(value)
        if _THOUSANDS.match(text):
            raise ConfigError(
                f"{where}: {key} = {value!r} is ambiguous (thousands or a decimal comma?): "
                "write it without separators, e.g. 50000 or 3.7"
            )
        m = _NUMBER.match(text)
        if not m:
            raise ConfigError(f"{where}: {key} must be a number, got {value!r}")
        x = float(m.group(1).replace(",", "."))
        raw_unit = m.group(2).strip().replace(" ", "")
        unit = raw_unit.lower()
        if raw_unit[:1] in ("M", "М") and unit[1:] in ("ω", "ohm", "ом"):
            unit = "megaohm"  # not milliohm: refused below
        if unit:
            units = _units_for(key)
            if unit not in units:
                fits = ", ".join(sorted({u for u in units if u.isascii()})) or "a plain number"
                raise ConfigError(
                    f"{where}: {key} = {value!r}: unit {m.group(2)!r} does not fit ({fits})"
                )
            x *= units[unit]
    if kind is int:
        if x != int(x):
            raise ConfigError(f"{where}: {key} must be a whole number, got {value!r}")
        return int(x)
    return x


def _check_range(cls_name: str, key: str, x: float, where: str) -> None:
    lo, hi = _RANGES.get(cls_name, {}).get(key, (None, None))
    if lo is not None and not lo <= x <= hi:
        raise ConfigError(
            f"{where}: {key} = {x:g} is outside the plausible range {lo:g}-{hi:g}: a typo or a "
            "wrong unit?"
        )


def _cell_range(value: Any, where: str) -> tuple[int, int]:
    """ESC cell range: 3, "3S", "2-4S", [2, 4], [3]."""
    if isinstance(value, str) and re.search(r"\d\s*[-–]\s*\d", value):
        bits = re.split(r"\s*[-–]\s*", value.strip())
    elif isinstance(value, (list, tuple)):
        bits = list(value)
    else:
        bits = [value]
    if not 1 <= len(bits) <= 2:
        raise ConfigError(f'{where}: cells is the ESC\'s cell range, e.g. [2, 4] or "2-4S"')
    nums = sorted(_number(b, int, where, "cells") for b in bits)
    if nums[0] < 1 or nums[-1] > 14:
        raise ConfigError(f"{where}: cells {value!r} is outside 1-14S")
    return nums[0], nums[-1]


def _coerce(cls, data: dict[str, Any], where: str) -> None:
    for f in fields(cls):
        key, ann = f.name, str(f.type)
        if key not in data or data[key] is None:
            continue
        value = data[key]
        if key in _NAME_KEYS and isinstance(value, str):
            data[key] = value.strip().lower()
        elif ann.startswith("float"):
            data[key] = _number(value, float, where, key)
            _check_range(cls.__name__, key, data[key], where)
        elif ann.startswith("int"):
            data[key] = _number(value, int, where, key)
            _check_range(cls.__name__, key, data[key], where)
        elif ann.startswith("bool") and not isinstance(value, bool):
            text = str(value).strip().lower()
            if text not in _TRUE | _FALSE:
                raise ConfigError(f"{where}: {key} must be true or false, got {value!r}")
            data[key] = text in _TRUE
        elif ann.startswith("str") and not isinstance(value, str):
            data[key] = str(value)


def _make(cls, raw: Any, where: str):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {', '.join(sorted(unknown))} "
            f"(known: {', '.join(sorted(known))})"
        )
    data = dict(raw)
    body = data.get("body_size_mm")
    if body is not None:
        if isinstance(body, str):
            body = re.split(r"\s*[x×х*]\s*", body.strip().lower())
            unit = re.search(r"[^\d.,\s]+\s*$", body[-1])
            if unit and not any(re.search(r"[^\d.,\s]", b) for b in body[:-1]):
                body = [*(b + unit.group() for b in body[:-1]), body[-1]]
        if not isinstance(body, (list, tuple)) or len(body) != 3:
            raise ConfigError(
                f"{where}: body_size_mm is [length, width, height], e.g. [110, 90, 40]"
            )
        data["body_size_mm"] = tuple(_number(v, float, where, "body_size_mm") for v in body)
        for v in data["body_size_mm"]:
            _check_range(cls.__name__, "body_size_mm", v, where)
    if cls is DriverSpec and data.get("cells") is not None:  # the ESC's cell range
        data["cells"] = _cell_range(data["cells"], where)
    if "motors" in data:
        if data["motors"] is not None and not isinstance(data["motors"], (list, tuple)):
            raise ConfigError(
                f"{where}: motors is a list: motors: [{{x_mm: 60, y_mm: -50, spin: cw}}, ...]"
            )
        data["motors"] = tuple(data["motors"] or ())
    _coerce(cls, data, where)
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"{where}: {exc}") from None


def _check_name(value: str | None, known, where: str, what: str) -> None:
    if value is not None and value not in known:
        raise ConfigError(f"{where}: unknown {what} {value!r} (known: {', '.join(known)})")


MAX_MOTOR_OFFSET_MM = 1500.0


def _custom_motors(motors: tuple, where: str) -> tuple[dict, ...]:
    if not motors:
        raise ConfigError(
            f"{where}: a custom layout lists its motors: "
            "motors: [{x_mm: 60, y_mm: -50, spin: cw}, ...]"
        )
    out = []
    for i, m in enumerate(motors, 1):
        if not isinstance(m, dict) or not {"x_mm", "y_mm", "spin"} <= set(m):
            raise ConfigError(f"{where}: motor {i} needs x_mm, y_mm and spin (cw / ccw), got {m!r}")
        spin = str(m["spin"]).strip().lower()
        if spin not in ("cw", "ccw"):
            raise ConfigError(f"{where}: motor {i}: spin must be cw or ccw, got {m['spin']!r}")
        x = _number(m["x_mm"], float, where, f"motor {i} x_mm")
        y = _number(m["y_mm"], float, where, f"motor {i} y_mm")
        if max(abs(x), abs(y)) > MAX_MOTOR_OFFSET_MM:
            raise ConfigError(
                f"{where}: motor {i} at ({x:g}, {y:g}) mm is more than "
                f"{MAX_MOTOR_OFFSET_MM / 1000:g} m from the centre: a typo or a wrong unit?"
            )
        out.append({"x_mm": x, "y_mm": y, "spin": spin})
    if max(math.hypot(m["x_mm"], m["y_mm"]) for m in out) < 15:
        raise ConfigError(
            f"{where}: motor positions are millimetres from the centre of the frame; "
            "all of them are within 15 mm of it"
        )
    if len(out) < 4:
        raise ConfigError(
            f"{where}: {len(out)} motors: at least 4 are needed (a tricopter needs a tilting "
            "servo, which is not modelled)"
        )
    return tuple(out)


_RESERVED = {"con", "prn", "aux", "nul"} | {f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10)}


def _file_name(name: str) -> str:
    """The build's name doubles as the profile's file name: keep it a plain one."""
    safe = re.sub(r"[^\w.-]+", "_", name.strip()).strip("._") or "build"
    if safe.split(".")[0].lower() in _RESERVED:
        safe = f"{safe}_build"
    return safe[:80]


def _top_number(raw: dict[str, Any], key: str, where: str) -> float | None:
    if raw.get(key) is None:
        return None
    x = _number(raw[key], float, where, key)
    _check_range("BuildSpec", key, x, where)
    return x


def parse_build(raw: dict[str, Any], source: Path | None = None) -> BuildSpec:
    where = str(source) if source else "build"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: top level must be a mapping")
    for key in ("frame", "motor", "propeller", "battery"):
        if not isinstance(raw.get(key), dict):
            raise ConfigError(f"{where}: section '{key}' is missing")
    frame = _make(FrameSpec, raw["frame"], f"{where} [frame]")
    motor = _make(MotorSpec, raw["motor"], f"{where} [motor]")
    prop = _make(PropSpec, raw["propeller"], f"{where} [propeller]")
    battery = _make(BatterySpec, raw["battery"], f"{where} [battery]")
    driver = _make(DriverSpec, raw.get("driver"), f"{where} [driver]")
    controller = _make(ControllerSpec, raw.get("controller"), f"{where} [controller]")
    if raw.get("extras") is not None and not isinstance(raw["extras"], list):
        raise ConfigError(
            f"{where}: extras is a list: extras: [{{name: camera, mass_g: 3, power_w: 0.5}}]"
        )
    extras = tuple(_make(Extra, e, f"{where} [extras]") for e in raw.get("extras") or ())
    known_top = {
        "name",
        "description",
        "frame",
        "motor",
        "propeller",
        "battery",
        "driver",
        "controller",
        "extras",
        "budget_usd",
        "wiring_mass_g",
    }
    unknown = set(raw) - known_top
    if unknown:
        raise ConfigError(f"{where}: unknown section(s) {', '.join(sorted(unknown))}")

    if frame.layout not in LAYOUTS and frame.layout != CUSTOM_LAYOUT:
        known = ", ".join([*LAYOUTS, CUSTOM_LAYOUT])
        raise ConfigError(f"{where} [frame]: unknown layout {frame.layout!r} (known: {known})")
    if frame.layout == CUSTOM_LAYOUT:
        frame = dataclasses.replace(frame, motors=_custom_motors(frame.motors, f"{where} [frame]"))
    elif frame.motors:
        raise ConfigError(
            f"{where} [frame]: a motors list is only for layout: custom (it is {frame.layout})"
        )
    elif frame.motor_spacing_mm is None or frame.motor_spacing_mm <= 0:
        raise ConfigError(
            f"{where} [frame]: give motor_spacing_mm, the diagonal from motor shaft to motor "
            "shaft (or use layout: custom with motor positions)"
        )
    _check_name(frame.material, list(parts.FRAME_MASS_250), f"{where} [frame]", "material")
    if motor.type not in ("brushed", "brushless"):
        raise ConfigError(f"{where} [motor]: type must be 'brushed' or 'brushless'")
    if motor.quality not in ("budget", "branded"):
        raise ConfigError(f"{where} [motor]: quality must be 'budget' or 'branded'")
    if motor.type == "brushless" and motor.kv is None:
        raise ConfigError(f"{where} [motor]: a brushless motor needs its kv (from the listing)")
    if motor.type == "brushed" and motor.kv is None and not (motor.voltage_v and motor.no_load_rpm):
        raise ConfigError(
            f"{where} [motor]: a coreless motor needs voltage_v and no_load_rpm (from the "
            "listing, e.g. '3.7 V, 46000 rpm'), or its kv"
        )
    if motor.size is None and (motor.resistance_mohm is None or motor.mass_g is None):
        raise ConfigError(
            f"{where} [motor]: give the size ('8520', '2212') or resistance_mohm and mass_g"
        )
    if prop.size is None and prop.diameter_mm is None:
        raise ConfigError(f"{where} [propeller]: give size ('1045', '65mm') or diameter_mm")
    code_blades = None
    d_in, pitch = (prop.diameter_mm / 25.4 if prop.diameter_mm else None), prop.pitch_in
    if prop.size is not None:
        try:
            code_d, code_pitch, code_blades = parts.parse_prop_full(prop.size)
        except ValueError as exc:
            raise ConfigError(f"{where} [propeller]: {exc}") from None
        lo, hi = _RANGES["PropSpec"]["diameter_mm"]
        if not lo <= code_d * 25.4 <= hi:
            raise ConfigError(
                f"{where} [propeller]: size {prop.size!r} reads as a {code_d:g} in "
                f"({code_d * 25.4:.0f} mm) propeller: the code is in inches; for millimetres "
                "write '127mm' or give diameter_mm"
            )
        for name, given, from_code in (
            ("diameter_mm", d_in, code_d),
            ("pitch_in", pitch, code_pitch),
        ):
            if given is not None and from_code is not None and abs(given / from_code - 1) > 0.1:
                raise ConfigError(
                    f"{where} [propeller]: size {prop.size!r} and {name} disagree: give one of them"
                )
        d_in = code_d
        pitch = pitch if pitch is not None else code_pitch
    lo_r, hi_r = parts.PITCH_RATIO_RANGE
    if d_in and pitch is not None and not lo_r <= pitch / d_in <= hi_r:
        raise ConfigError(
            f"{where} [propeller]: pitch {pitch:g} in on a {d_in:g} in propeller is no real "
            f"propeller (pitch / diameter {pitch / d_in:.2f}, real ones {lo_r:g}-{hi_r:g})"
        )
    blades = prop.blades or code_blades or 2
    if blades < 2:
        raise ConfigError(f"{where} [propeller]: blades must be 2 or more")
    prop = dataclasses.replace(prop, blades=blades)
    if motor.size is not None:
        try:
            if motor.type == "brushed":
                d, h = parts.coreless_size(motor.size)
                ok = 3 <= d <= 14 and 5 <= h <= 40
            else:
                d, h = parts.parse_size(motor.size)
                ok = 8 <= d <= 80 and 2 <= h <= 50
        except ValueError as exc:
            raise ConfigError(f"{where} [motor]: {exc}") from None
        if not ok:
            raise ConfigError(
                f"{where} [motor]: size {motor.size!r} reads as {d:g} x {h:g} mm, which is not a "
                f'{motor.type} motor. Put the code in quotes (size: "0716"): YAML reads an '
                "unquoted number with a leading 0 as octal"
            )
    if battery.chemistry not in ("lipo", "liion"):
        raise ConfigError(f"{where} [battery]: chemistry must be 'lipo' or 'liion'")
    if battery.cells < 1 or battery.parallel < 1 or battery.capacity_mah <= 0:
        raise ConfigError(f"{where} [battery]: cells, parallel and capacity_mah must be > 0")
    _check_name(battery.cell_size, list(parts.LIION_CELLS), f"{where} [battery]", "cell_size")
    if battery.chemistry == "liion" and battery.c_rating is not None:
        raise ConfigError(
            f"{where} [battery]: Li-ion cells are rated in amps, not C: give "
            "cell_max_current_a (e.g. 20 for a Samsung 25R) instead of c_rating"
        )
    if battery.chemistry == "lipo" and battery.cell_max_current_a is not None:
        raise ConfigError(
            f"{where} [battery]: cell_max_current_a is for Li-ion cells; a LiPo gives c_rating"
        )
    if driver.type is None and driver.preset is None:
        raise ConfigError(
            f"{where} [driver]: say how the motors are driven: type mosfet / h_bridge / esc "
            "with its characteristics, or a preset"
        )
    _check_name(driver.preset, list(parts.DRIVERS), f"{where} [driver]", "preset")
    _check_name(driver.type, ["mosfet", "h_bridge", "esc"], f"{where} [driver]", "type")
    _check_name(driver.signal, list(parts.ESC_UPDATE_HZ), f"{where} [driver]", "signal")
    if driver.preset is None and driver.max_current_a is None:
        raise ConfigError(
            f"{where} [driver]: give max_current_a, the driver's continuous current rating "
            "(the '30A' on an ESC label)"
        )
    if controller.powered_from not in ("battery", "bec"):
        raise ConfigError(f"{where} [controller]: powered_from must be 'battery' or 'bec'")
    _check_name(controller.board, list(parts.BOARDS), f"{where} [controller]", "board")
    _check_name(controller.regulator, list(parts.REGULATORS), f"{where} [controller]", "regulator")
    _check_name(controller.imu, list(parts.IMUS), f"{where} [controller]", "imu")
    if controller.rangefinder_max_m is not None and 0 < controller.rangefinder_max_m < 0.3:
        raise ConfigError(
            f"{where} [controller]: rangefinder_max_m = {controller.rangefinder_max_m:g} m: "
            "even a VL53L0X reaches ~1.2 m (0 = no rangefinder)"
        )
    return BuildSpec(
        name=_file_name(str(raw.get("name") or (source.stem if source else "build"))),
        description=str(raw.get("description", "")),
        frame=frame,
        motor=motor,
        propeller=prop,
        battery=battery,
        driver=driver,
        controller=controller,
        extras=extras,
        budget_usd=_top_number(raw, "budget_usd", where),
        wiring_mass_g=_top_number(raw, "wiring_mass_g", where),
        source=source,
    )


def load_build(name_or_path: str | Path) -> BuildSpec:
    path = Path(name_or_path)
    if path.is_dir():
        raise ConfigError(f"{path} is a folder: give a build file, e.g. builds/my_drone.yaml")
    if not path.suffix:
        path = BUILDS_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        names = ", ".join(sorted(p.stem for p in BUILDS_DIR.glob("*.yaml"))) or "none"
        raise ConfigError(f"build '{name_or_path}' not found (examples: {names})")
    data = path.read_bytes()
    try:
        if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
            text = data.decode("utf-16")  # Notepad's "Unicode"
        else:
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("cp1251")  # Windows Notepad with Russian comments
    except UnicodeDecodeError:
        raise ConfigError(
            f"{path}: cannot read the text encoding: save the file as UTF-8"
        ) from None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        hint = " (indent with spaces, not tabs)" if "\t" in text else ""
        raise ConfigError(f"{path}: not valid YAML{hint}: {exc}") from None
    return parse_build(raw, source=path)
