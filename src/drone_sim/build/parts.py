"""Reference data for the constructor: what shop-listing characteristics mean in physics.

Every number has a source tag:

* ``[DS]`` datasheet, ``[M]`` independent measurement, ``[S]`` seller claim (often
  optimistic), ``[E]`` our estimate / scaling law, ``[B]`` our own bench-data fit
  (docs/propulsion-validation.md).

The constructor never needs a part *name*: it works from characteristics (stator size, kv,
no-load rpm, Rds(on), dropout voltage...). The presets below are shortcuts for parts that
are common in Arduino / electronics shops, so a listing like "IRF520 module" can be looked
up; their characteristics are printed in the report so you can compare with any other part.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---- uncertain values ------------------------------------------------------------------


@dataclass(frozen=True)
class Est:
    """A value with a 1-sigma relative uncertainty (0 = given by the user / measured)."""

    value: float
    rel: float = 0.0
    note: str = "given"

    @property
    def given(self) -> bool:
        return self.rel == 0.0


def given(value: float) -> Est:
    return Est(float(value), 0.0, "given")


# ---- motors ----------------------------------------------------------------------------
# Brushless outrunners. The motor constant Km = Kt / sqrt(R) (N m / sqrt(W)) grows with the
# stator volume d^2 h, ~ volume^0.8 through T-Motor MN2212 KV780 (Km 0.0282 incl. ESC [B]),
# GepRC GR2306 KV2430 (0.0155 [B], 12 % below the line) and Emax RS2205 2300KV (~0.014 [S]).
# R then follows from kv: R = (Kt / Km)^2, Kt = 60 / (2 pi kv).
BRUSHLESS_KM_REF = (0.0282, 22**2 * 12, 0.8)  # Km, volume, exponent
BRUSHLESS_R_REL = 0.30
# Budget clones (the "A2212 1000KV" of every Arduino shop) lose more than the branded motors
# above: the A2212/13T datasheet's own point (APC 10x5 at 10.9 V: 13 A, 7650 rpm) implies
# ~0.18 ohm in the motor + ESC path against 0.115 from Km, and an independent stand test got
# 625 g at 12.75 A with a 1045 where the branded-motor model says ~850 g. [DS]+[M]
BUDGET_R_FACTOR = 1.5
BUDGET_I0_FACTOR = 1.3
# No-load current at the bench voltage: 0.4 A for a 2212 KV780 [B], ~0.5 A for an A2212
# KV1000 [S], 1.0 A for a 2306 KV2430 [B]; I0 ~ kv * sqrt(volume) fits all three within 10 %.
BRUSHLESS_I0_REF = (0.4, 780.0, 22**2 * 12)
BRUSHLESS_I0_REL = 0.35
# Mass ~ volume^0.8: 2212 ~52 g, 2306 ~32 g, 1104 ~6 g [S, several brands].
BRUSHLESS_MASS_REF = (52.0, 22**2 * 12)
BRUSHLESS_MASS_REL = 0.20

# Coreless brushed motors (diameter x length in mm, the "8520" in a listing). Winding
# resistance from the motor constant, Km ~ (can volume)^0.73, through two datasheets:
# Racerstar 8520 (kv 14.5k, R 0.40 ohm) and Chaoli CL-615 (kv 14.9k, R 1.6 ohm) [DS]. The
# Crazyflie 7x16 bench fit (R 1.24 ohm with MOSFET and leads) sits 9 % below the line [B].
# Mass ~ volume: 615 1.8 g, 7x16 2.7 g, 720 3.4 g, 8520 4.9-5.7 g, 1020 7.5 g [S/DS].
# No-load current: 615 95 mA, 716 78 mA, 720 140 mA, 8520 170-200 mA, 1020 180 mA [S/DS].
CORELESS_REF = {
    "vol": 8.5**2 * 20,
    "km": 60.0 / (2 * math.pi * 14500) / math.sqrt(0.40),
    "km_exp": 0.73,
    "mass": 5.1,
    "i0": 0.17,
    "i0_exp": 0.8,
}
CORELESS_R_REL = 0.30
CORELESS_I0_REL = 0.40
CORELESS_MASS_REL = 0.20


def _code(text: str | int | float) -> str:
    """A shop code as typed: lower case, no spaces, Cyrillic look-alikes made Latin
    ('22х12' with a Cyrillic x, '65мм')."""
    s = str(text).strip().lower().replace(" ", "")
    return s.replace("мм", "mm").replace("х", "x").replace("×", "x").replace("*", "x")


def parse_size(text: str | int | float) -> tuple[float, float]:
    """'8520' -> (8.5, 20); '720' -> (7, 20); '0716' / '716' -> (7, 16); '2212' -> (22, 12);
    '22x12' -> (22, 12). A 4-digit coreless code (8520, 1020) is d*10 + length; a 4-digit
    brushless stator code (2212, 2306) is d + h."""
    s = _code(text).replace("mm", "")
    if "x" in s:
        bits = s.split("x")
        try:
            if len(bits) == 2:
                return float(bits[0]), float(bits[1])
        except ValueError:
            pass
        raise ValueError(f"cannot read a motor size from {text!r} (try '8520', '2212' or '22x12')")
    if not s.isdigit():
        raise ValueError(f"cannot read a motor size from {text!r} (try '8520' or '2212')")
    if len(s) == 3:  # 615, 716, 720
        return float(s[0]), float(s[1:])
    if len(s) == 4:
        return float(s[:2]), float(s[2:])
    raise ValueError(f"cannot read a motor size from {text!r} (try '8520' or '2212')")


def coreless_size(text: str | int | float) -> tuple[float, float]:
    """Coreless codes: 8520 = 8.5 x 20 mm, 1020 = 10 x 20, 0820 / 820 = 8 x 20, 615 = 6 x 15."""
    s = _code(text).replace("mm", "")
    if s.isdigit() and len(s) == 4 and s[0] == "0":
        return float(s[1]), float(s[2:])  # 0820 -> 8 x 20, 0716 -> 7 x 16
    if s.isdigit() and len(s) == 4 and s[0] != "1":
        return float(s[:2]) / 10.0, float(s[2:])  # 8520 -> 8.5 x 20
    return parse_size(text)


def km_brushless(d_mm: float, h_mm: float) -> float:
    km, vol, exp = BRUSHLESS_KM_REF
    return km * (d_mm * d_mm * h_mm / vol) ** exp


def km_coreless(d_mm: float, l_mm: float) -> float:
    ref = CORELESS_REF
    return ref["km"] * (d_mm * d_mm * l_mm / ref["vol"]) ** ref["km_exp"]


def resistance_from_km(kv: float, km: float) -> float:
    kt = 60.0 / (2 * math.pi * kv)
    return (kt / km) ** 2


# ---- propellers ------------------------------------------------------------------------


def parse_prop(text: str | int | float) -> tuple[float, float | None]:
    """Shop codes -> (diameter in, pitch in or None). See parse_prop_full."""
    d, p, _ = parse_prop_full(text)
    return d, p


PITCH_RATIO_RANGE = (0.25, 1.6)  # pitch / diameter of real propellers


def parse_prop_full(text: str | int | float) -> tuple[float, float | None, int | None]:
    d, pitch, blades = _parse_prop(text)
    if not d > 0 or (pitch is not None and not pitch > 0):
        raise ValueError(f"propeller {text!r}: diameter and pitch must be above zero")
    lo, hi = PITCH_RATIO_RANGE
    if pitch is not None and not lo <= pitch / d <= hi:
        raise ValueError(
            f"propeller {text!r} reads as {d:g} x {pitch:g} in, which no real propeller is "
            f"(pitch / diameter {pitch / d:.2f}, real ones {lo:g}-{hi:g}): write it as "
            "'diameter x pitch' in inches (e.g. '5x4.5'), or give diameter_mm and pitch_in"
        )
    return d, pitch, blades


def _parse_prop(text: str | int | float) -> tuple[float, float | None, int | None]:
    """Shop codes -> (diameter in, pitch in or None, blades or None).

    '1045' -> 10 x 4.5, '8045' -> 8 x 4.5, '6035' -> 6 x 3.5, '3020' -> 3 x 2.0,
    '9450' -> 9.4 x 5.0 (DJI style), '5x4.5' -> 5 x 4.5, '5.1x4.3x3' -> 3 blades,
    '65mm' -> 2.56 in (pitch unknown), '65' -> 65 mm."""
    bad = ValueError(
        f"cannot read a propeller size from {text!r} (try '1045', '5x4.5x3' or '65mm')"
    )
    s = _code(text).replace('"', "").replace("inch", "")
    try:
        if s.endswith("mm"):
            return float(s[:-2]) / 25.4, None, None
        if "x" in s:
            bits = s.split("x")
            if len(bits) == 2:
                return float(bits[0]), float(bits[1]), None
            if len(bits) == 3:
                blades = float(bits[2])
                if blades != int(blades) or not 2 <= blades <= 8:
                    raise bad
                return float(bits[0]), float(bits[1]), int(blades)
            raise bad
    except ValueError:
        raise bad from None
    if not s.replace(".", "").isdigit():
        raise bad
    if "." in s:
        return float(s), None, None
    if len(s) == 4:
        # The first two digits are the diameter: 10-19 in whole inches (1045 -> 10 x 4.5),
        # otherwise in tenths (3020 -> 3.0 x 2.0, 9450 -> 9.4 x 5.0). Pitch is in tenths.
        d = float(s[:2])
        if d < 10:
            raise bad
        return (d if d < 20 else d / 10.0), float(s[2:]) / 10.0, None
    if len(s) == 2 and int(s) > 20:  # "65" -> 65 mm micro prop
        return float(s) / 25.4, None, None
    if len(s) <= 2:
        return float(s), None, None
    raise bad


def prop_mass_g(diameter_in: float, blades: int) -> Est:
    """Plastic props: 1045 ~ 8-10 g, 5" ~ 4 g, 65 mm ~ 0.5 g, 45 mm ~ 0.3 g [S/M]."""
    return Est(0.075 * diameter_in**2.1 * blades / 2, 0.3, "estimated from diameter")


# Effective propeller coefficients (T = Ct rho n^2 D^4, P = Cp rho n^3 D^5) by size class.
# They are *system* fits from bench data together with the motor model, which is why the
# constructor anchors new builds on the closest bench-calibrated class ([B]).
PROP_CLASSES = (
    # name, max diameter (in), ct, cp, pitch/diameter, blades of the fit, source
    # Micro: 615 / 720 / 8520 coreless motors with 55 mm props, thrust at a measured current
    # (RCGroups tests via the Bitcraze forum) pin Ct / Cp ~ 2.0; level from small-prop data.
    ("micro (< 3 in)", 3.0, 0.11, 0.055, 0.55, 2, "coreless 615/720/8520 + 55 mm tests [M]"),
    ("mini (3-7 in)", 7.5, 0.1738, 0.1022, 4.3 / 5.1, 3, "5.1x4.3x3 + GR2306 bench fit [B]"),
    # Large: cheap ABS "1045"-type props; UIUC static data of 10x4.7 SF props span Ct
    # 0.106-0.137, Cp 0.043-0.058, APC E 10x5 0.095 / 0.037.
    ("large (> 7 in)", 99.0, 0.11, 0.048, 0.45, 2, "UIUC 10-inch static data [M]"),
)
PROP_REL = (0.10, 0.12)  # ct, cp uncertainty within a class [E]


def prop_coefficients(diameter_in: float, pitch_in: float | None, blades: int):
    """(ct Est, cp Est, class name). Pitch scaling: Ct ~ (P/D)^0.6, Cp ~ (P/D)^1.3 [E],
    blades: Ct ~ B^0.6, Cp ~ B^0.8 [E] relative to the blade count of the fit."""
    cls = next(c for c in PROP_CLASSES if diameter_in <= c[1])
    name, _, ct, cp, pd_ref, ref_blades, src = cls
    pd = pd_ref if pitch_in is None else pitch_in / diameter_in
    rel_ct, rel_cp = PROP_REL
    if pitch_in is None:
        rel_ct, rel_cp = rel_ct + 0.08, rel_cp + 0.12
    k_ct = (pd / pd_ref) ** 0.6 * (blades / ref_blades) ** 0.6
    k_cp = (pd / pd_ref) ** 1.3 * (blades / ref_blades) ** 0.8
    return (
        Est(ct * k_ct, rel_ct, f"{name} class, {src}"),
        Est(cp * k_cp, rel_cp, f"{name} class, {src}"),
        name,
    )


# ---- motor drivers / ESCs --------------------------------------------------------------


@dataclass(frozen=True)
class DriverPreset:
    kind: str  # "mosfet" | "h_bridge" | "esc"
    label: str
    max_current_a: float  # continuous, per motor
    rds_on_mohm: float | None = None  # at the gate / supply voltage it is used with
    rds_at_v: float | None = None  # gate voltage (MOSFET) or supply (bridge) of that Rds
    gate_threshold_max_v: float | None = None  # Vgs(th) max (MOSFET)
    drop_v: float | None = None  # bipolar bridges: voltage lost at ~1 A
    min_supply_v: float | None = None
    max_supply_v: float | None = None
    peak_a: float | None = None
    cells: tuple[int, int] | None = None  # ESC
    signal: str | None = None  # ESC input: "pwm50", "pwm400", "oneshot", "dshot"
    bec_v: float | None = None
    bec_a: float | None = None
    mass_g: float = 0.5
    source: str = ""


DRIVERS: dict[str, DriverPreset] = {
    "ao3400": DriverPreset(
        "mosfet",
        "AO3400A logic-level N-MOSFET (SOT-23)",
        5.7,
        rds_on_mohm=48,
        rds_at_v=2.5,
        gate_threshold_max_v=1.45,
        mass_g=0.1,
        source="[DS] aosmd.com AO3400A: 32 mOhm @4.5 V, 48 @2.5 V max; clones 20-59",
    ),
    "si2302": DriverPreset(
        "mosfet",
        "Si2302 logic-level N-MOSFET (SOT-23)",
        2.6,
        rds_on_mohm=75,
        rds_at_v=2.5,
        gate_threshold_max_v=1.2,
        mass_g=0.1,
        source="[DS] Vishay Si2302CDS: 57 mOhm @4.5 V, 75 @2.5 V, 2.6 A",
    ),
    "irlz44n": DriverPreset(
        "mosfet",
        "IRLZ44N logic-level MOSFET (TO-220)",
        10.0,
        rds_on_mohm=35,
        rds_at_v=4.0,
        gate_threshold_max_v=2.0,
        mass_g=2.0,
        source="[DS] 25 mOhm @5 V, 35 @4 V; not specified at 3.3 V",
    ),
    "irf520_module": DriverPreset(
        "mosfet",
        "IRF520 MOSFET module (standard-level gate)",
        1.0,
        rds_on_mohm=270,
        rds_at_v=10.0,
        gate_threshold_max_v=4.0,
        mass_g=4.0,
        source="[DS] vishay IRF520: Vgs(th) 2-4 V, 0.27 ohm only at 10 V; [S] ~1 A at 3.3 V",
    ),
    "l298n": DriverPreset(
        "h_bridge",
        "L298N module (bipolar H-bridge)",
        2.0,
        drop_v=2.5,
        min_supply_v=4.8,
        max_supply_v=46,
        mass_g=26,
        source="[DS] ST L298: 1.8-3.2 V lost at 1 A, logic needs 4.5-7 V",
    ),
    "l9110s": DriverPreset(
        "h_bridge",
        "L9110S module",
        0.8,
        drop_v=1.0,
        min_supply_v=2.5,
        max_supply_v=12,
        peak_a=1.5,
        mass_g=2,
        source="[DS] 0.8 A continuous, 1.5 A peak, ~1 V lost at 0.5 A",
    ),
    "tb6612": DriverPreset(
        "h_bridge",
        "TB6612FNG module",
        1.2,
        rds_on_mohm=500,
        rds_at_v=5.0,
        min_supply_v=2.5,
        max_supply_v=13.5,
        peak_a=3.2,
        mass_g=2,
        source="[DS] Toshiba: 1.2 A at VM >= 4.5 V, ~0.4 A below; 0.5 ohm high+low side",
    ),
    "drv8833": DriverPreset(
        "h_bridge",
        "DRV8833 module",
        1.5,
        rds_on_mohm=450,
        rds_at_v=3.7,
        min_supply_v=2.7,
        max_supply_v=10.8,
        peak_a=2.0,
        mass_g=1.5,
        source="[DS] TI SLVSAR1: 360 mOhm @5 V (more at 1S), 1.5 A rms, 2 A peak",
    ),
    "mx1508": DriverPreset(
        "h_bridge",
        "MX1508 module",
        1.5,
        rds_on_mohm=600,
        rds_at_v=3.7,
        min_supply_v=2.0,
        max_supply_v=6.5,
        peak_a=2.5,
        mass_g=1.5,
        source="[S] 2-6.5 V, 1.5 A; Rds not published, 0.6 ohm assumed [E]",
    ),
    "esc_30a": DriverPreset(
        "esc",
        "30 A brushless ESC (SimonK class, BEC 5 V 2 A)",
        30.0,
        peak_a=40.0,
        cells=(2, 3),
        signal="pwm400",
        bec_v=5.0,
        bec_a=2.0,
        mass_g=25.0,
        source="[S] 30 A / 40 A 10 s, 2-3S, BEC 5 V 2 A, 22-28 g; SimonK: PWM only",
    ),
    "esc_20a": DriverPreset(
        "esc",
        "20 A brushless ESC (BEC 5 V 2 A)",
        20.0,
        peak_a=25.0,
        cells=(2, 3),
        signal="pwm400",
        bec_v=5.0,
        bec_a=2.0,
        mass_g=20.0,
        source="[S] typical 20 A listing",
    ),
    "esc_blheli_s_30a": DriverPreset(
        "esc",
        "30 A BLHeli_S ESC (DShot, no BEC)",
        30.0,
        peak_a=40.0,
        cells=(2, 4),
        signal="dshot",
        mass_g=8.0,
        source="[DS] BLHeli_S manual: PWM/OneShot/DShot; [S] 30 A, 2-4S",
    ),
}

ESC_UPDATE_HZ = {"pwm50": 50.0, "pwm400": 400.0, "oneshot": 1000.0, "dshot": None}


# ---- flight-controller boards, regulators, IMUs ----------------------------------------


@dataclass(frozen=True)
class BoardPreset:
    label: str
    mass_g: float
    pwm_channels: int  # LEDC channels for motor PWM
    avg_power_w: float  # running a flight loop with Wi-Fi on
    peak_a: float  # 3.3 V rail: Wi-Fi TX peak (datasheet) + IMU + margin
    firmware: str
    regulator: str  # what the usual board carries
    source: str = ""
    # A pin map that keeps off the pins the chip needs at boot (strapping), the flash and
    # PSRAM pins, input-only pins and the USB / console UART, from Espressif's datasheets.
    # Battery voltage goes to an ADC1 pin: ADC2 cannot be read while Wi-Fi is on. Not tried
    # on a board yet: check it against your board's own pinout.
    pins: tuple[tuple[str, str], ...] = ()
    avoid: tuple[tuple[str, str], ...] = ()  # (pins, why) - why is a key of PIN_REASONS


BOARDS: dict[str, BoardPreset] = {
    "esp32_devkit": BoardPreset(
        "ESP32 DevKit / NodeMCU-32 (38-pin)",
        9.0,
        16,
        0.5,
        0.45,
        "esp-fc, ESP-Drone",
        "ams1117",
        "[DS] ESP32: VDD 3.0-3.6 V, TX 240 mA, RF calibration up to 500 mA; mass [E]",
        pins=(
            ("motors", "25, 26, 27, 33"),
            ("IMU I2C SDA / SCL", "21 / 22"),
            ("battery voltage (ADC1)", "34"),
            ("receiver (UART2 RX)", "16"),
        ),
        avoid=(
            ("0, 2, 5, 12, 15", "strapping"),
            ("6-11", "flash"),
            ("34-39", "input_only"),
            ("1, 3", "uart0"),
        ),
    ),
    "esp32_s3_devkit": BoardPreset(
        "ESP32-S3 DevKitC",
        9.0,
        8,
        0.5,
        0.4,
        "esp-fc, ESP-Drone",
        "ams1117",
        "[DS] ESP32-S3: TX up to 340 mA; mass [E]",
        pins=(
            ("motors", "4, 5, 6, 7"),
            ("IMU I2C SDA / SCL", "8 / 9"),
            ("battery voltage (ADC1)", "1"),
            ("receiver (UART1 RX)", "18"),
        ),
        avoid=(
            ("0, 3, 45, 46", "strapping"),
            ("26-32", "flash"),
            ("33-37", "psram"),
            ("19, 20", "usb"),
            ("43, 44", "uart0"),
        ),
    ),
    "esp32_s3_mini": BoardPreset(
        "ESP32-S3 SuperMini",
        2.5,
        8,
        0.5,
        0.4,
        "esp-fc",
        "me6211",
        "[DS] ESP32-S3; board mass and regulator [E] (check the chip on yours)",
        pins=(
            ("motors", "4, 5, 6, 7"),
            ("IMU I2C SDA / SCL", "8 / 9"),
            ("battery voltage (ADC1)", "1"),
            ("receiver (UART1 RX)", "13"),
        ),
        avoid=(("0, 3, 45, 46", "strapping"), ("19, 20", "usb"), ("43, 44", "uart0")),
    ),
    "esp32_c3_mini": BoardPreset(
        "ESP32-C3 SuperMini",
        2.0,
        6,
        0.4,
        0.35,
        "esp-fc (experimental on C3)",
        "me6211",
        "[DS] ESP32-C3: 6 LEDC channels; esp-fc support experimental",
        pins=(
            ("motors", "3, 4, 5, 6"),
            ("IMU I2C SDA / SCL", "7 / 10"),
            ("battery voltage (ADC1)", "0"),
            ("receiver (UART RX)", "20"),
        ),
        avoid=(("2, 8, 9", "strapping"), ("18, 19", "usb"), ("11-17", "flash")),
    ),
}
CELL_FULL_V = 4.2  # a charged LiPo / Li-ion cell
PIN_REASONS = {
    "strapping": (
        "read at boot: a pull-up / pull-down or a load there stops it booting",
        "читаются при загрузке: подтяжка или нагрузка на них мешает загрузиться",
    ),
    "flash": ("wired to the flash chip", "заняты флеш-памятью"),
    "psram": (
        "wired to the octal PSRAM (N8R8 / N16R8 modules)",
        "заняты PSRAM (модули N8R8 / N16R8)",
    ),
    "input_only": (
        "input only: fine for the battery ADC, not for motors or I2C",
        "только вход: годятся для АЦП батареи, но не для моторов и I2C",
    ),
    "usb": ("USB D- / D+", "USB D- / D+"),
    "uart0": ("the USB serial console (TX / RX)", "консоль USB-UART (TX / RX)"),
}
# ESP32 ADC with 11-12 dB attenuation is linear up to ~2.45 V (classic) - 2.9 V (S3) [DS]:
# a divider that brings a full pack to this or below.
ADC_MAX_V = 2.4
E12_KOHM = (10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82, 100, 120, 150, 180, 220)
# Connector ratings: continuous A, burst A [S AMASS ratings; JST-PH 2 A per contact].
CONNECTORS = (
    ("JST-PH 2.0", 2.0, 3.0),
    ("XT30", 15.0, 30.0),
    ("XT60", 30.0, 60.0),
    ("XT90", 45.0, 90.0),
)
# Silicone hook-up wire on a short run: continuous amps by AWG [E, hobby / chassis-wiring
# tables; bursts of ~1.5x are fine for seconds].
WIRE_AWG_A = ((26, 3.0), (24, 5.0), (22, 7.0), (20, 11.0), (18, 16.0), (16, 22.0),
              (14, 32.0), (12, 41.0), (10, 55.0))  # fmt: skip
WIRE_BURST = 1.5


def divider_kohm(cells: int) -> tuple[int, int]:
    """(top, bottom) kOhm of a battery-voltage divider: 100 k on top (more from 8S up), the
    largest E12 bottom that keeps a full pack at or under ADC_MAX_V."""
    full = CELL_FULL_V * cells
    for top in (100, 220, 470, 1000):
        ok = [r for r in E12_KOHM if full * r / (top + r) <= ADC_MAX_V]
        if ok:
            # (From 8S no E12 value fitted under 100 k and it fell back to 10 k: 3 V.)
            return top, max(ok)
    raise ValueError(f"no divider for {cells} cells")


def connector_for(cont_a: float, burst_a: float) -> str | None:
    """The smallest connector whose ratings cover the hover (continuous) and full-throttle
    (burst) currents; None above an XT90."""
    for name, cont, burst in CONNECTORS:
        if cont >= cont_a and burst >= burst_a:
            return name
    return None


def wire_awg(cont_a: float, burst_a: float) -> int:
    """The thinnest AWG that carries ``cont_a`` and ``burst_a`` in bursts."""
    need = max(cont_a, burst_a / WIRE_BURST)
    for awg, amps in WIRE_AWG_A:
        if amps >= need:
            return awg
    return WIRE_AWG_A[-1][0]


# A linear regulator in SOT-223 / SOT-23 on a small board with no heatsink: about this
# much heat lifts it towards its thermal shutdown [E from ~60-100 K/W on 1-2 cm2 copper].
LINEAR_HEAT_WARN_W = 0.5
LINEAR_HEAT_FAIL_W = 1.0
ESP32_BROWNOUT_V = 2.43  # default brownout level 0, +-0.05, chip to chip [DS ESP-IDF]
ESP32_MIN_V = 3.0  # datasheet minimum supply; below it flash / Wi-Fi may fail [DS]


@dataclass(frozen=True)
class RegulatorPreset:
    label: str
    dropout_v: float  # at the reference current
    at_a: float
    max_a: float
    resistive: bool  # True: dropout ~ current (CMOS LDO); False: ~constant (AMS1117)
    source: str = ""
    max_in_v: float = 6.0  # absolute maximum input voltage
    linear: bool = True  # burns (Vin - 3.3 V) x current as heat

    def dropout(self, current_a: float) -> float:
        if self.resistive:
            return self.dropout_v * current_a / self.at_a
        return self.dropout_v


REGULATORS: dict[str, RegulatorPreset] = {
    "ams1117": RegulatorPreset(
        "AMS1117-3.3 (most DevKits)",
        1.1,
        1.0,
        1.0,
        False,
        "[DS] 1.1 V typ / 1.3 V max dropout; forums: needs ~4.4 V in; Vin max 15 V",
        max_in_v=15.0,
    ),
    "me6211": RegulatorPreset(
        "ME6211 low-dropout",
        0.10,
        0.10,
        0.5,
        True,
        "[DS] 100 mV at 100 mA, 500 mA, Vin max 6.5 V",
        max_in_v=6.5,
    ),
    "rt9080": RegulatorPreset(
        "RT9080 low-dropout",
        0.31,
        0.6,
        0.6,
        True,
        "[DS] 0.31 V at 600 mA, Vin max 6 V",
        max_in_v=6.0,
    ),
    "ht7333": RegulatorPreset(
        "HT7333 low-dropout",
        0.09,
        0.04,
        0.25,
        True,
        "[DS] 90 mV at 40 mA, 250 mA max, Vin max 12 V",
        max_in_v=12.0,
    ),
    "xc6206": RegulatorPreset(
        "XC6206-3.3",
        0.29,
        0.1,
        0.2,
        True,
        "[DS] 290 mV at 100 mA, 200 mA max, Vin max 6 V",
        max_in_v=6.0,
    ),
    "buck_boost": RegulatorPreset(
        "buck-boost 3.3 V module",
        0.0,
        1.0,
        1.0,
        False,
        "[E] holds 3.3 V from ~2.5 V input (e.g. TPS63020 class: Vin 1.8-5.5 V)",
        max_in_v=5.5,
        linear=False,
    ),
    "buck_boost_wide": RegulatorPreset(
        "buck-boost 3.3 V module, wide input",
        0.0,
        1.0,
        1.0,
        False,
        "[DS] Pololu S7V8F3 class: Vin 2.7-11.8 V, 1 A",
        max_in_v=11.8,
        linear=False,
    ),
}

IMUS: dict[str, tuple[str, float]] = {
    "mpu6050": ("MPU6050 (GY-521 board)", 2.0),
    "mpu6500": ("MPU6500", 1.5),
    "mpu9250": ("MPU9250 (GY-9250 board, MPU6500 + magnetometer)", 2.0),
    "icm42688": ("ICM-42688-P", 1.0),
    "bmi160": ("BMI160", 1.0),
    "none": ("no IMU", 0.0),
}

# ---- batteries -------------------------------------------------------------------------
LIPO_G_PER_WH = 6.6  # 3S 2200 (24.4 Wh) ~176 g, 1S 300 mAh ~8 g [S, several brands]
LIPO_IR_MOHM_AH = 30.0  # per-cell mOhm x Ah: 3S 2200 <=18 mOhm/cell [S], 1S 300 ~60 mOhm [B]
# Per cell format: mass, resistance incl. welds / holder [E], and the most any real cell of
# that size holds ("9900 mAh" no-name 18650s measure 240-1100 mAh [M]).
LIION_CELLS = {
    "18650": {"mass_g": 46.0, "ir_mohm": 40.0, "max_mah": 3600.0},  # [DS] 25R 45 g, VTC6 3000
    "21700": {"mass_g": 70.0, "ir_mohm": 30.0, "max_mah": 5100.0},  # [DS] 50S / P50B 5000, ~70 g
}
GADGET_LIPO_C = 2.0  # pouch cells sold for gadgets: ~1-2 C, not rated for motors [E]
# What a LiPo really gives without puffing, whatever the label says: budget packs labelled
# 60-120C measure ~15-35C continuous on a discharge test (the label is a sales figure, from
# a 1-2 s burst at best). Above this the constructor counts this, not the label. [E]
LIPO_REAL_C_MAX = 30.0

# ---- frames ----------------------------------------------------------------------------
# Typical bare-frame mass at 250 mm wheelbase, scaled by (wheelbase / 250)^1.6 [E]:
# DJI F450 glass-fibre ~282 g; 5" carbon ~100 g; 100 mm printed micro ~15-25 g.
FRAME_MASS_250 = {
    "carbon": 100.0,
    "glassfiber": 110.0,
    "pla": 100.0,
    "plywood": 130.0,
    "aluminium": 150.0,
    "pcb": 60.0,
}
FRAME_MASS_REL = 0.40
