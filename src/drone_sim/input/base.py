"""Common types for pilot input devices."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from drone_sim.fc.controller import DIRECT_THROTTLE_MODES, FlightMode, Sticks


class Command(Enum):
    ARM_TOGGLE = auto()
    ARM = auto()
    DISARM = auto()
    TAKEOFF = auto()
    LAND = auto()
    MODE_NEXT = auto()
    MODE_ANGLE = auto()
    MODE_ALT_HOLD = auto()
    MODE_ACRO = auto()
    MODE_LOITER = auto()
    RC_OUTAGE = auto()  # the radio goes quiet for a moment: see what the failsafe does
    RESET = auto()
    CAMERA = auto()
    INSET = auto()  # what the small picture shows
    PAUSE = auto()
    HELP = auto()
    MISSION = auto()  # start / stop the autonomous mission (precision landing)
    HUD_MODE = auto()  # full / minimal / no HUD
    FULLSCREEN = auto()
    QUIT = auto()


@dataclass
class FlightContext:
    """What an input device may need to know to interpret its sticks."""

    mode: FlightMode
    armed: bool
    airborne: bool
    hover_throttle: float = 0.5  # the throttle stick that hovers (ACRO: depends on the drone)

    @property
    def direct_throttle(self) -> bool:
        """The throttle stick sets the motors' power (ANGLE, ACRO), not a climb rate."""
        return self.mode in DIRECT_THROTTLE_MODES


class InputSource:
    """Base class. ``read`` is called once per rendered frame."""

    name = "input"
    #: True when the throttle stick springs back to centre (keyboard, gamepad).
    #: In ANGLE and ACRO such devices integrate the throttle instead of using it directly.
    self_centering_throttle = True

    def read(self, dt: float, ctx: FlightContext) -> tuple[Sticks, list[Command]]:
        raise NotImplementedError

    def handle_event(self, event) -> list[Command]:  # pragma: no cover - default no-op
        return []

    def describe(self) -> str:
        return self.name


class ThrottleIntegrator:
    """Turns a self-centring stick into an absolute throttle for ANGLE and ACRO.

    Push up to add throttle, down to remove it, let go to keep it. A mode switch in the air
    starts it at hover (ANGLE: 0.5; ACRO: wherever this drone hovers).
    """

    def __init__(self, rate: float = 0.6) -> None:
        self.rate = rate
        self.value = 0.0
        self._last_mode: FlightMode | None = None
        self._last_armed = False

    def update(self, stick: float, dt: float, ctx: FlightContext) -> float:
        if ctx.mode is not self._last_mode or ctx.armed != self._last_armed:
            # Entering ANGLE / ACRO in the air: start at hover so the drone does not drop.
            self.value = ctx.hover_throttle if (ctx.airborne and ctx.armed) else 0.0
        self._last_mode, self._last_armed = ctx.mode, ctx.armed
        self.value = min(max(self.value + stick * self.rate * dt, 0.0), 1.0)
        return self.value


def apply_deadzone(value: float, deadzone: float) -> float:
    if abs(value) <= deadzone:
        return 0.0
    sign = 1.0 if value > 0 else -1.0
    return sign * (abs(value) - deadzone) / (1.0 - deadzone)
