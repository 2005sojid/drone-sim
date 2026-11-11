"""Gamepads and real RC transmitters connected over USB.

* Gamepads (Xbox, PlayStation, ...) are read through SDL's GameController API, which
  gives the same button layout for every brand. Mode 2 layout.
* RC transmitters (RadioMaster, Jumper, FrSky... running EdgeTX/OpenTX) show up as a plain
  USB joystick with one axis per channel. The default map is AETR + arm on CH5 + mode on
  CH6, which is the EdgeTX default; override it with a YAML file if yours differs
  (``drone-sim joystick`` prints the live axes so you can find out).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import pygame
import yaml

from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.input.base import (
    Command,
    FlightContext,
    InputSource,
    ThrottleIntegrator,
    apply_deadzone,
)

try:  # pygame-ce ships the SDL2 GameController bindings here
    from pygame._sdl2 import controller as sdl_controller
except ImportError:  # pragma: no cover
    sdl_controller = None


class GamepadInput(InputSource):
    name = "gamepad"
    DEADZONE = 0.08
    BUTTONS: ClassVar[dict[int, Command]] = {
        pygame.CONTROLLER_BUTTON_A: Command.ARM_TOGGLE,
        pygame.CONTROLLER_BUTTON_Y: Command.TAKEOFF,
        pygame.CONTROLLER_BUTTON_B: Command.LAND,
        pygame.CONTROLLER_BUTTON_X: Command.MODE_NEXT,
        pygame.CONTROLLER_BUTTON_RIGHTSHOULDER: Command.CAMERA,
        pygame.CONTROLLER_BUTTON_BACK: Command.RESET,
        pygame.CONTROLLER_BUTTON_START: Command.PAUSE,
        pygame.CONTROLLER_BUTTON_LEFTSHOULDER: Command.MISSION,
        pygame.CONTROLLER_BUTTON_LEFTSTICK: Command.MODE_ACRO,  # press the left stick in
    }

    def __init__(self, pad) -> None:
        self.pad = pad
        self.integrator = ThrottleIntegrator()
        self._pressed: set[int] = set()

    def describe(self) -> str:
        try:
            return f"gamepad: {self.pad.name}"
        except Exception:
            return "gamepad"

    def _axis(self, axis: int) -> float:
        return apply_deadzone(self.pad.get_axis(axis) / 32767.0, self.DEADZONE)

    def read(self, dt: float, ctx: FlightContext) -> tuple[Sticks, list[Command]]:
        commands = []
        for button, cmd in self.BUTTONS.items():
            down = bool(self.pad.get_button(button))
            if down and button not in self._pressed:
                commands.append(cmd)
                self._pressed.add(button)
            elif not down:
                self._pressed.discard(button)

        climb = -self._axis(pygame.CONTROLLER_AXIS_LEFTY)
        if ctx.direct_throttle:
            throttle = self.integrator.update(climb, dt, ctx)
        else:
            self.integrator.update(0.0, dt, ctx)
            throttle = 0.5 + 0.5 * climb
        sticks = Sticks(
            roll=self._axis(pygame.CONTROLLER_AXIS_RIGHTX),
            pitch=-self._axis(pygame.CONTROLLER_AXIS_RIGHTY),
            yaw=self._axis(pygame.CONTROLLER_AXIS_LEFTX),
            throttle=throttle,
        )
        return sticks, commands


MODE_COMMANDS = {
    FlightMode.ANGLE: Command.MODE_ANGLE,
    FlightMode.ALT_HOLD: Command.MODE_ALT_HOLD,
    FlightMode.ACRO: Command.MODE_ACRO,
    FlightMode.LOITER: Command.MODE_LOITER,
}


@dataclass
class RcMap:
    """Which joystick axis carries which channel. Axis values are -1..1."""

    roll: int = 0
    pitch: int = 1
    throttle: int = 2
    yaw: int = 3
    arm: int | None = 4
    mode: int | None = 5
    invert: list[str] = field(default_factory=list)  # e.g. ["pitch"]
    deadzone: float = 0.02
    # The mode switch, low / middle / high. Up is LOITER (ALT_HOLD on a drone without GPS
    # or flow) unless you put ACRO there: on a 2-position switch "up" must not drop a
    # beginner into a mode that does not level.
    modes: list[str] = field(default_factory=lambda: ["ANGLE", "ALT_HOLD", "LOITER"])

    def __post_init__(self) -> None:
        names = [m.value for m in MODE_COMMANDS]
        if len(self.modes) != 3 or any(str(m).upper() not in names for m in self.modes):
            raise ValueError(f"modes: three of {', '.join(names)} (switch low, middle, high)")
        self.modes = [str(m).upper() for m in self.modes]

    @classmethod
    def load(cls, path: str | Path) -> RcMap:
        with Path(path).open(encoding="utf-8") as fh:
            return cls(**(yaml.safe_load(fh) or {}))


class RcTransmitterInput(InputSource):
    name = "rc"
    self_centering_throttle = False

    def __init__(self, joystick, mapping: RcMap | None = None) -> None:
        self.js = joystick
        self.map = mapping or RcMap()
        self._arm_state: bool | None = None
        self._mode_state: FlightMode | None = None

    def describe(self) -> str:
        try:
            return f"RC transmitter: {self.js.get_name()}"
        except Exception:
            return "RC transmitter"

    def _raw(self, axis: int | None) -> float | None:
        if axis is None or axis >= self.js.get_numaxes():
            return None
        return float(self.js.get_axis(axis))

    def _channel(self, name: str) -> float:
        value = self._raw(getattr(self.map, name)) or 0.0
        return -value if name in self.map.invert else value

    def read(self, dt: float, ctx: FlightContext) -> tuple[Sticks, list[Command]]:
        dz = self.map.deadzone
        sticks = Sticks(
            roll=apply_deadzone(self._channel("roll"), dz),
            pitch=apply_deadzone(self._channel("pitch"), dz),
            yaw=apply_deadzone(self._channel("yaw"), dz),
            throttle=(self._channel("throttle") + 1.0) / 2.0,
        )
        commands: list[Command] = []

        arm_raw = self._raw(self.map.arm)
        if arm_raw is not None:
            arm = (-arm_raw if "arm" in self.map.invert else arm_raw) > 0.5
            if self._arm_state is not None and arm != self._arm_state:
                commands.append(Command.ARM if arm else Command.DISARM)
            self._arm_state = arm

        mode_raw = self._raw(self.map.mode)
        if mode_raw is not None:
            value = -mode_raw if "mode" in self.map.invert else mode_raw
            mode = mode_from_switch(value, self.map.modes)
            if mode != self._mode_state:
                commands.append(MODE_COMMANDS[mode])
            self._mode_state = mode
        return sticks, commands


def mode_from_switch(value: float, modes=("ANGLE", "ALT_HOLD", "LOITER")) -> FlightMode:
    """The mode channel (-1..1): low, middle or high, and the mode set for it."""
    pos = 0 if value < -0.33 else (1 if value < 0.33 else 2)
    return FlightMode(modes[pos])


def detect_devices() -> list[InputSource]:
    """Every connected gamepad / transmitter, gamepads first."""
    pygame.joystick.init()
    found: list[InputSource] = []
    if sdl_controller is not None:
        sdl_controller.init()
    for i in range(pygame.joystick.get_count()):
        if sdl_controller is not None and sdl_controller.is_controller(i):
            found.append(GamepadInput(sdl_controller.Controller(i)))
        else:
            js = pygame.joystick.Joystick(i)
            js.init()
            found.append(RcTransmitterInput(js))
    found.sort(key=lambda s: 0 if isinstance(s, GamepadInput) else 1)
    return found
