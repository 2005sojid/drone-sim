"""Keyboard as a "Mode 2" transmitter.

    left stick  : W/S = throttle (climb / descend), A/D = yaw
    right stick : arrow keys = pitch / roll
    Shift       : precision (half stick deflection)

The keyboard also provides the global commands (arm, modes, camera, ...) whatever device
is used for the sticks.
"""

from __future__ import annotations

import pygame

from drone_sim.fc.controller import Sticks
from drone_sim.input.base import Command, FlightContext, InputSource, ThrottleIntegrator

KEY_COMMANDS = {
    pygame.K_RETURN: Command.ARM_TOGGLE,
    pygame.K_KP_ENTER: Command.ARM_TOGGLE,
    pygame.K_t: Command.TAKEOFF,
    pygame.K_l: Command.LAND,
    pygame.K_m: Command.MODE_NEXT,
    pygame.K_1: Command.MODE_ANGLE,
    pygame.K_2: Command.MODE_ALT_HOLD,
    pygame.K_3: Command.MODE_ACRO,
    pygame.K_4: Command.MODE_LOITER,
    pygame.K_r: Command.RESET,
    pygame.K_g: Command.MISSION,
    pygame.K_f: Command.RC_OUTAGE,
    pygame.K_c: Command.CAMERA,
    pygame.K_v: Command.INSET,
    pygame.K_TAB: Command.HUD_MODE,
    pygame.K_F11: Command.FULLSCREEN,
    pygame.K_p: Command.PAUSE,
    pygame.K_h: Command.HELP,
    pygame.K_F1: Command.HELP,
    pygame.K_ESCAPE: Command.QUIT,
}

HELP_LINES = [
    ("W / S", "throttle: climb / descend"),
    ("A / D", "yaw left / right"),
    ("Arrows", "pitch / roll (fly in that direction)"),
    ("Shift", "precision: half stick"),
    ("Enter", "arm / disarm motors"),
    ("T / L", "auto takeoff / auto land"),
    ("G", "precision landing on the marker (any stick = take over)"),
    ("M, 1-4", "next mode; ANGLE, ALT_HOLD, ACRO, LOITER"),
    ("F", "radio test: no signal for 2 s (failsafe)"),
    ("C", "main view: chase, FPV, pilot"),
    ("V", "small picture: auto, FPV, chase, pilot, down camera, off"),
    ("Tab", "HUD: full, minimal, off"),
    ("F11", "fullscreen"),
    ("R", "reset drone"),
    ("P", "pause"),
    ("H", "this help"),
    ("Esc", "quit"),
]


class _SmoothAxis:
    """Keys are on/off; real sticks are not. Ramp towards the target."""

    def __init__(self, rise: float = 5.0, fall: float = 8.0) -> None:
        self.value = 0.0
        self.rise, self.fall = rise, fall

    def update(self, target: float, dt: float) -> float:
        rate = self.rise if abs(target) > abs(self.value) else self.fall
        step = rate * dt
        if abs(target - self.value) <= step:
            self.value = target
        else:
            self.value += step if target > self.value else -step
        return self.value


class KeyboardInput(InputSource):
    name = "keyboard"

    def __init__(self) -> None:
        self.roll, self.pitch, self.yaw = _SmoothAxis(), _SmoothAxis(), _SmoothAxis()
        self.climb = _SmoothAxis(rise=6.0, fall=10.0)
        self.integrator = ThrottleIntegrator()

    def handle_event(self, event) -> list[Command]:
        if event.type == pygame.KEYDOWN and event.key in KEY_COMMANDS:
            return [KEY_COMMANDS[event.key]]
        return []

    def read(self, dt: float, ctx: FlightContext) -> tuple[Sticks, list[Command]]:
        keys = pygame.key.get_pressed()
        mods = pygame.key.get_mods()
        scale = 0.5 if mods & pygame.KMOD_SHIFT else 1.0

        def axis(pos: int, neg: int) -> float:
            return (1.0 if keys[pos] else 0.0) - (1.0 if keys[neg] else 0.0)

        roll = self.roll.update(axis(pygame.K_RIGHT, pygame.K_LEFT) * scale, dt)
        pitch = self.pitch.update(axis(pygame.K_UP, pygame.K_DOWN) * scale, dt)
        yaw = self.yaw.update(axis(pygame.K_d, pygame.K_a) * scale, dt)
        climb = self.climb.update(axis(pygame.K_w, pygame.K_s) * scale, dt)
        throttle = self.throttle_from_climb(climb, dt, ctx)
        return Sticks(roll=roll, pitch=pitch, yaw=yaw, throttle=throttle), []

    def throttle_from_climb(self, climb: float, dt: float, ctx: FlightContext) -> float:
        if ctx.direct_throttle:
            return self.integrator.update(climb, dt, ctx)
        self.integrator.update(0.0, dt, ctx)  # keep its mode tracking current
        return 0.5 + 0.5 * climb
