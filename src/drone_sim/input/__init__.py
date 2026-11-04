"""Pilot input devices: keyboard, gamepad, USB RC transmitter, scripted."""

from drone_sim.input.base import Command, FlightContext, InputSource
from drone_sim.input.joystick import GamepadInput, RcMap, RcTransmitterInput, detect_devices
from drone_sim.input.keyboard import HELP_LINES, KeyboardInput
from drone_sim.input.scripted import ScriptedInput, Segment, demo_flight

__all__ = [
    "HELP_LINES",
    "Command",
    "FlightContext",
    "GamepadInput",
    "InputSource",
    "KeyboardInput",
    "RcMap",
    "RcTransmitterInput",
    "ScriptedInput",
    "Segment",
    "demo_flight",
    "detect_devices",
]
