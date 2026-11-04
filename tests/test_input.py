import pygame
import pytest

from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.input.base import Command, FlightContext, ThrottleIntegrator, apply_deadzone
from drone_sim.input.joystick import GamepadInput, RcMap, RcTransmitterInput
from drone_sim.input.keyboard import _SmoothAxis
from drone_sim.input.scripted import ScriptedInput, Segment, demo_flight

ALT = FlightContext(FlightMode.ALT_HOLD, armed=True, airborne=True)
ANGLE_AIR = FlightContext(FlightMode.ANGLE, armed=True, airborne=True)


class FakeJoystick:
    def __init__(self, axes):
        self.axes = list(axes)

    def get_numaxes(self):
        return len(self.axes)

    def get_axis(self, i):
        return self.axes[i]

    def get_name(self):
        return "FakeTX"


class FakePad:
    name = "FakePad"

    def __init__(self):
        self.axes = {}
        self.buttons = set()

    def get_axis(self, a):
        return self.axes.get(a, 0)

    def get_button(self, b):
        return b in self.buttons


def test_deadzone():
    assert apply_deadzone(0.05, 0.1) == 0.0
    assert apply_deadzone(1.0, 0.1) == pytest.approx(1.0)
    assert apply_deadzone(-0.55, 0.1) == pytest.approx(-0.5)


def test_smooth_axis_ramps():
    ax = _SmoothAxis(rise=5, fall=8)
    assert ax.update(1.0, 0.1) == pytest.approx(0.5)
    assert ax.update(1.0, 0.1) == pytest.approx(1.0)
    assert ax.update(0.0, 0.1) == pytest.approx(0.2)


def test_throttle_integrator_starts_at_hover_in_the_air():
    ti = ThrottleIntegrator(rate=0.5)
    assert ti.update(0.0, 0.01, ANGLE_AIR) == pytest.approx(0.5)
    assert ti.update(1.0, 0.2, ANGLE_AIR) == pytest.approx(0.6)
    on_ground = FlightContext(FlightMode.ANGLE, armed=False, airborne=False)
    assert ti.update(0.0, 0.01, on_ground) == 0.0


def test_rc_default_map_and_arm_switch():
    js = FakeJoystick([0.5, -0.2, -1.0, 0.0, -1.0, 1.0])
    rc = RcTransmitterInput(js)
    sticks, cmds = rc.read(0.02, ALT)
    assert sticks.roll == pytest.approx(0.5, abs=0.02)
    assert sticks.throttle == pytest.approx(0.0)
    assert cmds == [Command.MODE_ALT_HOLD]  # first read reports the mode switch position
    js.axes[4] = 1.0  # flip the arm switch
    js.axes[2] = 0.0
    sticks, cmds = rc.read(0.02, ALT)
    assert Command.ARM in cmds
    assert sticks.throttle == pytest.approx(0.5)
    js.axes[4] = -1.0
    _, cmds = rc.read(0.02, ALT)
    assert Command.DISARM in cmds


def test_rc_inversion():
    rc = RcTransmitterInput(
        FakeJoystick([0, 0.6, 0, 0]), RcMap(invert=["pitch"], arm=None, mode=None)
    )
    sticks, cmds = rc.read(0.02, ALT)
    assert sticks.pitch < 0
    assert cmds == []


def test_gamepad_mode2_and_button_edges():
    pad = FakePad()
    pad.axes[pygame.CONTROLLER_AXIS_LEFTY] = -32767  # left stick up
    pad.axes[pygame.CONTROLLER_AXIS_RIGHTX] = 32767  # right stick right
    pad.buttons.add(pygame.CONTROLLER_BUTTON_A)
    gp = GamepadInput(pad)
    sticks, cmds = gp.read(0.02, ALT)
    assert sticks.throttle == pytest.approx(1.0)
    assert sticks.roll == pytest.approx(1.0)
    assert cmds == [Command.ARM_TOGGLE]
    _, cmds = gp.read(0.02, ALT)  # still held: no repeat
    assert cmds == []


def test_script_fires_commands_once():
    script = ScriptedInput([Segment(0.1, Sticks(throttle=0.5), (Command.TAKEOFF,)), Segment(0.1)])
    _, first = script.read(0.05, ALT)
    _, second = script.read(0.05, ALT)
    assert first == [Command.TAKEOFF] and second == []
    script.read(0.2, ALT)
    assert script.finished


def test_demo_script_is_long_enough():
    assert demo_flight().total_duration > 20


def test_example_rc_map_loads():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "configs" / "rc_edgetx.yaml"
    m = RcMap.load(path)
    assert (m.roll, m.pitch, m.throttle, m.yaw, m.arm, m.mode) == (0, 1, 2, 3, 4, 5)
