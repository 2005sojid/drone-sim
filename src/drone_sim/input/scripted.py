"""Pre-recorded stick input: for demos, GIF recording and tests."""

from __future__ import annotations

from dataclasses import dataclass, field

from drone_sim.fc.controller import Sticks
from drone_sim.input.base import Command, FlightContext, InputSource


@dataclass
class Segment:
    duration: float
    sticks: Sticks = field(default_factory=lambda: Sticks(throttle=0.5))
    commands: tuple[Command, ...] = ()  # fired once at the start of the segment


class ScriptedInput(InputSource):
    name = "script"
    self_centering_throttle = False

    def __init__(self, segments: list[Segment]) -> None:
        self.segments = segments
        self.t = 0.0
        self._fired: set[int] = set()

    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.segments)

    @property
    def finished(self) -> bool:
        return self.t >= self.total_duration

    def read(self, dt: float, ctx: FlightContext) -> tuple[Sticks, list[Command]]:
        start = 0.0
        for i, seg in enumerate(self.segments):
            if self.t < start + seg.duration:
                cmds = []
                if i not in self._fired:
                    self._fired.add(i)
                    cmds = list(seg.commands)
                self.t += dt
                return seg.sticks, cmds
            start += seg.duration
        self.t += dt
        return Sticks(throttle=0.5), []


def demo_flight(max_yaw_rate_dps: float = 200.0) -> ScriptedInput:
    """Takeoff, fly through the gate ahead, turn around, fly back through it and land.

    The turn duration is computed from the profile's yaw rate so every drone turns 180 deg.
    """
    s = Sticks
    turn = 180.0 / (0.8 * max_yaw_rate_dps)
    return ScriptedInput(
        [
            Segment(1.0),
            Segment(4.0, s(throttle=0.5), (Command.TAKEOFF,)),
            Segment(3.2, s(pitch=0.45, throttle=0.5)),
            Segment(1.3, s(pitch=-0.5, throttle=0.5)),
            Segment(1.0, s(throttle=0.5)),
            Segment(turn, s(yaw=0.8, throttle=0.5)),
            Segment(1.0, s(throttle=0.5)),
            Segment(3.0, s(pitch=0.45, throttle=0.5)),
            Segment(1.3, s(pitch=-0.5, throttle=0.5)),
            Segment(1.5, s(throttle=0.5)),
            Segment(6.0, s(throttle=0.5), (Command.LAND,)),
            Segment(1.0),
        ]
    )
