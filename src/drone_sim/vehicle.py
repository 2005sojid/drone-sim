"""Vehicle: the one object the rest of the code talks to.

It bundles the physics (``DroneSim``) and the flight controller. The interface is
deliberately the same shape as a real drone link (MAVLink / MSP): arm, disarm, modes,
takeoff, land, stick input, state. Future CV features (marker landing, tracking) are
written against this class, so they do not care whether the drone is simulated or real.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from drone_sim.config import DroneConfig, load_profile
from drone_sim.fc.controller import FlightController, FlightMode, Sticks
from drone_sim.physics.world import DroneSim, DroneState


class Vehicle:
    def __init__(self, cfg: DroneConfig | str | Path, timestep: float = 0.002) -> None:
        self.cfg = cfg if isinstance(cfg, DroneConfig) else load_profile(cfg)
        self.sim = DroneSim(self.cfg, timestep)
        self.fc = FlightController(self.cfg, self.sim.airframe)
        self.sticks = Sticks()
        self._state = self.sim.state()

    # ---- properties --------------------------------------------------------------------
    @property
    def dt(self) -> float:
        return self.sim.dt

    @property
    def state(self) -> DroneState:
        return self._state

    @property
    def armed(self) -> bool:
        return self.fc.armed

    @property
    def mode(self) -> FlightMode:
        return self.fc.mode

    # ---- commands ----------------------------------------------------------------------
    def arm(self) -> bool:
        return self.fc.arm(self._state, self.sticks)

    def disarm(self) -> None:
        self.fc.disarm("pilot")

    def toggle_arm(self) -> None:
        if self.armed:
            self.disarm()
        else:
            self.arm()

    def set_mode(self, mode: FlightMode) -> None:
        self.fc.set_mode(mode, self._state)

    def cycle_mode(self) -> None:
        modes = list(FlightMode)
        self.set_mode(modes[(modes.index(self.mode) + 1) % len(modes)])

    def takeoff(self, altitude: float | None = None) -> None:
        self.fc.takeoff(self._state, self.sticks, altitude)

    def land(self) -> None:
        self.fc.land(self._state)

    def set_sticks(self, sticks: Sticks) -> None:
        self.sticks = sticks

    def reset(self) -> None:
        mode = self.fc.mode
        self.sim.reset()
        self.fc.reset()
        self.fc.mode = mode
        self.fc.say("reset")
        self._state = self.sim.state()

    # ---- simulation --------------------------------------------------------------------
    def step(self, n: int = 1) -> DroneState:
        for _ in range(n):
            throttle = self.fc.update(self._state, self.sticks, self.dt)
            self.sim.step(throttle)
            self._state = self.sim.state()
        return self._state

    def run(self, seconds: float) -> DroneState:
        return self.step(max(1, round(seconds / self.dt)))

    def messages(self, since: float = 0.0) -> list[str]:
        return [text for t, text in self.fc.messages if t >= since]

    @property
    def motor_throttle(self) -> np.ndarray:
        return self._state.throttle
