"""Vehicle: the one object the rest of the code talks to.

It bundles the physics (``DroneSim``), the sensor/estimator model and the flight
controller. The interface is deliberately the same shape as a real drone link (MAVLink /
MSP): arm, disarm, modes, takeoff, land, stick input, velocity setpoints, telemetry.
Features such as marker landing are written against this class, so they do not care
whether the drone is simulated or real.

Two states exist side by side, as in reality:

* ``state``    the truth (physics). Used for scoring and drawing, never for control.
* ``estimate`` what the flight controller believes (noisy, drifting). Control uses this.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from drone_sim.config import DroneConfig, load_profile
from drone_sim.fc.controller import (
    PILOT_MODES,
    FlightController,
    FlightMode,
    Sticks,
    VelocitySetpoint,
)
from drone_sim.physics.wind import WindConfig
from drone_sim.physics.world import BROWNOUT, DroneSim, DroneState
from drone_sim.sensors.estimator import StateEstimator


class Vehicle:
    def __init__(
        self,
        cfg: DroneConfig | str | Path,
        timestep: float = 0.002,
        *,
        wind: WindConfig | None = None,
        sensors: str = "realistic",
        seed: int = 0,
        ambient_c: float = 25.0,
        scene=None,
    ) -> None:
        if sensors not in ("realistic", "ideal"):
            raise ValueError("sensors must be 'realistic' or 'ideal'")
        self.cfg = cfg if isinstance(cfg, DroneConfig) else load_profile(cfg)
        self.seed = seed
        self.sensors_mode = sensors
        self.wind_cfg = wind or WindConfig()
        self.sim = DroneSim(
            self.cfg, timestep, wind=self.wind_cfg, seed=seed, ambient_c=ambient_c, scene=scene
        )
        self.fc = FlightController(self.cfg, self.sim.airframe)
        self._new_estimator()
        self.sticks = Sticks()
        self.compute_load = 0.0  # 0..1, set by whatever runs on the onboard computer
        self._state = self.sim.state()
        self._estimate = self.estimator.estimate(self._state)

    def _new_estimator(self) -> None:
        self.estimator = StateEstimator(
            self.cfg.sensors,
            seed=self.seed + 2,
            ideal=self.sensors_mode == "ideal",
            sensor_height_m=self.sim.airframe.leg_height,
        )

    # ---- properties --------------------------------------------------------------------
    @property
    def dt(self) -> float:
        return self.sim.dt

    @property
    def state(self) -> DroneState:
        """Ground truth."""
        return self._state

    @property
    def estimate(self) -> DroneState:
        """What the flight controller believes (equals ``state`` with ideal sensors)."""
        return self._estimate

    @property
    def armed(self) -> bool:
        return self.fc.armed

    @property
    def mode(self) -> FlightMode:
        return self.fc.mode

    @property
    def compute_power_w(self) -> float:
        c = self.cfg.compute
        if c is None:
            return 0.0
        return c.idle_w + (c.power_w - c.idle_w) * min(max(self.compute_load, 0.0), 1.0)

    # ---- commands ----------------------------------------------------------------------
    def arm(self) -> bool:
        return self.fc.arm(self._estimate, self.sticks)

    def disarm(self) -> None:
        self.fc.disarm("pilot")

    def toggle_arm(self) -> None:
        if self.armed:
            self.disarm()
        else:
            self.arm()

    def set_mode(self, mode: FlightMode) -> None:
        self.fc.set_mode(mode, self._estimate)

    def cycle_mode(self) -> None:
        """Pilot mode switch: cycles the manual modes only."""
        modes = [m for m in PILOT_MODES if m in self.fc.available_modes]
        nxt = modes[(modes.index(self.mode) + 1) % len(modes)] if self.mode in modes else modes[1]
        self.set_mode(nxt)

    def takeoff(self, altitude: float | None = None) -> None:
        self.fc.takeoff(self._estimate, self.sticks, altitude)

    def land(self) -> None:
        self.fc.land(self._estimate)

    def set_sticks(self, sticks: Sticks) -> None:
        self.sticks = sticks

    def set_velocity(self, vx: float, vy: float, vz: float, yaw_rate: float = 0.0) -> None:
        """Companion-computer velocity command (world frame). Needs GUIDED mode."""
        self.fc.set_velocity(VelocitySetpoint(vx, vy, vz, yaw_rate, time=self._state.time))

    def reset(self) -> None:
        avail = self.fc.available_modes
        if self.fc.mode in PILOT_MODES and self.fc.mode in avail:
            mode = self.fc.mode
        else:
            mode = FlightMode.ALT_HOLD if FlightMode.ALT_HOLD in avail else FlightMode.ANGLE
        self.sim.reset()
        self.fc.reset()
        self.fc.mode = mode
        self._new_estimator()
        self.compute_load = 0.0
        self.fc.say("reset")
        self._state = self.sim.state()
        self._estimate = self.estimator.estimate(self._state)

    # ---- simulation --------------------------------------------------------------------
    def step(self, n: int = 1) -> DroneState:
        base = self.cfg.base_avionics_power_w
        for _ in range(n):
            self.sim.avionics_power_w = base + self.compute_power_w
            throttle = self.fc.update(self._estimate, self.sticks, self.dt)
            self.sim.step(throttle)
            if self.sim.events:
                for t, text in self.sim.events:
                    if text.startswith(BROWNOUT):
                        mode = self.fc.mode
                        self.fc.brownout(t)
                        self.fc.mode = mode
                    self.fc.say(text)
                self.sim.events.clear()
            if not self.sim.supply_ok:
                self.fc.supply_low(self.sim.time)
            self._state = self.sim.state()
            self._estimate = self.estimator.estimate(self._state)
        return self._state

    def run(self, seconds: float) -> DroneState:
        return self.step(max(1, round(seconds / self.dt)))

    def messages(self, since: float = 0.0) -> list[str]:
        return [text for t, text in self.fc.messages if t >= since]

    @property
    def motor_throttle(self) -> np.ndarray:
        return self._state.throttle
