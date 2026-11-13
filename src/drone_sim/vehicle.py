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

import dataclasses
from pathlib import Path

import numpy as np

from drone_sim.config import DroneConfig, load_profile
from drone_sim.fc.controller import (
    CLIMB_RATE_MODES,
    PILOT_MODES,
    FlightController,
    FlightMode,
    ModelError,
    Sticks,
    VelocitySetpoint,
)
from drone_sim.physics.wind import WindConfig
from drone_sim.physics.world import BROWNOUT, DroneSim, DroneState
from drone_sim.rc_link import OK, STAGE1, STAGE2, RcLink, RcLinkConfig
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
        rc_link: RcLinkConfig | None = None,
        model_error: ModelError | None = None,
    ) -> None:
        """``rc_link``: the pilot's radio (delay, losses, failsafe); None: sticks arrive
        instantly and never fail (scripted flights, missions). ``model_error``: how far the
        flight controller's idea of the drone is off (None: exact)."""
        if sensors not in ("realistic", "ideal"):
            raise ValueError("sensors must be 'realistic' or 'ideal'")
        self.cfg = cfg if isinstance(cfg, DroneConfig) else load_profile(cfg)
        self.seed = seed
        self.sensors_mode = sensors
        self.wind_cfg = wind or WindConfig()
        self.sim = DroneSim(
            self.cfg, timestep, wind=self.wind_cfg, seed=seed, ambient_c=ambient_c, scene=scene
        )
        self.fc = FlightController(self.cfg, self.sim.airframe, model_error)
        self.rc = RcLink(rc_link, seed) if rc_link is not None else None
        self._new_estimator()
        self.sticks = Sticks()  # at the pilot's hands
        self._fc_sticks = Sticks()  # at the flight controller, after the radio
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
    def fc_sticks(self) -> Sticks:
        """The sticks as the flight controller has them: through the radio, if modelled."""
        return self._fc_sticks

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
    def _radio_blocks_arming(self) -> bool:
        if self.rc is not None and not self.rc.can_arm:
            self.fc.say(f"cannot arm: {self.rc.stage}" if self.rc.stage != OK else
                        "cannot arm: failsafe not cleared")  # fmt: skip
            return True
        return False

    def _arming_sticks(self) -> Sticks:
        """The sticks the arming checks look at: what the FC has from the radio, but with
        the throttle the higher of that and the pilot's own. Right after a reset the FC
        has had no packet yet, and a raised throttle must not slip through."""
        if self.rc is None:
            return self.sticks
        thr = max(self._fc_sticks.throttle, self.sticks.throttle)
        return dataclasses.replace(self._fc_sticks, throttle=thr)

    def arm(self) -> bool:
        if self._radio_blocks_arming():
            return False
        return self.fc.arm(self._estimate, self._arming_sticks())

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
        """Pilot mode switch: cycles the self-levelling modes (ANGLE, ALT_HOLD, LOITER).
        ACRO is never one button press away by accident: it has its own key / switch."""
        modes = [
            m for m in PILOT_MODES if m in self.fc.available_modes and m is not FlightMode.ACRO
        ]
        if self.mode in modes:
            nxt = modes[(modes.index(self.mode) + 1) % len(modes)]
        else:  # from ACRO or GUIDED: the altitude hold if there is one, else ANGLE
            nxt = modes[min(1, len(modes) - 1)]
        self.set_mode(nxt)

    def takeoff(self, altitude: float | None = None) -> None:
        if not self.armed and self._radio_blocks_arming():
            return
        self.fc.takeoff(self._estimate, self._arming_sticks(), altitude)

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
        if self.rc is not None:
            self.rc.reset()
        self._fc_sticks = Sticks()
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
            self._radio()
            throttle = self.fc.update(self._estimate, self._fc_sticks, self.dt)
            self.sim.step(throttle)
            self.fc.esc_current = self.sim.motor_current  # ESC telemetry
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

    def _radio(self) -> None:
        """The sticks as the flight controller receives them, and its failsafe."""
        if self.rc is None:
            self._fc_sticks = self.sticks
            return
        before = self.rc.stage
        self._fc_sticks, stage = self.rc.update(self.sim.time, self.sticks)
        fc = self.fc
        lost = stage in (STAGE1, STAGE2)
        # With an altitude sensor the FC lands on a lost link (ArduPilot's FS_THR_ENABLE =
        # Land, holding position with GPS or flow) instead of Betaflight's stages, which
        # cut the throttle (stage 1) and then the motors (stage 2: DROP). Cutting it first
        # dropped a micro in ANGLE from 1 m at 6.8 m/s before the landing could start.
        lands = FlightMode.ALT_HOLD in fc.available_modes
        if stage != before and not (lost and lands):
            fc.say(stage if stage != OK else "RC signal back")
        # A companion computer in GUIDED does not need the pilot's radio (it has its own
        # link-loss rule); in the pilot's modes:
        if fc.armed and fc.mode in PILOT_MODES:
            if lands and stage == STAGE1 and before != STAGE1 and not fc.landed:
                fc.say("failsafe: no RC signal, landing")
                fc.land(self._estimate, forced=True)
            elif stage == STAGE2 and before != STAGE2 and (fc.landed or not lands):
                fc.disarm("failsafe (no RC signal)")
        if lost and fc.mode in CLIMB_RATE_MODES:
            # Sticks centred, height held: the receiver's throttle-down frame in a height
            # hold was a full-rate descent, and it cancelled an auto landing. (In ANGLE on
            # the ground the throttle stays down.)
            self._fc_sticks = Sticks(throttle=0.5)

    def run(self, seconds: float) -> DroneState:
        return self.step(max(1, round(seconds / self.dt)))

    def messages(self, since: float = 0.0) -> list[str]:
        return [text for t, text in self.fc.messages if t >= since]

    @property
    def motor_throttle(self) -> np.ndarray:
        return self._state.throttle
