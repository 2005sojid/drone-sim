"""Pick up a box with the arm: find it, hover over it, reach down, grip it, lift it.

The pick-up point is a board on the ground with a big ArUco marker (found from the search
height) and the box beside it, a small marker on its top. Whoever put the box there put it
within a few centimetres of its spot; the small marker shows where it really is once the
drone is low enough to see it.

Phases (after the precision landing's TAKEOFF, GOTO, SEARCH and ALIGN, which bring the
claw, not the drone, over the box)::

    ALIGN (holds at the reach height) -> REACH (arm out, blind descent to the grip height)
        -> GRIP (the claw closing) -> LIFT -> PICKED
    a miss (the claw shut on nothing) -> open, rise, ALIGN again (at most ``max_grips``)

Below the reach height the claw hides the small marker from the down camera and the
fingers are near the box: the last ~0.3 m are flown blind on the vehicle's own motion, as
a landing's last metre is. What the mission knows of the grip is what a real one would:
whether the claw closed all the way (nothing between the fingers) or stopped on something.
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from drone_sim.companion.runtime import CommandChannel, VisionPipeline
from drone_sim.config import ConfigError, DroneConfig, load_profile
from drone_sim.dock import marker_png
from drone_sim.missions.precision_landing import LandingParams, Phase, PrecisionLanding
from drone_sim.perception.target import Target
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.arm import (
    CARGO_BODY,
    DOWN_DEG,
    PALM_HALF_Z,
    STOW_DEG,
    geometry,
    hold_force_n,
)
from drone_sim.physics.room import SceneParts
from drone_sim.physics.scene import GRASS_TEXTURE, _scenery_xml
from drone_sim.physics.wind import WindConfig

PICK_XY = (6.0, 8.0)  # an open patch of the field, between the home pad and the trees
BIG_ID, SMALL_ID = 21, 22
BIG_MARKER_M = 0.3
SMALL_MARKER_M = 0.05
BOARD = (0.8, 0.9, 0.01)  # the pick-up board: x, y, thickness (m)
BIG_DY = -0.4  # the big marker's centre from the box's spot (along y)
AIM_TAU_S = 1.0  # smoothing of the claw's tilt offset (see PickUp.aim_offset)
# The FC's velocity error, seen by the camera (PickUp.velocity_trim): fitted over this
# window of fixes, at most this large, fading with this time once the box is out of view.
TRIM_WINDOW_S, TRIM_MAX_MPS, TRIM_FADE_S = 0.6, 0.15, 1.0
PLACEMENT_ERROR_M = 0.02  # how far from its spot a person puts the box (1 sigma) [E]
_CELLS = 8 / 6  # the printed sheet (white margin included) over the black square

PICK_DONE = (Phase.PICKED, Phase.OFF_PAD, Phase.LANDED, Phase.CRASHED, Phase.CANCELLED)


@dataclass(frozen=True)
class Cargo:
    mass_g: float = 250.0
    size_m: float = 0.07  # a cube
    friction: float = 0.6  # cardboard on plywood [E]


BOX = Cargo()  # the default box (a frozen dataclass: safe to share)


@dataclass
class PickParams:
    # Start the reach only this still: the descent takes ~2 s, and a drone drifting at the
    # landing's 0.2 m/s would be 40 cm off by the box...
    landing: LandingParams = field(
        default_factory=lambda: LandingParams(hint_error_m=1.5, commit_drift_mps=0.1)
    )
    # ... and only once the claw has stayed within the tolerance this long: the estimated
    # velocity is too noisy (GPS: 5 cm/s) to tell a settled drone from a drifting one. (1 s
    # was never met on GPS: the claw wanders 5-10 cm, flown.)
    settle_s: float = 0.3
    grip_wait_s: float = 4.0  # stopped above the box to centre again, at most
    grip_depth_m: float = 0.035  # how far down the box the finger tips go
    reach_above_m: float = 0.3  # the claw this far above the box top while it aligns
    reach_speed: float = 0.2  # the last descent, m/s
    arm_rate_dps: float = 90.0  # the arm's command ramp: gentler on the frame than full speed
    # Where the claw must be (estimated) to start the reach: the claw takes a box this far
    # off centre (its fingers push it to the middle), with a margin for the estimate.
    tolerance_m: float | None = None  # None: 0.6 x (opening - box) / 2
    max_grips: int = 3
    # Reaches down (each back-off restarts the alignment): give up after this many and
    # land, rather than hover over the box until the battery runs low.
    max_reaches: int = 15
    lift_alt_m: float = 2.0
    carry_s: float = 3.0  # hold it up there this long: does it stay in the claw?


@dataclass
class PickReport:
    profile: str
    phase: Phase
    picked: bool  # the box is in the claw, off the ground, when the mission ends
    grips: int  # times the claw closed
    reaches: int  # times it reached down
    grip_error_m: float | None  # true claw-to-box distance (x, y) at the last close
    flight_time_s: float
    energy_mah: float
    detections: int
    frames: int
    mean_compute_load: float
    log: list[tuple[float, str]] = field(default_factory=list)

    def summary(self) -> str:
        res = "PICKED" if self.picked else self.phase.value.lower()
        err = "" if self.grip_error_m is None else f", claw {self.grip_error_m * 100:.1f} cm off"
        return (f"{res}: {self.grips} grip(s){err} | {self.flight_time_s:.1f} s, "
                f"{self.energy_mah:.0f} mAh | detections {self.detections}/{self.frames} | "
                f"CPU load {self.mean_compute_load * 100:.0f} %")  # fmt: skip


class PickUp(PrecisionLanding):
    def __init__(self, vehicle, pipeline, channel, cargo: Cargo, params: PickParams | None = None,
                 seed: int = 0) -> None:  # fmt: skip
        cfg = vehicle.cfg
        if cfg.arm is None or vehicle.sim.arm is None:
            raise ConfigError(f"{cfg.name} has no arm (profile section 'arm')")
        self.pp = params or PickParams()
        lp = dataclasses.replace(self.pp.landing, hold_above_final=True)
        super().__init__(vehicle, pipeline, channel, lp, seed=seed)
        self.arm = vehicle.sim.arm
        self.cargo = cargo
        g = geometry(cfg.arm, Airframe.from_config(cfg).body_half)
        self.geo = g
        if cargo.size_m >= g.opening:
            raise ConfigError(f"a {cargo.size_m * 100:.0f} cm box does not fit a claw "
                              f"opening {g.opening * 100:.0f} cm")  # fmt: skip
        weight = 9.81 * cargo.mass_g / 1000
        if weight > hold_force_n(cfg.arm):
            raise ConfigError(f"the claw holds {hold_force_n(cfg.arm):.1f} N, the box weighs "
                              f"{weight:.1f} N")  # fmt: skip
        # Body origin above the box top with the finger tips grip_depth down its sides.
        drop = -g.shoulder[2] + g.upper + g.fore + 2 * PALM_HALF_Z + g.finger
        self.grip_h = drop - min(self.pp.grip_depth_m, 0.8 * cargo.size_m)
        self.final_h = self.grip_h + self.pp.reach_above_m  # ALIGN holds here
        # The claw takes a box this far off centre: a finger outside it on either side.
        self.capture = (g.opening - cargo.size_m) / 2
        tol = self.pp.tolerance_m
        self.tol = tol if tol is not None else 0.6 * self.capture
        # Where the fingers meet the box, in the body frame: under a tilted drone it swings
        # off the body's vertical by its 0.4 m drop times the tilt (6 deg in 3 m/s of wind:
        # 4 cm, more than the claw forgives).
        x, y = g.claw_xy
        self._grasp_b = np.array([x, y, -drop + min(self.pp.grip_depth_m, 0.8 * cargo.size_m) / 2])
        self._aim: np.ndarray | None = None
        self._fixes: deque = deque()  # (t_capture, where that fix puts the box: odom xy)
        self._trim = np.zeros(2)
        self._trim_t = 0.0
        self._aim_t = 0.0
        self.grips = 0
        self.reaches = 0
        self.grip_error: float | None = None
        self._stage_t = 0.0
        self._stowing = False
        self._arm_out = False
        self._in_tol_since: float | None = None

    # ---- what differs from a landing ----------------------------------------------------
    @property
    def done(self) -> bool:
        return self.phase in PICK_DONE

    def aim_offset(self) -> np.ndarray:
        """Where the grasp point is from the body origin (world x, y), with the estimated
        attitude, tilt included. Smoothed over AIM_TAU_S: a gust's quick tilt would
        otherwise feed back into the position loop (tilting forward to move swings the claw
        back), while the steady lean into a wind is what puts the claw off."""
        raw = (self.v.estimate.rotation @ self._grasp_b)[:2]
        if self._aim is None:
            self._aim = raw
        else:
            k = min(1.0, max(self.now - self._aim_t, 0.0) / AIM_TAU_S)
            self._aim = self._aim + k * (raw - self._aim)
        self._aim_t = self.now
        return self._aim

    def commit_radius(self, h: float) -> float:
        return self.tol

    def _ingest(self, results) -> None:
        for r in results:
            if r.observation is not None:
                f = r.frame
                xy = self._odom_at(f.t_capture)[:2] + r.observation.offset_world[:2]
                self._fixes.append((f.t_capture, xy))
        super()._ingest(results)

    def velocity_trim(self) -> np.ndarray:
        """The flight controller's velocity error, as the camera sees it.

        The FC holds the velocity it *estimates* (GPS + flow: a few cm/s off, wandering over
        a second or so), so the drone creeps while it thinks it hovers, and a position loop
        on top only catches up a creep it has already made: the claw swung ±5-9 cm over the
        box, calm. Each fix puts the box at (odometry then + offset seen); the box does not
        move, so those points drift exactly as the odometry does, at the FC's velocity error.
        Their slope over the last 0.6 s, added to the command, cancels it (the FC then flies
        the velocity meant). Fades out when the box is not in view."""
        now = self.now
        while self._fixes and self._fixes[0][0] < now - TRIM_WINDOW_S - 0.3:
            self._fixes.popleft()
        recent = [(t, xy) for t, xy in self._fixes if t >= now - TRIM_WINDOW_S - 0.15]
        dt = max(now - self._trim_t, 0.0)
        self._trim_t = now
        if len(recent) >= 8 and recent[-1][0] - recent[0][0] >= 0.3 and now - recent[-1][0] < 0.3:
            t = np.array([x[0] for x in recent])
            p = np.array([x[1] for x in recent])
            keep = np.linalg.norm(p - np.median(p, axis=0), axis=1) < 0.05  # a marker switch
            if keep.sum() >= 8:
                t, p = t[keep], p[keep]
                tc = t - t.mean()
                slope = (tc[:, None] * (p - p.mean(axis=0))).sum(axis=0) / float((tc * tc).sum())
                n = float(np.linalg.norm(slope))
                self._trim = slope * (TRIM_MAX_MPS / n) if n > TRIM_MAX_MPS else slope
                return self._trim
        self._trim = self._trim * math.exp(-dt / TRIM_FADE_S)
        return self._trim

    def steady(self) -> bool:
        """The claw (estimated) within the tolerance for the last settle_s."""
        return self._in_tol_since is not None and self.now - self._in_tol_since >= self.pp.settle_s

    def _track_settle(self) -> None:
        if self.target is not None and self._dist() < self.tol:
            if self._in_tol_since is None:
                self._in_tol_since = self.now
        else:
            self._in_tol_since = None

    def _err(self) -> np.ndarray:
        return self.target - self.aim_offset() - self.odom[:2]

    def _tick(self) -> None:
        if self.phase in PICK_DONE:
            return
        self._track_settle()
        ph = self.phase
        if ph is Phase.ABORT and not self._stowing:
            # Give up: let go, fold the arm (a claw below the feet would land first), land.
            self._stowing = True
            self.arm.grip(False)
            self.arm.move(*STOW_DEG, self.pp.arm_rate_dps)
        if ph is Phase.ABORT and not self.arm.at_target(5.0):
            self.cmd.send(0.0, 0.0, 0.0)
            return
        if ph in (Phase.REACH, Phase.GRIP, Phase.LIFT):
            self._pick_step()
            return
        super()._tick()
        if self.phase is Phase.GOTO and not self._arm_out:
            # Arm out on the way, high up: moving it shifts the centre of mass, and the
            # controller takes seconds to trim that (flown: 25-35 cm of drift moving it
            # over the box, 2-3 cm here where it no longer matters).
            self._arm_out = True
            self.arm.move(*DOWN_DEG, self.pp.arm_rate_dps)

    def _align(self, seen_recently: bool) -> None:
        if self.phase is not Phase.FINAL:
            super()._align(seen_recently)
        if self.phase is Phase.FINAL:  # aligned at the reach height: reach for it
            if self.reaches >= self.pp.max_reaches:
                self._set(Phase.ABORT, f"the claw did not get round the box in "
                          f"{self.reaches} reaches, landing in place")  # fmt: skip
                return
            self.reaches += 1
            self._set(Phase.REACH, f"claw over the box ({self._dist() * 100:.1f} cm est.), "
                      "reaching down")  # fmt: skip
            self.arm.move(*DOWN_DEG, self.pp.arm_rate_dps)  # (out already, unless it sagged)
            self._stage_t = self.now
            self.cmd.send(0.0, 0.0, 0.0)  # not the landing's final descent

    def _dist(self) -> float:
        return float(np.linalg.norm(self._err())) if self.target is not None else math.inf

    def _hold_xy(self, vmax: float) -> np.ndarray:
        """Keep the claw over the box's estimated position."""
        vxy = self.align_kp * self._err()
        n = float(np.linalg.norm(vxy))
        return (vxy * (vmax / n) if n > vmax else vxy) + self.velocity_trim()

    def _pick_step(self) -> None:
        v, pp = self.v, self.pp
        if v.state.crashed:
            self._set(Phase.CRASHED, v.state.crash_reason)
            return
        if not v.armed:
            self._set(Phase.CRASHED, f"disarmed in the air ({v.fc.disarm_reason})")
            return
        h = self.height_above_pad()
        ph = self.phase
        if ph is Phase.REACH:
            vxy = self._hold_xy(0.15)
            dist = self._dist()
            # How far the finger tips are above the box top.
            tips = h - self.grip_h - min(pp.grip_depth_m, 0.8 * self.cargo.size_m)
            if not self.arm.at_target():
                vz = float(np.clip(1.5 * (self.final_h - h), -0.1, 0.1))  # hold, arm moving
            elif tips > 0.02 and dist > self.tol:
                # Drifted off before the fingers reach it: stop and centre again (the
                # claw's camera still sees the box), or back up if that takes too long.
                if dist > 2.5 * self.tol or self.now - self._stage_t > pp.grip_wait_s:
                    self._back_off(f"claw {dist * 100:.0f} cm off the box, aligning again")
                    return
                vz = 0.0
            elif tips <= 0.02 and dist > self.capture:
                # Past the point of seeing it, and a finger would come down on its top.
                self._back_off(f"claw {dist * 100:.0f} cm off the box over it, aligning again")
                return
            elif h > self.grip_h + 0.005:
                if tips > 0.02:
                    self._stage_t = self.now
                elif self.now - self._stage_t > 1.5:  # not getting down: a finger on it
                    self._back_off("stopped short of the grip height (a finger on the box?), "
                                   "aligning again")  # fmt: skip
                    return
                vz = -min(pp.reach_speed, max(0.05, 2.0 * (h - self.grip_h)))
            else:
                # Down round the box (too close to see it now): close at once if the claw
                # can take it from here (its fingers push it to the middle), else back up
                # at once: a drone hovering with its fingers round a box pushes it away.
                if dist < self.capture:
                    self.grips += 1
                    self.grip_error = self._true_claw_error()
                    self.arm.grip(True)
                    self._set(Phase.GRIP, f"closing the claw at {h:.2f} m, "
                              f"{dist * 100:.1f} cm off (est.)")  # fmt: skip
                    vz = 0.0
                else:
                    self._back_off(f"claw {dist * 100:.0f} cm off the box at the grip height, "
                                   "aligning again")  # fmt: skip
                    return
            self.cmd.send(vxy[0], vxy[1], vz)
        elif ph is Phase.GRIP:
            vz = float(np.clip(2.0 * (self.grip_h - h), -0.05, 0.05))
            self.cmd.send(0.0, 0.0, vz)
            close_s = 90.0 / self.arm.claw_servo.speed_dps
            if self.now - self.phase_t < close_s + 0.4:
                return
            if self.arm.claw_shut:  # nothing between the fingers
                self.arm.grip(False)
                if self.grips >= pp.max_grips:
                    self._set(Phase.ABORT, "missed the box too often, landing in place")
                    return
                self._back_off("the claw closed on nothing, trying again")
                return
            self._set(Phase.LIFT, "something in the claw, lifting")
        elif ph is Phase.LIFT:
            est = v.estimate
            if est.altitude < pp.lift_alt_m - 0.1:
                self.cmd.send(0.0, 0.0, 0.5)
                self._stage_t = self.now
                return
            self.cmd.send(0.0, 0.0, self._hold_alt(pp.lift_alt_m))
            if self.arm.claw_shut:  # it slipped out: the fingers closed the rest of the way
                self._set(Phase.ABORT, "lost the box, landing in place")
            elif self.now - self._stage_t > pp.carry_s:
                self._set(Phase.PICKED, f"holding it at {est.altitude:.1f} m")

    def _back_off(self, why: str) -> None:
        self.arm.move(*DOWN_DEG, self.pp.arm_rate_dps)
        self.alt_sp = self.v.estimate.altitude + (self.final_h - self.height_above_pad()) + 0.1
        self._align_start = None
        self._set(Phase.ALIGN, why)

    def _true_claw_error(self) -> float | None:
        """For the report: where the claw really is over the box (the mission never sees it)."""
        sim = self.v.sim
        box = sim.arm.cargo_position
        if box is None:
            return None
        b = sim.body_id
        grasp = sim.data.xpos[b] + sim.data.xmat[b].reshape(3, 3) @ self._grasp_b
        return float(np.hypot(*(grasp[:2] - box[:2])))

    def pick_report(self) -> PickReport:
        s, st = self.v.state, self.vision.stats
        box = self.arm.cargo_position
        picked = bool(self.arm.holding and box is not None and box[2] > 0.3)
        return PickReport(
            profile=self.v.cfg.name,
            phase=self.phase,
            picked=picked,
            grips=self.grips,
            reaches=self.reaches,
            grip_error_m=self.grip_error,
            flight_time_s=s.time,
            energy_mah=s.battery_used_mah,
            detections=st.detections,
            frames=st.captured,
            mean_compute_load=self._load_sum / max(self._load_n, 1),
            log=list(self.log),
        )


# ---- the scene -----------------------------------------------------------------------------
def pickup_target(xy=PICK_XY, cargo: Cargo = BOX) -> Target:
    """The box's nominal spot (its top centre) is the target; the big marker is beside it
    on the ground, a box's height lower."""
    return Target(
        "pick-up board",
        (xy[0], xy[1]),
        BIG_MARKER_M,
        26.0,
        markers=(
            (BIG_ID, BIG_MARKER_M, 0.0, BIG_DY, -cargo.size_m),
            (SMALL_ID, SMALL_MARKER_M, 0.0, 0.0),
        ),
        final_size_m=SMALL_MARKER_M,
        prefer=(SMALL_ID,),
    )


def pickup_scene(seed: int, xy=PICK_XY, cargo: Cargo = BOX) -> tuple[SceneParts, np.ndarray]:
    """The field with the board and the box on it; returns the scene and where the box
    really is (x, y: its spot plus the placement error)."""
    rng = random.Random(seed + 101)
    ex, ey = rng.gauss(0, PLACEMENT_ERROR_M), rng.gauss(0, PLACEMENT_ERROR_M)
    x, y = xy
    bx, by, bt = BOARD
    s = cargo.size_m
    big = BIG_MARKER_M * _CELLS / 2
    small = SMALL_MARKER_M * _CELLS / 2
    board_cy = y + BIG_DY / 2
    xml = f"""
    <body name="pickup_board" pos="{x:.4f} {board_cy:.4f} 0">
      <geom type="box" pos="0 0 {bt / 2:.4f}" size="{bx / 2:.4f} {by / 2:.4f} {bt / 2:.4f}"
            rgba="0.78 0.66 0.48 1" friction="0.6 0.01 0.001"/>
      <geom type="box" pos="0 {BIG_DY / 2:.4f} {bt + 0.0001:.5f}" size="{big:.4f} {big:.4f} 0.0001"
            material="pick_m{BIG_ID}" contype="0" conaffinity="0"/>
    </body>
    <body name="{CARGO_BODY}" pos="{x + ex:.4f} {y + ey:.4f} {bt + s / 2 + 0.0005:.5f}">
      <freejoint name="cargo_free"/>
      <geom name="cargo_box" type="box" size="{s / 2:.4f} {s / 2:.4f} {s / 2:.4f}"
            mass="{cargo.mass_g / 1000:.4f}" rgba="0.72 0.55 0.35 1"
            friction="{cargo.friction:.3g} 0.01 0.001"/>
      <geom type="box" pos="0 0 {s / 2 + 0.0001:.5f}" size="{small:.4f} {small:.4f} 0.0001"
            material="pick_m{SMALL_ID}" contype="0" conaffinity="0" mass="0"/>
    </body>"""
    files = {f"pick_marker_{i}.png": marker_png(i) for i in (BIG_ID, SMALL_ID)}
    axml = "\n    ".join(
        f'<texture name="pick_m{i}" type="2d" file="pick_marker_{i}.png"/>'
        f'<material name="pick_m{i}" texture="pick_m{i}" specular="0.05" shininess="0.1"/>'
        for i in (BIG_ID, SMALL_ID)
    )
    scene = SceneParts(
        scenery_xml=_scenery_xml() + xml,
        assets=files,
        assets_xml=axml,
        ground_texture=GRASS_TEXTURE,
        ground_repeat=0.5,
        sun_dir=(0.15, 0.1, -1.0),
        sun_diffuse=0.55,
        ambient=0.35,
        spawn_z=0.011,
    )
    return scene, np.array([x + ex, y + ey])


def run_pickup(vehicle, cargo: Cargo, target: Target, params: PickParams | None = None,
               seed: int = 0, max_time: float = 150.0, detector: str = "aruco",
               on_step=None) -> PickReport:  # fmt: skip
    pipeline = VisionPipeline(vehicle, seed=seed, detector=detector, target=target)
    try:
        channel = CommandChannel(vehicle, pipeline.onboard, seed=seed)
        mission = PickUp(vehicle, pipeline, channel, cargo, params, seed=seed)
        while vehicle.state.time < max_time and not mission.done:
            mission.update()
            vehicle.step()
            if on_step is not None:
                on_step(mission)
        if not mission.done:
            mission.log.append((vehicle.state.time, "timeout"))
        return mission.pick_report()
    finally:
        pipeline.close()


def fly_pickup(profile: DroneConfig | str = "quad450_arm", seed: int = 0, wind_mps: float = 0.0,
               cargo: Cargo = BOX, sensors: str = "realistic", detector: str = "aruco",
               params: PickParams | None = None,
               max_time: float = 150.0) -> PickReport:  # fmt: skip
    """One pick-up flight from the home pad to the board on the field."""
    from drone_sim.vehicle import Vehicle

    cfg = profile if isinstance(profile, DroneConfig) else load_profile(profile)
    scene, _ = pickup_scene(seed, cargo=cargo)
    wind = WindConfig(speed_mps=wind_mps, direction_deg=random.Random(seed).uniform(0, 360),
                      gust_mps=0.3 * wind_mps)  # fmt: skip
    vehicle = Vehicle(cfg, wind=wind, sensors=sensors, seed=seed, scene=scene)
    return run_pickup(vehicle, cargo, pickup_target(cargo=cargo), params, seed, max_time,
                      detector)  # fmt: skip
