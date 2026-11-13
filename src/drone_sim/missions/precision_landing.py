"""Precision landing on an ArUco marker or a plain helipad.

The same logic PX4 / ArduPilot precision landing uses, written as a companion-computer
program that only sees what a real one would see:

* the flight controller's *estimated* position and attitude (noisy GPS or drifting flow);
* target observations from ``VisionPipeline``, late by the real pipeline latency;
* commands reach the FC late as well (``CommandChannel``).

Phases::

    TAKEOFF -> GOTO (GPS hint of the pad) -> SEARCH (square spiral) -> ALIGN -> FINAL -> LANDED
                                                         ^              |
                                                         +--- LOST <----+   (target not seen)

Latency compensation: each observation is turned into a target position in a local
*odometry* frame (the integral of the FC's velocity estimate), using where the drone was at
the moment of capture. The target does not move, so a 150 ms old observation is still
exactly as valid as a fresh one; only the drone has moved since, and that is known.

Why odometry and not the GPS position: GPS position wanders by tens of centimetres within
seconds, velocity is far smoother. That is why PX4's landing target estimator works on
relative position plus vehicle motion too.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from drone_sim.companion.runtime import CommandChannel, VisionPipeline, VisionResult
from drone_sim.config import ConfigError
from drone_sim.fc.controller import CRASHED, TIP_OVER, FlightMode, Sticks
from drone_sim.vehicle import Vehicle

# A disarm with the drone higher than this is not a landing, whatever the reason (a
# brownout in ALIGN at 7.5 m was scored LANDED, 2.2 m from the pad).
IN_THE_AIR_M = 0.3


class Phase(StrEnum):
    TAKEOFF = "TAKEOFF"
    GOTO = "GOTO"
    SEARCH = "SEARCH"
    ALIGN = "ALIGN"
    LOST = "LOST"
    FINAL = "FINAL"
    LANDED = "LANDED"
    ABORT = "ABORT"
    OFF_PAD = "OFF PAD"  # gave up and landed in place
    CRASHED = "CRASHED"
    CANCELLED = "CANCELLED"
    # Picking up with an arm (missions/pickup.py) instead of landing:
    REACH = "REACH"  # arm out, down to the grip height
    GRIP = "GRIP"  # the claw closing
    LIFT = "LIFT"
    PICKED = "PICKED"


DONE = (Phase.LANDED, Phase.OFF_PAD, Phase.CRASHED, Phase.CANCELLED)


@dataclass
class LandingParams:
    search_alt: float | None = None  # None: derived from the camera (target >= its min_px)
    min_search_alt: float = 2.0  # bounds of the derived one: outdoors 2-8 m,
    max_search_alt: float = 8.0  # indoors under the ceiling
    bounds: tuple[float, float, float, float] | None = None  # x0, x1, y0, y1: stay inside
    yaw_kp: float = 1.5  # 1/s, heading error -> yaw rate (when the target sets a heading)
    yaw_tol_deg: float = 5.0  # heading error allowed at the commit
    # The blind final descent starts only this close (estimated) and this still: a field
    # forgives 10 cm, a dock's contacts a few.
    commit_radius_m: float = 0.10  # plus 6 cm per metre of height
    commit_drift_mps: float = 0.2
    # Below the commit height, hold until committed. Without it the descent goes on
    # within the cone and, with a tight commit, touches down uncommitted: still steering
    # sideways on the ground, on an optical flow that is blind under 8 cm.
    hold_above_final: bool = False
    hint_xy: tuple[float, float] | None = None  # None: the target's true position
    hint_error_m: float = 1.5  # how wrong the pad's surveyed GPS coordinate is
    # The search stays this close to the hint (None: 3 x hint_error_m + 1 m of odometry
    # drift [E]): the pad is almost surely inside, and what lies beyond (trees, walls) is
    # not the mission's business. The spiral used to grow to ~40 m at 8 m of height.
    search_radius_m: float | None = None
    cruise_speed: float = 3.0
    search_speed: float = 1.5
    align_kp: float | None = None  # 1/s, position error -> velocity; None: from the FC gains
    descent_fast: float = 0.8
    descent_slow: float = 0.35
    descent_final: float = 0.5  # blind part: get it over with, like PX4's final land speed
    slow_below: float = 2.0
    lost_hold_s: float = 1.0  # stop descending
    lost_climb_s: float = 2.0  # then climb back to regain the view
    lost_search_s: float = 10.0  # then search again
    max_retries: int = 3
    search_timeout_s: float = 90.0
    # Flying to the hint: no 0.5 m closer in this long (a headwind the drone cannot beat)
    # -> land in place rather than hang there until the battery failsafe.
    progress_timeout_s: float = 20.0
    align_timeout_s: float = 60.0  # cannot settle over the pad (gusts): give up
    rate_hz: float = 20.0


@dataclass
class LandingReport:
    profile: str
    phase: Phase
    landed: bool
    error_m: float | None  # true horizontal distance from the target centre
    flight_time_s: float
    retries: int
    losses: int
    detections: int
    frames: int
    dropped_busy: int
    lost_link: int
    max_latency_s: float
    mean_compute_load: float
    energy_mah: float
    log: list[tuple[float, str]] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.landed and self.error_m is not None and self.error_m < 0.25

    def summary(self) -> str:
        if self.landed:
            res = f"landed {self.error_m * 100:4.0f} cm from the target centre"
        elif self.phase is Phase.OFF_PAD:
            res = f"gave up, landed {self.error_m * 100:.0f} cm from the target"
        else:
            res = self.phase.value.lower()
        return (
            f"{res} | {self.flight_time_s:5.1f} s, {self.energy_mah:4.0f} mAh | "
            f"detections {self.detections}/{self.frames} frames, "
            f"lost on link {self.lost_link}, skipped (CPU busy) {self.dropped_busy}, "
            f"latency up to {self.max_latency_s * 1000:.0f} ms | "
            f"CPU load {self.mean_compute_load * 100:.0f} % | "
            f"target lost {self.losses}x, re-searches {self.retries}"
        )


class PrecisionLanding:
    def __init__(
        self,
        vehicle: Vehicle,
        pipeline: VisionPipeline,
        channel: CommandChannel,
        params: LandingParams | None = None,
        seed: int = 0,
    ) -> None:
        if FlightMode.GUIDED not in vehicle.fc.available_modes:
            raise ValueError(
                "precision landing needs GUIDED mode: an altitude sensor (barometer or "
                "rangefinder) and GPS or optical flow (profile 'sensors' section)"
            )
        self.v = vehicle
        self.vision = pipeline
        self.cmd = channel
        self.p = params or LandingParams()
        # The least vision this mission flies on: it counts the target lost after
        # lost_hold_s without a result, so two results must fit in that time. (A YOLO on a
        # classic ESP32, one result in 7 s, searched until the battery or a tree ended it.)
        # A refusal only when it surely cannot: for a classical detector the period is an
        # empty frame's, a lower bound (a busy picture is slower; that shows in flight).
        period = pipeline.result_period_s()
        need = self.p.lost_hold_s / 2
        if period > need:
            raise ConfigError(
                f"{pipeline.seeker.name} on {pipeline.device.name}: one result every "
                f"{period:.1f} s, and a precision landing needs one at least every "
                f"{need:.1f} s (it counts the target lost after {self.p.lost_hold_s:.0f} s "
                "without one): use a faster computer or a lighter detector (aruco)"
            )
        rng = np.random.default_rng(seed + 31)
        ang = rng.uniform(0, 2 * math.pi)
        err = abs(rng.normal(0, self.p.hint_error_m))
        self.target_cfg = pipeline.target
        hint = self.p.hint_xy if self.p.hint_xy is not None else self.target_cfg.xy
        self.hint = np.array(hint) + err * np.array([math.cos(ang), math.sin(ang)])
        if self.p.bounds is not None:  # a remembered spot is never over the furniture
            x0, x1, y0, y1 = self.p.bounds
            self.hint = np.array([min(max(self.hint[0], x0), x1), min(max(self.hint[1], y0), y1)])

        cam = pipeline.cam_cfg
        self.focal_px = (cam.resolution[1] / 2) / math.tan(math.radians(cam.vertical_fov_deg) / 2)
        size = self.target_cfg.size_m
        self.max_detect_h = size * self.focal_px / self.target_cfg.min_px
        self.search_alt = self.p.search_alt or float(
            np.clip(0.8 * self.max_detect_h, self.p.min_search_alt, self.p.max_search_alt)
        )
        # Below this the detector no longer finds the target reliably (it fills more of the
        # frame than the detector copes with): commit to the landing. With a set of markers,
        # the one at the landing point is the last in view.
        half_vfov = math.radians(cam.vertical_fov_deg) / 2
        last = self.target_cfg.final_size_m or size
        self.final_h = (last / 2) / math.tan(half_vfov) / pipeline.seeker.max_fill + 0.1
        land_yaw = self.target_cfg.land_yaw_deg
        self.land_yaw = None if land_yaw is None else math.radians(land_yaw)
        self.target_yaw: float | None = None  # the target's heading, from the markers
        self._rise_alt: float | None = None  # lost below final_h: rise to this at once
        footprint = 2 * self.search_alt * math.tan(math.radians(cam.vertical_fov_deg) / 2)
        self.search_spacing = max(0.6 * footprint, 1.0)
        r = self.p.search_radius_m
        self.search_radius = r if r is not None else 3.0 * self.p.hint_error_m + 1.0
        # The spiral's corners go no further than this from the hint (in x or y): the
        # camera sees half a footprint beyond them; at least one ring.
        self._search_reach = max(self.search_radius - footprint / 2, self.search_spacing)

        # A position loop must be clearly slower than the velocity loop under it, or the
        # cascade rings (PX4 keeps a ratio of ~2). Slow big-prop frames get a gentler one.
        self.align_kp = self.p.align_kp or min(0.9, vehicle.fc.gains.vel_kp / 2.5)

        self.phase = Phase.TAKEOFF
        self.phase_t = 0.0
        self._final: LandingReport | None = None  # the report taken when the mission ended
        self._wait_from: float | None = None  # when it began waiting for the radio's sticks
        self.log: list[tuple[float, str]] = []
        self.target: np.ndarray | None = None  # target xy in the odometry frame
        self.odom = np.zeros(3)  # integral of the estimated velocity
        # (t, odom) for the last 3 s: longer than any vision latency, link stalls included
        self._odom_hist: deque = deque(maxlen=int(3.0 / vehicle.dt) + 1)
        self.n_obs = 0
        self.last_seen = -1e9
        self.last_h = self.search_alt
        self._h_ref_z = 0.0
        self.retries = 0  # full re-searches
        self.losses = 0  # brief target losses
        self._align_start: float | None = None
        self.alt_sp = self.search_alt
        self._waypoints: list[np.ndarray] = []
        self._best_dist = math.inf  # flying to the hint: the closest it got, and when
        self._best_t = 0.0
        self._next_tick = 0.0
        self._load_sum = 0.0
        self._load_n = 0
        self._started = False

    # ---- helpers -------------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.phase in DONE

    def cancel(self, why: str) -> None:
        self._set(Phase.CANCELLED, why)

    def target_offset(self):
        """Estimated target position relative to the drone (x, y), or None."""
        return None if self.target is None else self.target - self.odom[:2]

    @property
    def now(self) -> float:
        return self.v.state.time

    def _set(self, phase: Phase, why: str = "") -> None:
        if phase is self.phase:
            return
        self.phase = phase
        self.phase_t = self.now
        self.log.append((self.now, f"{phase.value}" + (f": {why}" if why else "")))

    def _ingest(self, results: list[VisionResult]) -> None:
        for r in results:
            obs = r.observation
            if obs is None:
                continue
            f = r.frame
            new = self._odom_at(f.t_capture)[:2] + obs.offset_world[:2]
            if self.target is None or self.n_obs == 0:
                self.target = new
            else:
                jump = float(np.linalg.norm(new - self.target))
                if self.n_obs >= 3 and jump > max(1.0, 0.3 * obs.height):
                    continue  # outlier (bad pose from a half-visible target)
                alpha = 0.5 if obs.height > 1.5 else 0.35
                self.target = self.target + alpha * (new - self.target)
            if obs.yaw_world is not None:
                if self.target_yaw is None:
                    self.target_yaw = obs.yaw_world
                else:  # filter the angle on the circle
                    d = (obs.yaw_world - self.target_yaw + math.pi) % (2 * math.pi) - math.pi
                    self.target_yaw += 0.3 * d
            self.n_obs += 1
            self.last_seen = self.now
            # Height above the target now = measured then + what the estimate climbed since.
            self.last_h = obs.height
            self._h_ref_z = self._odom_at(f.t_capture)[2]

    def commit_radius(self, h: float) -> float:
        """Largest estimated error at which the blind final descent may start."""
        return self.p.commit_radius_m + 0.06 * h

    def height_above_pad(self) -> float:
        """Height above the pad: the last vision fix, carried forward by the FC's estimate."""
        return self.last_h + (self.odom[2] - self._h_ref_z)

    def _odom_at(self, t: float) -> np.ndarray:
        for t_i, o in reversed(self._odom_hist):
            if t_i <= t + 1e-9:
                return o
        return self._odom_hist[0][1] if self._odom_hist else self.odom

    def _hold_alt(self, alt: float) -> float:
        est = self.v.estimate
        return float(np.clip(1.2 * (alt - est.altitude), -1.0, 1.5))

    def _fly_to(self, xy: np.ndarray, speed: float) -> float:
        d = xy - self.v.estimate.position[:2]
        dist = float(np.linalg.norm(d))
        v = d / dist * min(speed, 0.8 * dist) if dist > 1e-3 else np.zeros(2)
        self.cmd.send(v[0], v[1], self._hold_alt(self.alt_sp))
        return dist

    def _spiral(self) -> list[np.ndarray]:
        pts, pos = [], self.hint.copy()
        dirs = [np.array(d, float) for d in ((1, 0), (0, 1), (-1, 0), (0, -1))]
        leg = 1
        for i in range(12):
            pos = pos + dirs[i % 4] * leg * self.search_spacing
            if np.max(np.abs(pos - self.hint)) > self._search_reach + 1e-9:
                break  # the corners only move outwards from here
            pts.append(pos.copy())
            if i % 2 == 1:
                leg += 1
        if self.p.bounds is not None:  # indoors: walls and furniture beyond the bounds
            x0, x1, y0, y1 = self.p.bounds
            pts = [np.array([min(max(q[0], x0), x1), min(max(q[1], y0), y1)]) for q in pts]
        return pts

    def yaw_error(self) -> float | None:
        """Heading still to turn (rad) to land as the target asks; the feet are on a square,
        so any of four headings 90 deg apart will do."""
        if self.land_yaw is None or self.target_yaw is None:
            return None
        want = self.target_yaw + self.land_yaw
        return (want - self.v.estimate.euler[2] + math.pi / 4) % (math.pi / 2) - math.pi / 4

    def _yaw_rate(self) -> float:
        e = self.yaw_error()
        return 0.0 if e is None else float(np.clip(self.p.yaw_kp * e, -1.0, 1.0))

    # ---- main loop -----------------------------------------------------------------------
    def update(self) -> None:
        """Call every physics step."""
        est = self.v.estimate
        self.odom = self.odom + est.velocity * self.v.dt
        self._odom_hist.append((est.time, self.odom))
        self.cmd.update()
        results = self.vision.update()
        self._ingest(results)
        if self.now + 1e-9 < self._next_tick:
            return
        self._next_tick = self.now + 1.0 / self.p.rate_hz
        self._load_sum += self.v.compute_load
        self._load_n += 1
        self._tick()

    def _tick(self) -> None:
        v, p = self.v, self.p
        if v.state.crashed:
            self._set(Phase.CRASHED, v.state.crash_reason)
            return
        if self.phase in DONE:
            return
        if self._started and not v.armed:
            reason = v.fc.disarm_reason or "disarmed"
            if reason in (TIP_OVER, CRASHED):
                self._set(Phase.CRASHED, reason)
            elif v.state.altitude > IN_THE_AIR_M:  # scoring: the motors stopped up there
                self._set(Phase.CRASHED, f"disarmed in the air ({reason})")
            elif self.phase is Phase.ABORT:
                self._set(Phase.OFF_PAD, reason)
            else:
                self._set(Phase.LANDED, reason)
            return

        seen_recently = self.now - self.last_seen < 0.4
        ph = self.phase
        if ph is Phase.TAKEOFF:
            if not self._started and v.armed and not v.fc.landed:
                # Started in the air: go straight to the pad at the search altitude.
                self._started = True
                v.set_mode(FlightMode.GUIDED)
                self._set(Phase.GOTO, "flying to the pad's GPS coordinate")
                return
            if not self._started:
                v.set_sticks(Sticks(throttle=0.5))  # hands off: sticks centred
                if self._wait_from is None:
                    self._wait_from = self.now
                waited = self.now - self._wait_from
                if v.rc is not None and abs(v.fc_sticks.throttle - 0.5) > 0.05 and waited < 1.0:
                    # The radio has not carried the centred sticks to the FC yet (no
                    # packet since a reset reads as throttle down): a takeoff now would
                    # be cancelled at once, as by a pilot pulling the throttle. No radio
                    # for a second: try anyway, and the arming check says why not.
                    return
                self._started = True
                self.log.append((self.now, f"search altitude {self.search_alt:.1f} m"))
                v.takeoff(self.search_alt)
                if not v.armed:  # not level, crashed, no radio: it never left the ground
                    why = next((t for t in reversed(v.messages()) if t.startswith("cannot")),
                               "could not arm")  # fmt: skip
                    self._set(Phase.CANCELLED, why)
            elif v.fc.auto != "takeoff":  # the FC reports its takeoff complete
                v.set_mode(FlightMode.GUIDED)
                self._set(Phase.GOTO, "flying to the pad's GPS coordinate")
            return

        if ph in (Phase.GOTO, Phase.SEARCH) and seen_recently and self.n_obs >= 2:
            self._set(Phase.ALIGN, "target acquired")
            ph = self.phase

        if ph in (Phase.ALIGN, Phase.LOST):
            if self._align_start is None:
                self._align_start = self.now
            elif self.now - self._align_start > p.align_timeout_s:
                self._set(Phase.ABORT, "cannot settle over the target, landing in place")
                return

        if ph is Phase.GOTO:
            dist = self._fly_to(self.hint, p.cruise_speed)
            if dist < 0.5:
                self._waypoints = self._spiral()
                self._set(Phase.SEARCH, "target not in view at the hint")
            elif dist < self._best_dist - 0.5 or self._best_dist == math.inf:
                self._best_dist, self._best_t = dist, self.now
            elif self.now - self._best_t > p.progress_timeout_s:
                self._set(Phase.ABORT, f"no closer to the pad in {p.progress_timeout_s:.0f} s "
                          f"({dist:.0f} m to go: a headwind?), landing in place")  # fmt: skip
                return
        elif ph is Phase.SEARCH:
            if self.now - self.phase_t > p.search_timeout_s:
                self._set(Phase.ABORT, "search failed, landing in place")
                return
            if not self._waypoints:  # the area flown without a sighting: once more
                self._waypoints = [self.hint.copy(), *self._spiral()]
            if self._fly_to(self._waypoints[0], p.search_speed) < 0.4:
                self._waypoints.pop(0)
        elif ph in (Phase.ALIGN, Phase.LOST, Phase.FINAL):
            self._align(seen_recently)
        elif ph is Phase.ABORT:
            # Land in place at a normal landing speed: the FC's landing detector (like
            # PX4's) only trusts "not moving" when a clear descent is commanded. Creeping
            # down, it would not notice the ground and keep tilting into the wind.
            # Low down, wait for a gust to pass instead of touching down sliding.
            est = v.estimate
            vz = p.descent_final if est.altitude > 1.0 else 0.3
            if est.altitude < 0.5 and float(np.hypot(*est.velocity[:2])) > 0.2:
                vz = 0.0
            self.cmd.send(0.0, 0.0, -vz)

    def steady(self) -> bool:
        """Another condition for the commit (a pick-up wants the claw settled)."""
        return True

    def velocity_trim(self) -> np.ndarray:
        """Added to the aligning velocity command (world x, y): a pick-up corrects the FC's
        velocity error with it; a landing adds nothing."""
        return np.zeros(2)

    def aim_offset(self) -> np.ndarray:
        """What goes over the target, from the body origin (world x, y): the drone itself
        when landing, its claw when picking something up."""
        return np.zeros(2)

    def _align(self, seen_recently: bool) -> None:
        p, est = self.p, self.v.estimate
        if self.target is None:
            return
        err = self.target - self.aim_offset() - self.odom[:2]
        dist = float(np.linalg.norm(err))
        h = self.height_above_pad()
        if self.phase is not Phase.FINAL:
            unseen = self.now - self.last_seen
            # Below final_h the target no longer fits the frame. Commit blind only when
            # close and not drifting: from here on nothing can correct the error.
            # (Less what the mission knows the estimate to be off by: see velocity_trim.)
            drift = float(np.hypot(*(est.velocity[:2] - self.velocity_trim())))
            ye = self.yaw_error()
            yaw_ok = ye is None or abs(ye) < math.radians(p.yaw_tol_deg)
            if (h < self.final_h and unseen > 0.5 * p.lost_hold_s
                    and dist < min(0.15, 1.5 * self.commit_radius(h))
                    and drift < min(0.15, p.commit_drift_mps) and yaw_ok
                    and self.steady()):  # fmt: skip
                self._set(Phase.FINAL, f"target too close to see at {h:.2f} m, committing")
                return
            if unseen > p.lost_hold_s:
                if self.phase is not Phase.LOST:
                    self.losses += 1
                    self._set(Phase.LOST, f"target lost at {h:.1f} m, holding")
                    self.alt_sp = min(est.altitude + 1.5, self.search_alt)
                    # Lost below the commit height (too close, or slid off the marker):
                    # hovering there leaves the flow sensor at the edge of its range and
                    # the drone drifts (indoors, into the furniture). Rise to just above it
                    # at once, then climb as usual if that does not bring the marker back.
                    low = p.hold_above_final and h < self.final_h
                    self._rise_alt = est.altitude + 1.5 * self.final_h - h if low else None
                if unseen > p.lost_search_s:
                    self.retries += 1
                    if self.retries > p.max_retries:
                        self._set(Phase.ABORT, "too many retries, landing in place")
                        return
                    self.n_obs = 0
                    self._align_start = None  # a new attempt gets the full align time
                    self._waypoints = self._spiral()
                    self.alt_sp = self.search_alt
                    self._set(Phase.SEARCH, "searching again")
                    return
                if unseen > p.lost_climb_s:
                    vz = self._hold_alt(self.alt_sp)
                elif self._rise_alt is not None:
                    vz = self._hold_alt(self._rise_alt)
                else:
                    vz = 0.0
                vxy = np.clip(self.align_kp * err, -0.5, 0.5)
                self.cmd.send(vxy[0], vxy[1], vz, self._yaw_rate())
                return
            if self.phase is Phase.LOST and seen_recently:
                self._set(Phase.ALIGN, "target re-acquired")
            if (h < self.final_h and dist < self.commit_radius(h) and drift < p.commit_drift_mps
                    and yaw_ok and self.steady()):  # fmt: skip
                self._set(Phase.FINAL, f"committing at {h:.2f} m, error {dist:.2f} m")

        final = self.phase is Phase.FINAL
        if final:  # touch down with (almost) no sideways speed, or the legs trip it over
            vmax = min(0.3, 0.05 + 0.4 * max(est.altitude - 0.1, 0.0))
        else:
            vmax = min(p.cruise_speed, 0.3 + 0.4 * max(h, 0.0))
        vxy = self.align_kp * err
        n = float(np.linalg.norm(vxy))
        if n > vmax:
            vxy *= vmax / n
        vxy = vxy + self.velocity_trim()
        cone = 0.15 + 0.12 * h  # ~7 deg off the vertical: the target stays well in view
        rate = p.descent_fast if h > p.slow_below else p.descent_slow
        # Last stretch before the commit height: descend at full rate only within the commit
        # radius, creep while centring, and below final_h hold until centred. With the
        # wider cone the drone would arrive at final_h off centre, never commit, and touch
        # down in ALIGN with that error.
        approach = h < self.final_h + 0.3
        if approach:
            cone = min(cone, self.commit_radius(h))
        if final:
            vz = -p.descent_final
        elif p.hold_above_final and h < self.final_h:
            # Not committed yet: centre here, do not drift down onto the dock. Hold the
            # height (from the marker, while it is seen), not just zero speed: this low the
            # rangefinder is near its minimum, the estimate misses a 0.1 m/s sink, and a
            # drone told "vz = 0" settles onto the dock.
            vz = float(np.clip(3.0 * (self.final_h - 0.02 - h), -0.05, 0.15))
        elif dist < cone:
            vz = -rate
        elif dist < 2 * cone and h > self.final_h:
            vz = -0.3 * rate
        else:
            vz = 0.0
        self.cmd.send(vxy[0], vxy[1], vz, self._yaw_rate())

    # ---- results -------------------------------------------------------------------------
    def report(self) -> LandingReport:
        """The result so far; once the mission is over, the one taken when it ended (a
        window keeps the simulation running after it, and the clock must not)."""
        if self._final is not None:
            return self._final
        s, st = self.v.state, self.vision.stats
        landed = self.phase is Phase.LANDED
        on_ground = self.phase in (Phase.LANDED, Phase.OFF_PAD)
        # Error from where the target really is (the hint is only the GPS guess of it).
        miss = s.position[:2] - np.array(self.target_cfg.xy)
        err = float(np.hypot(*miss)) if on_ground else None
        report = LandingReport(
            profile=self.v.cfg.name,
            phase=self.phase,
            landed=landed,
            error_m=err,
            flight_time_s=s.time,
            retries=self.retries,
            losses=self.losses,
            detections=st.detections,
            frames=st.captured,
            dropped_busy=st.dropped_busy,
            lost_link=st.lost_link,
            max_latency_s=st.max_latency,
            mean_compute_load=self._load_sum / max(self._load_n, 1),
            energy_mah=s.battery_used_mah,
            log=list(self.log),
        )
        if self.done:
            self._final = report
        return report


def run_landing(
    vehicle: Vehicle,
    params: LandingParams | None = None,
    seed: int = 0,
    max_time: float = 150.0,
    on_step=None,
    detector: str = "aruco",
    target=None,
) -> LandingReport:
    """Fly one complete precision landing headless. ``on_step(mission)`` runs every step.
    ``target``: a ``perception.target.Target`` (a dock's markers); None: the field's."""
    pipeline = VisionPipeline(vehicle, seed=seed, detector=detector, target=target)
    try:
        channel = CommandChannel(vehicle, pipeline.onboard, seed=seed)
        mission = PrecisionLanding(vehicle, pipeline, channel, params, seed=seed)
        while vehicle.state.time < max_time and mission.phase not in DONE:
            mission.update()
            vehicle.step()
            if on_step is not None:
                on_step(mission)
        if mission.phase not in DONE:
            mission.log.append((vehicle.state.time, "timeout"))
        return mission.report()
    finally:
        pipeline.close()
