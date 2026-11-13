"""Docking: fly back to a charging dock in a room (or a yard), land on it, and charge.

One flight: the room (its floor, light and furniture from the seed), the dock somewhere on
its open floor at a random heading, the drone on the floor >= 1.5 m away at a random
heading. The drone knows where it left the dock only as well as its odometry does
(``hint_error_m``), searches for the big marker, aligns its heading to the dock's
contacts if they need it, descends on the small marker and lands. ``DockMonitor`` then
says, from where MuJoCo has put the settled drone and its feet, whether it would charge.

Success is "charging", not "landed close": a landing 1 cm off with a foot across a gap
shorts the supply; one 4 cm off with each polarity under a foot charges.
"""

from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass

import numpy as np

from drone_sim.config import DroneConfig, load_profile
from drone_sim.dock import (
    FOOT_TRAVEL_M,
    Dock,
    DockMonitor,
    DockResult,
    design,
    dock_assets,
    dock_xml,
)
from drone_sim.missions.precision_landing import LandingParams, LandingReport, run_landing
from drone_sim.perception.target import Target
from drone_sim.physics.room import Room, room_scene, with_surface_sensors
from drone_sim.physics.scene import Airframe, leg_geometry
from drone_sim.physics.wind import WindConfig

MICRO_FOOT_SPAN = 0.0456  # the micro's feet (the docks are drawn for it)
MIN_START_M = 1.5
DRIFT_MARGIN_M = 0.3  # optical-flow odometry over a few metres of flight [E]
SETTLE_S = 1.0  # after the touchdown: let the feet slide and stop before judging
# Landed but not charging (the TP4056's CHRG pin stays high: no current from the dock):
# take off and land again, this many times. Each try has this long.
CHARGE_RETRIES = 2
RETRY_TIME_S = 60.0


@dataclass
class DockingReport:
    landing: LandingReport
    dock: DockResult | None  # None: never touched down
    dock_name: str
    surface: str
    start_m: float  # start point to the dock
    attempts: int = 1  # landings flown (a retry follows one that did not charge)
    first_charging: bool = False  # whether the first landing charged

    @property
    def charging(self) -> bool:
        # On the dock with its contacts made, it charges, whether it landed there as planned
        # or gave up over it (an abort lands in place).
        return self.dock is not None and self.dock.charging

    def summary(self) -> str:
        if self.dock is None:
            return f"{self.landing.summary()}; not on the dock"
        d = self.dock
        yaw = "" if d.yaw_error_deg is None else f", heading off {d.yaw_error_deg:+.1f} deg"
        state = "CHARGING" if self.charging else "not charging"
        return (f"{state}: {d.reason}; {d.offset_m * 100:.1f} cm from the landing point{yaw}; "
                f"{self.landing.summary()}")  # fmt: skip


def dock_for(cfg: DroneConfig, name: str, big_marker_m: float | None = None) -> Dock:
    """Dock ``name`` built for this drone's feet. The search marker grows with the drone
    (a bigger drone searches higher) unless given."""
    xy, *_ = leg_geometry(Airframe.from_config(cfg))
    span = 2 * abs(xy[0][0])
    big = big_marker_m if big_marker_m is not None else 0.12 * span / MICRO_FOOT_SPAN
    return design(name, span, big)


def target_for(dock: Dock, x: float, y: float, yaw_deg: float) -> Target:
    big = dock.search_marker
    return Target(
        f"dock {dock.name}",
        (x, y),
        big.size_m,
        26.0,
        markers=tuple((m.marker_id, m.size_m, m.x, m.y) for m in dock.markers),
        yaw_deg=yaw_deg,
        land_yaw_deg=dock.land_yaw_deg,
        final_size_m=dock.final_marker.size_m,
    )


def ceiling_clearance(cfg: DroneConfig) -> float:
    """How far below the ceiling a drone searches indoors: 0.8 m for the micro (flown), more
    for a bigger one, whose props reach higher and which stops its climb later [E]."""
    size = Airframe.from_config(cfg).arm_length + cfg.propeller.diameter / 2
    return 0.8 + 2.0 * max(0.0, size - 0.1)


def _inside(v: float, lo: float, hi: float, margin: float) -> float:
    """``v`` moved at least ``margin`` inside [lo, hi] (the middle if it is too narrow)."""
    if not margin:
        return v
    if hi - lo <= 2 * margin:
        return (lo + hi) / 2
    return min(max(v, lo + margin), hi - margin)


def layout(
    room: Room, dock: Dock, seed: int, start_margin_m: float = 0.0
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Where the dock (x, y, yaw deg) and the drone's start (x, y, yaw deg) are. The start
    keeps ``start_margin_m`` from the edges of the open floor (the sweeps, flown with the
    micro, use 0: their results stay as published)."""
    rng = random.Random(seed * 7919 + 17)
    x0, x1, y0, y1 = room.bounds
    r = 0.5 * math.hypot(*dock.size_m) + abs(dock.board_offset_y)  # keep the board inside
    dx = rng.uniform(x0 + r, x1 - r) if x1 - x0 > 2 * r else (x0 + x1) / 2
    dy = rng.uniform(y0 + r, y1 - r) if y1 - y0 > 2 * r else (y0 + y1) / 2
    dock_pose = (dx, dy, rng.uniform(-180.0, 180.0))
    best, best_d = None, -1.0
    for _ in range(200):
        sx, sy = (
            _inside(rng.uniform(x0, x1), x0, x1, start_margin_m),
            _inside(rng.uniform(y0, y1), y0, y1, start_margin_m),
        )
        d = math.hypot(sx - dx, sy - dy)
        if d >= MIN_START_M:
            best = (sx, sy)
            break
        if d > best_d:
            best, best_d = (sx, sy), d
    return dock_pose, (best[0], best[1], rng.uniform(-180.0, 180.0))


@dataclass
class DockSetup:
    """A dock placed in a room or a world, and what flying to it needs."""

    scene: object  # physics.room.SceneParts: the room with the dock in it, the drone's start
    cfg: DroneConfig  # the profile with the room's sensors (floor, sun) and auto exposure
    dock: Dock
    pose: tuple[float, float, float]  # the dock's x, y, yaw deg
    start: tuple[float, float, float]  # the drone's
    target: Target  # what the CV looks for
    params: LandingParams  # how the landing flies here


def dock_setup(
    cfg: DroneConfig,
    dock: str | Dock = "strips_aligned",
    room: Room | None = None,
    seed: int = 0,
    sun: str = "none",
    friction: float | None = None,
    hint_error_m: float | None = None,
    commit_radius_m: float = 0.03,
    commit_drift_mps: float = 0.1,
    start_margin_m: float = 0.0,
) -> DockSetup:
    """The dock somewhere on the room's open floor and the drone >= 1.5 m away (both from
    the seed), the scene with it, and the landing's settings for this room. Shared by the
    docking flights and the flight window (``fly --world``), so G there flies the same
    landing as ``drone-sim dock``."""
    room = room or Room(seed=seed)
    d = dock_for(cfg, dock) if isinstance(dock, str) else dock
    if friction is not None:
        d = dataclasses.replace(d, friction=friction)
    (dx, dy, dyaw), (sx, sy, syaw) = layout(room, d, seed, start_margin_m)

    files, axml = dock_assets(d)
    # A world (worlds/catalog.Place) builds its own scene, in its own light, and the
    # camera's auto exposure follows that light; a drawn room is lit as it always was.
    build = getattr(room, "scene_parts", None) or (lambda *a: room_scene(room, *a))
    scene = dataclasses.replace(
        build(dock_xml(d, dx, dy, dyaw), files, axml),
        spawn_xy=(sx, sy),
        spawn_yaw_deg=syaw,
    )
    if hasattr(room, "with_camera"):
        cfg = room.with_camera(cfg)
        sun = room.rangefinder_sun if sun == "none" else sun
    cfg = with_surface_sensors(cfg, room, sun)
    if hint_error_m is None:
        hint_error_m = 1.0 if room.outdoor else 0.3
    # The contacts reach ~10 cm past the feet: commit to the blind touchdown within 3 cm and
    # 10 cm/s (flown: 1.5 cm and 5 cm/s gave no better landings in calm air, and in a 3 m/s
    # wind the 3S then seldom got that still and gave up off the dock, 22 of 50 charging
    # against 39; 5 cm and 15 cm/s are the same within the noise: docs/dock.md), and
    # touch down gently (a hard landing bounces the feet off their contacts).
    precise = dict(
        commit_radius_m=commit_radius_m,
        commit_drift_mps=commit_drift_mps,
        descent_final=0.25,
        descent_slow=0.2,
        hold_above_final=True,
    )
    # Keep the search clear of the furniture by the odometry's drift too: at a search
    # height of ~0.9 m a drone that drifts 0.2 m past the bounds lands on a table.
    x0, x1, y0, y1 = room.bounds
    m = DRIFT_MARGIN_M
    bounds = (x0 + m, x1 - m, y0 + m, y1 - m)
    if room.outdoor:
        params = LandingParams(hint_error_m=hint_error_m, bounds=bounds, **precise)
    else:  # under the ceiling, and slower: walls are close
        params = LandingParams(
            hint_error_m=hint_error_m,
            bounds=bounds,
            **precise,
            min_search_alt=0.5,
            max_search_alt=room.height_m - ceiling_clearance(cfg),
            cruise_speed=1.0,
            search_speed=0.5,
            descent_fast=0.4,
            slow_below=1.0,
        )
    target = target_for(d, dx, dy, dyaw)
    return DockSetup(scene, cfg, d, (dx, dy, dyaw), (sx, sy, syaw), target, params)


def fly_docking(
    profile: DroneConfig | str,
    dock: str | Dock = "strips_aligned",
    room: Room | None = None,
    seed: int = 0,
    detector: str = "aruco",
    draft_mps: float = 0.0,
    sun: str = "none",
    friction: float | None = None,
    hint_error_m: float | None = None,
    sensors: str = "realistic",
    max_time: float = 120.0,
    foot_travel_m: float = FOOT_TRAVEL_M,
    commit_radius_m: float = 0.03,
    commit_drift_mps: float = 0.1,
    charge_retries: int = CHARGE_RETRIES,
) -> DockingReport:
    """One docking flight. ``draft_mps``: indoors a fan or an open window (no height
    profile), outdoors the wind at 10 m. ``hint_error_m``: how far the drone's memory of
    the dock is off (None: 0.3 m indoors, odometry over a few metres; 1.0 m in a yard) [E].
    ``foot_travel_m``: the feet's spring travel (0: rigid feet). ``charge_retries``: landed
    but no charge current (the CHRG pin), take off and land again up to this many times."""
    from drone_sim.vehicle import Vehicle

    cfg = profile if isinstance(profile, DroneConfig) else load_profile(profile)
    room = room or Room(seed=seed)
    setup = dock_setup(cfg, dock, room, seed, sun, friction, hint_error_m,
                       commit_radius_m, commit_drift_mps)  # fmt: skip
    d, (dx, dy, _), (sx, sy, _) = setup.dock, setup.pose, setup.start
    wind = WindConfig(
        speed_mps=draft_mps,
        direction_deg=random.Random(seed).uniform(0, 360),
        gust_mps=0.25 * draft_mps,
        shear=room.outdoor,
    )
    vehicle = Vehicle(setup.cfg, wind=wind, sensors=sensors, seed=seed, scene=setup.scene)
    params, target = setup.params, setup.target
    sim = vehicle.sim
    monitor = DockMonitor(sim.model, sim.data, d, foot_travel_m)
    landing = run_landing(
        vehicle,
        params,
        seed=seed,
        max_time=max_time,
        on_step=lambda _m: monitor.watch(),
        detector=detector,
        target=target,
    )

    def settle():
        t_end = vehicle.state.time + SETTLE_S
        while vehicle.state.time < t_end and not vehicle.state.crashed:
            vehicle.step()
            monitor.watch()
        res = monitor.result(sim.body_id)
        if vehicle.state.crashed:  # it fell over while settling
            res = dataclasses.replace(res, charging=False, reason="crashed while settling")
        return res

    result = settle() if landing.error_m is not None else None
    attempts = 1
    first = result is not None and result.charging
    # The drone reads the charger's CHRG pin: on the ground with no charge current, it tries
    # again from where it sits, the dock right under it (its own position is the hint). Not
    # after a prop strike (a damaged prop) or a crash.
    # Only after a landing on the dock (LANDED): a mission that gave up landed in place,
    # maybe metres away, and "the dock under it" would be wrong.
    while (result is not None and not result.charging and not result.prop_strike
           and landing.phase.value == "LANDED" and not vehicle.state.crashed
           and attempts <= charge_retries):  # fmt: skip
        attempts += 1
        est = vehicle.estimate.position
        retry = dataclasses.replace(
            params, hint_xy=(float(est[0]), float(est[1])), hint_error_m=0.0
        )
        landing = run_landing(
            vehicle,
            retry,
            seed=seed + 101 * attempts,
            max_time=vehicle.state.time + RETRY_TIME_S,
            on_step=lambda _m: monitor.watch(),
            detector=detector,
            target=target,
        )
        if landing.phase.value == "CANCELLED":  # could not take off (tilted): stay
            break
        if landing.error_m is None:  # did not get down within the try: the last result stands
            break
        result = settle()
    return DockingReport(
        landing, result, d.name, room.surface, float(np.hypot(sx - dx, sy - dy)), attempts, first
    )


# ---- many flights ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One docking setup, flown over many seeds (each its own room layout and start)."""

    label: str
    airframe: str = "esp32_mini"  # a profile, or "build:<name>" (flies as missions.matrix)
    dock: str = "strips_aligned"
    surface: str = "laminate"  # room.SURFACES; grass / paving / concrete: a yard
    draft_mps: float = 0.0
    sun: str = "none"
    friction: float | None = None
    foot_travel_m: float = FOOT_TRAVEL_M
    hint_error_m: float | None = None
    room_file: str = ""  # a real room (physics/room.py load_room) instead of a drawn one
    world: str = ""  # a world (worlds/catalog.py) instead: a house, an apartment, a yard
    light: str = ""  # its light (worlds/catalog.py: day, evening, night; noon, ...)
    rangefinder_max_m: float | None = None  # another ToF (VL53L0X: ~1.2 m indoors)


_3S = "build:local_a2212_3s"
SWEEP: tuple[Case, ...] = (
    # which dock (the micro, at home)
    Case("strips_aligned"),
    Case("strips", dock="strips"),
    Case("plates", dock="plates"),
    Case("funnel", dock="funnel"),
    # what the recommended dock forgives
    Case("carpet", surface="carpet"),
    Case("plain floor", surface="plain"),
    Case("fan 0.5 m/s", draft_mps=0.5),
    Case("fan 1 m/s", draft_mps=1.0),
    Case("friction 0.3", friction=0.3),
    Case("friction 0.5", friction=0.5),
    Case("rigid feet", foot_travel_m=0.0),
    Case("hint off 0.6 m", hint_error_m=0.6),
    # what Tashkent shops sell: a VL53L0X (ST: up to ~1.2 m indoors in its default mode)
    # instead of the profile's VL53L1X
    Case("VL53L0X (local)", rangefinder_max_m=1.2),
    # the 3S build in the yard (its dock built for its feet)
    Case("3S yard", airframe=_3S, surface="grass"),
    Case("3S yard strips", airframe=_3S, dock="strips", surface="grass"),
    Case("3S yard wind 3", airframe=_3S, surface="grass", draft_mps=3.0),
    Case("3S paving sun", airframe=_3S, surface="paving", sun="daylight"),
)


def case_config(case: Case) -> DroneConfig:
    if case.airframe.startswith("build:"):
        from drone_sim.missions.matrix import Cell, cell_config

        # as flown in the hardware matrix: video to the PC, the wide lens, optical flow
        cfg = cell_config(
            Cell(case.airframe, cv_on="ground", camera="ov2640_wide", position="flow")
        )
    else:
        cfg = load_profile(case.airframe)
    if case.rangefinder_max_m is not None:
        s = dataclasses.replace(cfg.sensors, rangefinder_max_m=case.rangefinder_max_m)
        cfg = dataclasses.replace(cfg, sensors=s)
    return cfg


def check_case(case: Case) -> None:
    """Raise ValueError (or OSError) if this setup cannot fly at all: a typo in a name, a bad
    room file. ``fly_case`` would report it as a flight that did not charge."""
    from drone_sim.physics.room import SUN, SURFACES, load_room

    if case.surface not in SURFACES:
        raise ValueError(f"surface {case.surface!r}: choose from {', '.join(SURFACES)}")
    if case.sun not in SUN:
        raise ValueError(f"sun {case.sun!r}: choose from {', '.join(SUN)}")
    if case.room_file:
        load_room(case.room_file)
    if case.world:
        from drone_sim.worlds import catalog

        catalog.place(case.world, case.light or None)  # its name, light, and the download
    dock_for(case_config(case), case.dock)  # the dock name and the airframe


def fly_case(case: Case, seed: int) -> dict:
    from drone_sim.physics.room import SURFACES, load_room, yard

    if case.world:
        from drone_sim.worlds import catalog

        room = catalog.place(case.world, case.light or None, seed)
    elif case.room_file:
        room = dataclasses.replace(load_room(case.room_file), seed=seed)
    elif SURFACES[case.surface].outdoor:
        room = yard(case.surface, seed=seed)
    else:
        room = Room(surface=case.surface, seed=seed)
    row = {"case": case.label, "seed": seed}
    try:
        r = fly_docking(
            case_config(case),
            case.dock,
            room=room,
            seed=seed,
            draft_mps=case.draft_mps,
            sun=case.sun,
            friction=case.friction,
            hint_error_m=case.hint_error_m,
            foot_travel_m=case.foot_travel_m,
        )
    except Exception as e:  # a setup that cannot even start
        return row | {"phase": "ERROR", "charging": False, "reason": str(e)[:200]}
    d = r.dock
    return row | {
        "phase": r.landing.phase.value,
        "charging": r.charging,
        "reason": "" if d is None else d.reason,
        "offset_cm": "" if d is None else round(d.offset_m * 100, 2),
        "yaw_error_deg": "" if d is None or d.yaw_error_deg is None else round(d.yaw_error_deg, 2),
        "tilt_deg": "" if d is None else round(d.tilt_deg, 1),
        "prop_strike": False if d is None else d.prop_strike,
        "flight_time_s": round(r.landing.flight_time_s, 1),
        "start_m": round(r.start_m, 2),
        "attempts": r.attempts,
        "first_charging": r.first_charging,
    }


def _task(args: tuple[Case, int]) -> dict:
    import cv2

    cv2.setNumThreads(1)
    return fly_case(*args)


def sweep(cases=SWEEP, runs: int = 50, seed0: int = 0, jobs: int | None = None, on_row=None):
    """Every case over the same seeds; rows in the order they finish."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    tasks = [(c, seed0 + i) for c in cases for i in range(runs)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for f in as_completed([pool.submit(_task, t) for t in tasks]):
            rows.append(f.result())
            if on_row is not None:
                on_row(rows[-1])
    return rows


def format_sweep(rows: list[dict], cases=SWEEP) -> str:
    from collections import Counter

    from drone_sim.missions.matrix import wilson

    lines = [f"{'case':18s} {'charging':>9s} {'95 % CI':>11s} {'offset p50/p90':>15s}  failures"]
    for c in cases:
        rr = [r for r in rows if r["case"] == c.label]
        if not rr:
            continue
        k, n = sum(bool(r["charging"]) for r in rr), len(rr)
        lo, hi = wilson(k, n)
        offs = [float(r["offset_cm"]) for r in rr if r.get("offset_cm") not in ("", None)]
        p = np.percentile(offs, [50, 90]) if offs else (math.nan, math.nan)
        why = Counter(r["reason"] or r["phase"] for r in rr if not r["charging"])
        top = ", ".join(f"{w} x{m}" for w, m in why.most_common(3))
        lines.append(
            f"{c.label:18s} {k:4d}/{n:<4d} {lo * 100:4.0f}-{hi * 100:3.0f} % "
            f"{p[0]:6.1f}/{p[1]:5.1f} cm  {top}"
        )
    return "\n".join(lines)
