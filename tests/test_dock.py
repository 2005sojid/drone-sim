"""Charging docks: the contact patterns, whether feet charge, the scene, and real flights."""

from __future__ import annotations

import dataclasses
import itertools
import math

import mujoco
import numpy as np
import pytest

from drone_sim import dock as dk
from drone_sim.dock import (
    _GAP,
    CONTACT_THICKNESS_M,
    DOCKS,
    Contact,
    DockMonitor,
    charge_probability,
    cut_hole,
    design,
    dock_assets,
    dock_xml,
    foot_polarities,
    strips,
    would_charge,
)
from drone_sim.physics.room import Room, room_scene
from drone_sim.vehicle import Vehicle

R = 0.0228  # the micro's feet: +-22.8 mm
FEET = np.array([[R, R], [R, -R], [-R, R], [-R, -R]])
FOOT_R = 0.002


def _gl_available() -> bool:
    try:
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        mujoco.Renderer(model, 8, 8).close()
        return True
    except Exception:
        return False


needs_gl = pytest.mark.skipif(not _gl_available(), reason="no OpenGL for offscreen rendering")


def _feet(x: float, y: float, yaw_deg: float) -> np.ndarray:
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[x + c * fx - s * fy, y + s * fx + c * fy] for fx, fy in FEET])


# ---- the patterns ------------------------------------------------------------------------------


@pytest.mark.parametrize("centred", [True, False])
def test_strips_alternate_with_the_gap_between_them_and_fill_the_area(centred):
    cs = strips(0.26, 0.044, 0.003, -0.1, 0.1, centred=centred)
    xs = sorted(cs, key=lambda c: c.x0)
    assert xs[0].x0 == pytest.approx(-0.13) and xs[-1].x1 == pytest.approx(0.13)
    for a, b in itertools.pairwise(xs):
        assert b.x0 - a.x1 == pytest.approx(0.003)
        assert a.polarity == -b.polarity
    inner = [c for c in xs if c is not xs[0] and c is not xs[-1]]
    assert all(c.x1 - c.x0 == pytest.approx(0.041) for c in inner)
    # centred: a strip across the middle; otherwise a gap there
    middle = [c for c in xs if c.x0 < 0 < c.x1]
    assert bool(middle) == centred


def test_the_hole_for_the_small_marker_removes_its_square_and_leaves_no_slivers():
    cs = strips(0.26, 0.044, 0.003, -0.13, 0.13)
    half = 0.02
    cut = cut_hole(cs, half)

    def area(contacts, x0=-1, x1=1, y0=-1, y1=1):
        return sum(
            max(0.0, min(c.x1, x1) - max(c.x0, x0)) * max(0.0, min(c.y1, y1) - max(c.y0, y0))
            for c in contacts
        )

    assert area(cut, -half, half, -half, half) == pytest.approx(0.0, abs=1e-12)
    removed = area(cs, -half, half, -half, half)
    # what else goes is only tape narrower than 5 mm beside the hole (nobody lays that)
    lost = area(cs) - removed - area(cut)
    assert -1e-12 < lost < 4 * 0.005 * 2 * half
    assert all(min(c.x1 - c.x0, c.y1 - c.y0) > 0.005 for c in cut)
    assert lost > 1e-6  # this layout has such slivers: the test sees them dropped


@pytest.mark.parametrize("name", list(DOCKS))
def test_no_marker_covers_a_contact_and_ids_differ(name):
    DOCKS[name].check()


def test_a_dock_for_bigger_feet_scales_the_pattern_but_not_the_gap():
    big = design("strips_aligned", 2 * 0.0456)
    small = DOCKS["strips_aligned"]
    width = lambda d: sorted(c.x1 - c.x0 for c in d.contacts)[-1]  # noqa: E731
    assert width(big) == pytest.approx(2 * 0.042 - _GAP)
    assert width(small) == pytest.approx(0.042 - _GAP)
    gaps = sorted({round(b.x0 - a.x1, 6) for a, b in _neighbours(big)})
    assert gaps == [round(_GAP, 6)]
    # the area grows by the feet's span only (the landing error does not scale)
    assert big.size_m[0] - small.size_m[0] == pytest.approx(0.0456)
    assert big.final_marker.size_m == pytest.approx(2 * small.final_marker.size_m)


def _neighbours(d):
    row = sorted((c for c in d.contacts if c.y0 < -0.05), key=lambda c: c.x0)
    return itertools.pairwise(row)


# ---- would these feet charge? ------------------------------------------------------------------


def test_a_domed_foot_reaches_a_contact_edge_only_within_sqrt_2rt():
    d = DOCKS["plates"]  # the + plate ends at x = -1.5 mm
    reach = math.sqrt(2 * FOOT_R * CONTACT_THICKNESS_M - CONTACT_THICKNESS_M**2)
    edge = -_GAP / 2
    assert foot_polarities(d, edge + reach - 1e-5, -0.05, FOOT_R) == {1}
    assert foot_polarities(d, edge + reach + 1e-5, -0.05, FOOT_R) == set()


def test_a_foot_across_a_narrow_gap_shorts():
    d = dataclasses.replace(
        DOCKS["plates"],
        contacts=(Contact(1, -0.1, -0.1, -0.0005, 0.1), Contact(-1, 0.0005, -0.1, 0.1, 0.1)),
    )
    feet = _feet(0.0, 0.0, 45.0)  # one foot on each plate, two right on the 1 mm slit
    assert foot_polarities(d, 0.0, 0.0, FOOT_R) == {1, -1}
    assert not would_charge(d, feet, FOOT_R)
    assert would_charge(d, _feet(0.0, 0.0, 0.0), FOOT_R)  # feet clear of the slit


def test_plates_charge_only_while_each_side_keeps_its_feet():
    d = DOCKS["plates"]
    assert would_charge(d, _feet(0.0, 0.0, 0.0), FOOT_R)
    assert would_charge(d, _feet(0.015, 0.0, 0.0), FOOT_R)
    assert not would_charge(d, _feet(0.025, 0.0, 0.0), FOOT_R)  # all four on one plate
    # turned 45 deg: two feet on the slit, one on each plate, still charging; 3.4 cm to
    # the side the four are on one plate
    assert would_charge(d, _feet(0.0, 0.0, 45.0), FOOT_R)
    assert not would_charge(d, _feet(0.034, 0.0, 45.0), FOOT_R)


def test_the_turned_strips_charge_wherever_the_aligned_drone_lands():
    d = DOCKS["strips_aligned"]
    yaw = d.land_yaw_deg
    hits = [
        would_charge(d, _feet(x, y, yaw), FOOT_R)
        for x in np.linspace(-0.08, 0.08, 33)
        for y in np.linspace(-0.08, 0.08, 33)
    ]
    assert np.mean(hits) > 0.95
    # and the reason for the turn: square to strips at the feet's pitch, both pairs share
    # a phase, so a landing that puts one pair in a gap puts both
    square = design("strips_aligned")
    square = dataclasses.replace(
        square,
        contacts=cut_hole(strips(0.26, 0.0456, _GAP, -0.13, 0.13, centred=False), 0.0197),
        land_yaw_deg=0.0,
    )
    assert not would_charge(square, _feet(0.0228, 0.03, 0.0), FOOT_R)
    assert would_charge(d, _feet(0.0228, 0.03, yaw), FOOT_R)


def test_the_designs_rank_as_documented():
    p = {n: charge_probability(DOCKS[n], FEET, FOOT_R, n=3000) for n in DOCKS}
    assert p["strips_aligned"] > 0.96
    assert 0.90 < p["strips"] < p["strips_aligned"]
    assert 0.45 < p["plates"] < 0.70
    assert p["funnel"] < 0.2  # as a flat pattern; its walls slide some feet in when flown


# ---- the scene and the contacts MuJoCo makes ---------------------------------------------------


def _stand(dock, x, y, yaw_deg, travel=dk.FOOT_TRAVEL_M):
    """Drop the micro, motors off, from 1.5 mm onto the dock; settle; judge."""
    files, axml = dock_assets(dock)
    v = Vehicle(
        "esp32_mini",
        sensors="ideal",
        scene=room_scene(Room(furniture=0), dock_xml(dock, 0, 0, 0), files, axml),
    )
    m, d = v.sim.model, v.sim.data
    mon = DockMonitor(m, d, dock, travel)
    rest = 0.014 + dock.top_z + 0.0015  # the body sits 14 mm above its feet' bottoms
    d.qpos[:3] = [x, y, rest]
    a = math.radians(yaw_deg)
    d.qpos[3:7] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
    for _ in range(750):
        mujoco.mj_step(m, d)
    return mon.result(v.sim.body_id), mon, v


@pytest.mark.parametrize(
    "x, y, yaw",
    [(0.0, 0.0, 30.0), (0.03, 0.01, 30.0), (0.021, 0.0, 0.0), (0.05, -0.02, 75.0), (0.0, 0.0, 0.0)],
)
def test_the_feet_where_mujoco_puts_them_charge_as_the_geometry_says(x, y, yaw):
    d = DOCKS["strips_aligned"]
    res, mon, v = _stand(d, x, y, yaw)
    sim = v.sim
    rot = sim.data.xmat[mon.dock_body].reshape(3, 3)
    feet = np.array([mon._foot(g, rot, sim.data.xpos[mon.dock_body])[:2] for g in mon.legs])
    assert res.tilt_deg < 1.0
    assert sum(res.foot_forces_n) == pytest.approx(0.0341 * 9.81, rel=0.02)  # its weight
    assert res.charging == would_charge(d, feet, FOOT_R)
    # and MuJoCo itself has each loaded foot on the copper the geometry says it is on
    # (fails if dock_xml drops or moves the contact boxes)
    for (fx, fy), force, mj in zip(feet, res.foot_forces_n, res.touching, strict=True):
        if force > 0.01:
            assert mj == foot_polarities(d, fx, fy, FOOT_R), (fx, fy, force)


def test_rigid_feet_rock_on_the_copper_step_and_sprung_ones_touch():
    """A rigid frame stands on two diagonal feet over 0.1 mm copper; one that touched
    with all four in the geometry may then miss a polarity."""
    d = DOCKS["strips"]
    pose = (0.0, 0.035, math.degrees(1.1))
    rigid, _, _ = _stand(d, *pose, travel=0.0)
    sprung, _, _ = _stand(d, *pose)
    loaded = sum(f > 0.01 for f in rigid.foot_forces_n)
    assert loaded < 4
    assert sprung.feet_plus + sprung.feet_minus > rigid.feet_plus + rigid.feet_minus


def test_a_foot_does_not_tunnel_into_the_thin_copper():
    """Dropped from 10 mm (0.44 m/s, harder than any landing here): MuJoCo's soft contact
    lets the foot sink ~2 mm, past the middle of a 0.1 mm box; the contact boxes reach
    into the board so the copper still pushes it up."""
    d = DOCKS["strips"]
    files, axml = dock_assets(d)
    v = Vehicle(
        "esp32_mini",
        sensors="ideal",
        scene=room_scene(Room(furniture=0), dock_xml(d, 0, 0, 0), files, axml),
    )
    m, data = v.sim.model, v.sim.data
    data.qpos[:3] = [0.03, 0.01, 0.014 + d.top_z + 0.010]
    for _ in range(1500):
        mujoco.mj_step(m, data)
    mon = DockMonitor(m, data, d)
    res = mon.result(v.sim.body_id)
    assert sum(res.foot_forces_n) == pytest.approx(0.0341 * 9.81, rel=0.02)
    assert max(res.foot_forces_n) < 0.2  # not clamped between two boxes
    assert abs(float(data.qvel[2])) < 1e-3


def test_the_funnel_walls_have_the_designed_slope():
    d = DOCKS["funnel"]
    gd = d.guide
    files, axml = dock_assets(d)
    yaw = 35.0
    v = Vehicle(
        "esp32_mini",
        sensors="ideal",
        scene=room_scene(Room(furniture=0), dock_xml(d, 0.4, -0.3, yaw), files, axml),
    )
    m, data = v.sim.model, v.sim.data
    data.qpos[:3] = [3, 3, 1]
    mujoco.mj_forward(m, data)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    tan = math.tan(math.radians(gd.slope_deg))
    reach = gd.pocket_m / 2 + gd.height_m / tan
    gid = np.zeros(1, np.int32)
    for ang in (0, 90, 180, 270):
        ux, uy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        for r in np.linspace(gd.pocket_m / 2 + 0.002, reach - 0.002, 4):
            lx, ly = r * ux, r * uy
            wx, wy = 0.4 + c * lx - s * ly, -0.3 + s * lx + c * ly
            dist = mujoco.mj_ray(m, data, np.array([wx, wy, 0.5]), np.array([0, 0, -1.0]),
                                 None, 1, -1, gid)  # fmt: skip
            want = d.thickness_m + (r - gd.pocket_m / 2) * tan
            assert 0.5 - dist == pytest.approx(want, abs=2e-4)


# ---- seeing the dock ---------------------------------------------------------------------------


@needs_gl
@pytest.mark.parametrize("h", [0.9, 0.2])
def test_the_markers_give_the_landing_point_and_the_docks_heading(h):
    """The big marker from the search height, the small one low down: either gives where
    the landing point is and which way the dock faces (the textures' orientation)."""
    from drone_sim.companion.runtime import VisionPipeline
    from drone_sim.missions.docking import target_for

    d = DOCKS["strips_aligned"]
    dx, dy, yaw = 0.4, -0.3, 35.0
    files, axml = dock_assets(d)
    v = Vehicle(
        "esp32_mini",
        sensors="ideal",
        scene=room_scene(Room(furniture=0), dock_xml(d, dx, dy, yaw), files, axml),
    )
    pipe = VisionPipeline(v, target=target_for(d, dx, dy, yaw))
    try:
        data = v.sim.data
        data.qpos[:3] = [dx + 0.05, dy + 0.03, h + 0.05]
        data.qpos[3:7] = [math.cos(0.5), 0, 0, math.sin(0.5)]  # the drone turned 57 deg
        data.qvel[:] = 0
        mujoco.mj_forward(v.sim.model, data)
        v._state = v.sim.state()
        v._estimate = v._state
        obs = pipe.seeker.observe(pipe.camera.capture(data, v.state, v.estimate))
        assert obs is not None
        assert obs.detection.marker_id == (1 if h > 0.5 else 2)
        np.testing.assert_allclose(obs.offset_world[:2], [-0.05, -0.03], atol=0.008)
        # ~30 px corners low down: a degree or two from the pixels alone
        assert math.degrees(obs.yaw_world) == pytest.approx(yaw, abs=2.5)
    finally:
        pipe.close()


# ---- flights -----------------------------------------------------------------------------------


@needs_gl
def test_the_micro_docks_and_charges_turned_to_the_strips():
    from drone_sim.missions.docking import fly_docking

    r = fly_docking("esp32_mini", "strips_aligned", seed=1)
    assert r.landing.landed
    assert r.charging, r.summary()
    assert abs(r.dock.yaw_error_deg) < 3.0
    assert r.dock.offset_m < 0.08


def test_the_room_layout_keeps_the_dock_inside_and_the_start_away():
    from drone_sim.missions.docking import MIN_START_M, layout

    for seed in range(40):
        room = Room(seed=seed)
        d = DOCKS["strips_aligned"]
        (dx, dy, _), (sx, sy, _) = layout(room, d, seed)
        x0, x1, y0, y1 = room.bounds
        assert x0 <= dx <= x1 and y0 <= dy <= y1
        assert x0 <= sx <= x1 and y0 <= sy <= y1
        assert math.hypot(sx - dx, sy - dy) >= MIN_START_M


@needs_gl
@pytest.mark.parametrize("seed", [3, 4, 5])  # without the hold, 4 and 5 touch the copper
def test_it_holds_its_height_until_committed_instead_of_touching_down_uncommitted(
    monkeypatch, seed
):
    """Centred but never still enough to commit, it must hover over the dock, not drift
    down onto it still steering (on the ground, on a flow sensor blind under 8 cm, it once
    slid 25-37 cm). It does sag: this low the rangefinder is near its minimum and the
    estimate misses a ~0.1 m/s sink, so its feet come within ~3 cm of the copper."""
    from drone_sim.missions.docking import fly_docking
    from drone_sim.physics.scene import DRONE_BODY

    lowest, up = [1.0], [False]  # the lowest point after it has climbed
    watch = DockMonitor.watch

    def spy(self):
        body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, DRONE_BODY)
        z = float(self.d.xpos[body][2])
        up[0] = up[0] or z > 0.3
        if up[0]:
            lowest[0] = min(lowest[0], z)
        watch(self)

    monkeypatch.setattr(DockMonitor, "watch", spy)
    r = fly_docking(
        "esp32_mini", seed=seed, commit_radius_m=0.03, commit_drift_mps=1e-4, max_time=25.0
    )
    assert r.dock is None  # never settled on it
    rest = 0.014 + DOCKS["strips_aligned"].top_z  # the body standing on the dock
    assert lowest[0] > rest + 0.015, r.landing.log


def test_lost_below_the_commit_height_it_rises_instead_of_sinking():
    """Seed 37 in a 0.5 m/s draft: the dock slips out of view at 0.1 m. Hovering there
    (flow at the edge of its range) let it slide 0.5 m into the wardrobe and sink to the
    floor; it then crashed 100 s later. Rising just above the commit height at once keeps
    it off the furniture until it sees the dock again. (A full climb at once worked here
    too, but in a 3 m/s wind the 3S then charged 37 of 50 against 41, losing the rest to
    timeouts.)"""
    from drone_sim.missions.docking import fly_docking

    r = fly_docking("esp32_mini", room=Room(seed=37), seed=37, draft_mps=0.5, max_time=40.0)
    assert r.charging, r.landing.log


@pytest.mark.parametrize("name", ["strips", "strips_aligned", "plates", "funnel"])
@pytest.mark.parametrize("span, big", [(0.0456, 0.12), (0.2, 0.52)])  # the micro; a 3S
def test_every_marker_sheet_lies_on_the_board(name, span, big):
    """A sheet hanging off the board floats in the air (it has no collision)."""
    d = design(name, span, big)
    sx, sy = d.size_m
    for m in d.markers:
        he = m.half_extent
        assert abs(m.x) + he <= sx / 2 + 1e-9, m
        assert d.board_offset_y - sy / 2 <= m.y - he and m.y + he <= d.board_offset_y + sy / 2, m


def test_mujoco_contacts_alone_put_a_foot_on_the_copper():
    """With the spring-travel geometry switched off, MuJoCo's own leg-copper contacts still
    make the verdict: a drone standing on the strips charges."""
    res, _, _ = _stand(DOCKS["strips_aligned"], 0.0, 0.0, 30.0, travel=-1.0)
    assert res.charging, res


@needs_gl
def test_landed_but_not_charging_it_takes_off_and_lands_again():
    """The plates dock, seed 3006: the first landing leaves no charge current (the CHRG pin
    stays high); before, the flight ended there. Now it lifts off and lands again."""
    from drone_sim.missions.docking import fly_docking

    once = fly_docking("esp32_mini", "plates", room=Room(seed=3006), seed=3006, charge_retries=0)
    assert once.landing.landed and not once.charging and once.attempts == 1
    r = fly_docking("esp32_mini", "plates", room=Room(seed=3006), seed=3006)
    assert not r.first_charging and r.attempts == 2
    assert r.charging, r.landing.log


def test_no_retry_after_giving_up_off_the_dock(monkeypatch):
    """The retry takes off with "the dock right under it": only true after a landing on
    the dock, not after the mission gave up and landed in place (OFF PAD)."""
    import dataclasses

    from drone_sim.missions import docking
    from drone_sim.missions.precision_landing import Phase

    real = docking.run_landing
    calls = []

    def off_pad(*a, **k):
        calls.append(1)
        return dataclasses.replace(real(*a, **k), phase=Phase.OFF_PAD)

    monkeypatch.setattr(docking, "run_landing", off_pad)
    r = docking.fly_docking("esp32_mini", "plates", room=Room(seed=3006), seed=3006)
    assert not r.charging and r.attempts == 1 and len(calls) == 1
