"""The flight window, headless: the mode it starts in, the small picture (V), the dock in a
world and what G does there."""

import dataclasses
import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pytest.importorskip("pygame")

from drone_sim.app.app import AppOptions, FlightApp, best_pilot_mode
from drone_sim.config import load_profile
from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.input.base import Command
from drone_sim.vehicle import Vehicle
from drone_sim.worlds import catalog


def _app(**kw) -> FlightApp:
    kw = {"headless": True, "quality": "low", "input": "keyboard", "size": (640, 360)} | kw
    return FlightApp(AppOptions(**kw))


def _close(app: FlightApp) -> None:
    app.running = False
    app._finish()


def _shown(app: FlightApp):
    """The small picture the HUD gets for the next frame."""
    got = []
    draw = app.hud.draw
    app.hud.draw = lambda surf, frame: (got.append(frame.inset), draw(surf, frame))
    app._render(1 / 60)
    app.hud.draw = draw
    return got[0]


def _blind():
    cfg = load_profile("quad5_pi5_hailo")
    sensors = dataclasses.replace(cfg.sensors, velocity_source="none")
    return dataclasses.replace(cfg, sensors=sensors)


def test_the_window_starts_in_the_easiest_mode_the_sensors_allow():
    for profile, mode in (("esp32_mini", FlightMode.LOITER), (_blind(), FlightMode.ALT_HOLD)):
        app = _app(profile=profile)
        assert app.vehicle.mode is mode
        _close(app)
    assert best_pilot_mode(Vehicle(_blind()).fc) is FlightMode.ALT_HOLD
    app = _app(profile=_blind(), mode=FlightMode.LOITER)  # asked for, but impossible
    assert app.vehicle.mode is FlightMode.ALT_HOLD
    _close(app)
    app = _app(script="demo")  # the demo route was flown with ALT_HOLD's sticks
    assert app.vehicle.mode is FlightMode.ALT_HOLD
    _close(app)


def test_v_picks_the_small_picture():
    app = _app(profile="quad5_pi5_hailo")
    assert app.inset == "auto"
    assert _shown(app).title == "FPV camera"  # the other view of chase
    seen = {}
    for _ in range(len(app.insets)):
        app._apply(Command.INSET)
        inset = _shown(app)
        seen[app.inset] = None if inset is None else inset.title
    assert app.inset == "auto"  # round the list and back
    assert seen == {"fpv": "FPV camera", "chase": "Chase view", "pilot": "Pilot view",
                    "down": "Down camera", "off": None, "auto": "FPV camera"}  # fmt: skip
    assert _shown(app).image.shape[2] == 3
    app._apply(Command.CAMERA)  # main view FPV: auto shows the chase view
    assert _shown(app).title == "Chase view"
    _close(app)


def test_no_down_camera_no_down_picture():
    app = _app(profile="esp32_mini")
    assert "down" not in app.insets
    _close(app)
    with pytest.raises(ValueError, match="small picture"):
        _app(profile="esp32_mini", inset="down")


def test_taking_over_from_a_mission_leaves_loiter():
    app = _app(profile="quad5_pi5_hailo", mission="precision-landing")
    v = app.vehicle
    while v.mode is not FlightMode.GUIDED and v.state.time < 20.0:  # up, off to the pad
        app.mission.update()
        v.step()
    assert v.mode is FlightMode.GUIDED
    # Its takeoff was not cancelled by the radio's first moment (no packet yet = throttle
    # down): it waited for the centred sticks to reach the FC.
    assert not any("cancelled" in t for t in v.messages())
    assert "takeoff complete, holding altitude" in v.messages()
    app._stop_mission("cancelled: pilot took over")
    assert v.mode is FlightMode.LOITER  # it brakes and holds, it does not coast on
    t_end = app.mission.report().flight_time_s
    for _ in range(round(3.0 / v.dt)):
        app._mission_step()
    assert app.mission.report().flight_time_s == t_end  # frozen when it ended
    assert v.armed and float(abs(v.state.velocity[:2]).max()) < 0.2
    _close(app)


def test_after_a_mission_the_pilot_has_the_pilot_mode_back():
    app = _app(profile="quad5_pi5_hailo", mission="precision-landing")
    v = app.vehicle
    while not app.mission.done and v.state.time < 150.0:
        app._mission_step()
    assert app.mission.done and v.mode is FlightMode.LOITER  # T takes off in LOITER again
    t_end = v.state.time
    for _ in range(round(2.0 / v.dt)):  # the window flies on, with no dock to judge
        app._mission_step()
    assert app.mission.report().flight_time_s == pytest.approx(t_end)  # taken as it ended
    v.fc.mode = FlightMode.GUIDED  # and a reset straight from GUIDED
    app._apply(Command.RESET)
    assert v.mode is FlightMode.LOITER
    _close(app)


@pytest.mark.parametrize("ever_heard", [True, False])
def test_a_mission_that_cannot_arm_is_not_a_landing(ever_heard):
    """No radio: the arming check refuses. Lost after the sticks got through, or never
    heard at all (the FC still reads throttle down: the mission waits a second for the
    centred sticks, then tries, and does not wait for ever)."""
    app = _app(profile="quad5_pi5_hailo")
    v = app.vehicle
    if ever_heard:
        v.set_sticks(Sticks(throttle=0.5))
        v.run(0.5)
    v.rc.outage(v.state.time, 5.0)
    v.run(0.3)
    assert (v.fc_sticks.throttle == pytest.approx(0.5)) is ever_heard
    app._apply(Command.MISSION)
    for _ in range(round(1.5 / v.dt)):
        app._mission_step()
    m = app.mission
    assert m.done and m.phase.value == "CANCELLED" and m.report().error_m is None
    assert m.log[-1][1].startswith("CANCELLED: cannot arm")
    _close(app)


def test_the_loiter_switch_falls_back_to_alt_hold():
    app = _app(profile=_blind())
    app.vehicle.set_mode(FlightMode.ANGLE)
    app._apply(Command.MODE_LOITER)  # an RC switch flipped up: a hold, not left in ANGLE
    assert app.vehicle.mode is FlightMode.ALT_HOLD
    _close(app)


def test_the_command_line_modes_and_the_dock():
    from drone_sim.cli import FLY_MODES, build_parser, main

    assert FLY_MODES["auto"] is None and FLY_MODES["loiter"] is FlightMode.LOITER
    args = build_parser().parse_args(["fly", "--mode", "auto"])
    assert FLY_MODES[args.mode] is None and args.dock is None and args.inset == "auto"
    assert main(["fly", "--dock", "plates"]) == 2  # a dock needs a world


needs_house = pytest.mark.skipif(
    not catalog.is_ready(catalog.world("house")), reason="world not downloaded"
)


@needs_house
def test_a_world_has_a_dock_to_land_on_and_says_if_it_charges():
    app = _app(profile="esp32_mini", world="house", light="day", mission="precision-landing",
               exit_when_done=True, duration=90.0)  # fmt: skip
    dock = app.dock
    assert dock is not None and app.mission.target_cfg is dock.target
    assert app.mission.p is dock.params  # the room's landing: slow, under the ceiling
    names = {app.vehicle.sim.model.geom(i).name for i in range(app.vehicle.sim.model.ngeom)}
    assert any(n.startswith("dock_marker") for n in names)
    m = app.mission
    app.run()  # it closes the mission when it ends
    assert app.dock_result is not None
    assert m.report().error_m is not None and m.report().error_m < 0.05
    # The result is the one taken when it landed: the window ran on, the clock in it did not.
    assert m.report().flight_time_s == pytest.approx(m.phase_t + app.vehicle.dt, abs=0.02)
    assert m.report().flight_time_s < app.vehicle.state.time - 1.0
    assert any("CHARGING" in t or "not charging" in t for t in app.vehicle.messages())


needs_room = pytest.mark.skipif(
    not catalog.is_ready(catalog.world("room_wood")), reason="world not downloaded"
)


@needs_room
def test_a_big_drone_starts_clear_of_the_walls_and_lands_on_the_dock():
    """The 450 used to be started at the edge of the open floor, propped on furniture, and
    to search so high its props hit the ceiling."""
    import math

    app = _app(profile="quad450_jetson", world="room_wood", light="day",
               mission="precision-landing", exit_when_done=True, duration=90.0)  # fmt: skip
    v = app.vehicle
    assert math.degrees(math.acos(min(1.0, v.state.rotation[2, 2]))) < 2.0
    top = [0.0]
    step = v.step

    def step_and_watch(*a, **kw):
        step(*a, **kw)
        top[0] = max(top[0], float(v.state.position[2]) + v.cfg.propeller.diameter / 2)

    v.step = step_and_watch
    m = app.mission
    app.run()
    assert m.phase.value == "LANDED" and not v.state.crashed
    # Its climb overshoots the search altitude by ~0.3 m: searching 0.8 m under the 2.7 m
    # ceiling, as the micro does, its props came within 0.35 m of it (a ceiling effect
    # within about a rotor diameter or two); now ~0.85 m.
    assert catalog.place("room_wood", "day", 0).height_m - top[0] > 0.5
    assert app.dock_result is not None and app.dock_result.charging


@needs_house
def test_a_world_without_a_dock_has_nothing_to_find():
    app = _app(profile="esp32_mini", world="house", dock=None)
    assert app.dock is None
    app.vehicle.set_sticks(Sticks(throttle=0.5))
    app._apply(Command.MISSION)
    assert app.mission is None
    assert any("no dock" in t for t in app.vehicle.messages())
    _close(app)
