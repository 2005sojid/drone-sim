"""End-to-end flights: physics + flight controller, for every shipped profile."""

import math

import numpy as np
import pytest

from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.vehicle import Vehicle

CENTER = Sticks(throttle=0.5)


def airborne(profile: str, altitude: float = 3.0, **kw) -> Vehicle:
    v = Vehicle(profile, **({"sensors": "ideal"} | kw))
    v.set_sticks(CENTER)
    v.takeoff(altitude)
    v.run(altitude / v.cfg.fc.max_climb_mps * 2 + 4)
    return v


def test_rests_on_the_ground(profile_name):
    v = Vehicle(profile_name, sensors="ideal")
    v.run(2.0)
    st = v.state
    assert st.in_contact
    assert abs(st.altitude) < 0.02
    assert st.speed < 0.01
    assert not st.crashed


def test_takeoff_reaches_target_and_holds(profile_name):
    v = airborne(profile_name, 3.0)
    assert v.fc.auto is None
    alts = []
    for _ in range(20):
        v.run(0.5)
        alts.append(v.state.altitude)
    assert np.mean(alts) == pytest.approx(3.0, abs=0.1)
    assert np.ptp(alts) < 0.05
    assert v.state.speed < 0.05


def test_stick_directions(profile_name):
    """Pitch forward flies +x, roll right flies -y (FLU), yaw right turns clockwise."""
    v = airborne(profile_name)
    x0 = v.state.position.copy()
    v.set_sticks(Sticks(pitch=0.6, throttle=0.5))
    v.run(1.5)
    assert v.state.position[0] - x0[0] > 0.5
    v.set_sticks(CENTER)
    v.run(4)

    y0 = v.state.position[1]
    v.set_sticks(Sticks(roll=0.6, throttle=0.5))
    v.run(1.5)
    assert v.state.position[1] - y0 < -0.5
    v.set_sticks(CENTER)
    v.run(4)

    h0 = v.state.heading_deg
    v.set_sticks(Sticks(yaw=0.5, throttle=0.5))
    v.run(1.0)  # the heavy hexa (90 deg/s at full stick, 15" props) takes ~0.5 s to turn in
    turned = (v.state.heading_deg - h0 + 540) % 360 - 180
    assert turned > 10


def test_angle_tracking(profile_name):
    v = airborne(profile_name, 5.0)
    v.set_sticks(Sticks(roll=0.5, throttle=0.5))
    v.run(1.0)
    target = 0.5 * v.cfg.fc.max_angle_deg
    assert math.degrees(v.state.euler[0]) == pytest.approx(target, abs=1.5)


def test_angle_mode_centre_stick_hovers(profile_name):
    v = airborne(profile_name)
    v.set_mode(FlightMode.ANGLE)
    v.set_sticks(CENTER)
    v.run(2.0)
    assert abs(v.state.velocity[2]) < 0.3


def test_auto_land_disarms_without_crash(profile_name):
    v = airborne(profile_name, 2.0)
    v.land()
    v.run(15)
    assert not v.armed
    assert not v.state.crashed
    assert abs(v.state.altitude) < 0.03


def test_manual_climb_and_descent(profile_name):
    v = airborne(profile_name, 2.0)
    z0 = v.state.altitude
    v.set_sticks(Sticks(throttle=1.0))
    v.run(1.5)
    assert v.state.altitude > z0 + 0.5
    v.set_sticks(Sticks(throttle=0.0))
    v.run(1.0)
    assert v.state.velocity[2] < -0.3


def test_falling_from_height_is_a_crash(profile_name):
    v = airborne(profile_name, 8.0)
    v.disarm()
    v.run(3)
    st = v.state
    assert st.crashed
    assert "impact" in st.crash_reason
    assert not v.arm()  # cannot re-arm a crashed drone
    v.reset()
    assert not v.state.crashed


def test_arming_checks():
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    v.set_mode(FlightMode.ANGLE)
    v.set_sticks(Sticks(throttle=0.8))
    assert not v.arm()
    assert any("throttle" in m for m in v.messages())
    v.set_sticks(Sticks(throttle=0.0))
    assert v.arm()


def test_angle_mode_auto_disarm_on_ground():
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    v.set_mode(FlightMode.ANGLE)
    v.set_sticks(Sticks(throttle=0.0))
    v.arm()
    v.run(4)
    assert not v.armed


def test_battery_drains_in_flight():
    v = airborne("esp32_mini")
    soc = v.state.battery_soc
    v.run(20)
    assert v.state.battery_soc < soc
    assert v.state.battery_used_mah > 1
    assert v.state.power_w > 1


def test_demo_route_flies_clean(profile_name):
    from drone_sim.input import Command, FlightContext, demo_flight

    v = Vehicle(profile_name, sensors="ideal")
    script = demo_flight(v.cfg.fc.max_yaw_rate_dps)
    actions = {Command.TAKEOFF: v.takeoff, Command.LAND: v.land}
    dt = 1 / 60
    while not script.finished:
        fc = v.fc
        sticks, cmds = script.read(dt, FlightContext(fc.mode, fc.armed, fc.armed and not fc.landed))
        for cmd in cmds:
            actions[cmd]()
        v.set_sticks(sticks)
        v.run(dt)
    assert not v.state.crashed
    assert not v.armed
    assert v.state.ground_speed < 0.1
