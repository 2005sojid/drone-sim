"""LOITER: the sticks set a speed over the ground, let go and the drone brakes and holds
its spot (ArduPilot's Loiter, PX4's Position mode)."""

import dataclasses
import math

import numpy as np
import pytest

from drone_sim.config import ConfigError, load_profile
from drone_sim.fc.controller import LOITER_LEASH_M, FlightMode, Sticks
from drone_sim.physics.wind import WindConfig
from drone_sim.vehicle import Vehicle

HOVER = Sticks(throttle=0.5)
PROFILES = ("esp32_mini", "quad5_pi5_hailo", "quad450_jetson")
OVERSHOOT_M = {"esp32_mini": 0.2, "quad5_pi5_hailo": 0.05, "quad450_jetson": 0.12}


def _airborne(name="quad5_pi5_hailo", mode=FlightMode.LOITER, sensors="ideal", wind=None):
    v = Vehicle(name, sensors=sensors, seed=3, wind=wind or WindConfig(speed_mps=0.0))
    v.set_sticks(HOVER)
    v.set_mode(mode)
    v.takeoff()
    v.run(6.0)
    assert v.armed and not v.fc.landed and v.mode is mode
    return v


def test_loiter_needs_gps_or_flow():
    for name in PROFILES:
        assert FlightMode.LOITER in Vehicle(name).fc.available_modes, name
    cfg = load_profile("quad5_pi5_hailo")
    sensors = dataclasses.replace(cfg.sensors, velocity_source="none")
    blind = dataclasses.replace(cfg, sensors=sensors)
    v = Vehicle(blind)
    assert FlightMode.LOITER not in v.fc.available_modes
    v.set_mode(FlightMode.LOITER)
    assert v.mode is not FlightMode.LOITER
    assert any("no LOITER" in m for m in v.messages())


def test_loiter_limits_must_be_positive():
    cfg = load_profile("esp32_mini")
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg.fc, loiter_speed_mps=0.0)


@pytest.mark.parametrize("name", PROFILES)
def test_full_stick_is_the_loiter_speed_and_letting_go_stops_it(name):
    v = _airborne(name)
    lim = v.cfg.fc
    # Backwards: the field's gates are ahead (+x), and a prop strike would end the test.
    v.set_sticks(Sticks(pitch=-1.0, throttle=0.5))
    v.run(lim.loiter_speed_mps / lim.loiter_accel_mps2 + 3.0)
    speed = -float(v.state.velocity[0])
    assert speed == pytest.approx(lim.loiter_speed_mps, rel=0.1)
    x_release = float(v.state.position[0])
    v.set_sticks(HOVER)
    xs = []
    for _ in range(300):  # 6 s
        v.run(0.02)
        xs.append(float(v.state.position[0]))
    xs = np.array(xs)
    # Braking at the set deceleration, plus the tilt-over lag: v^2 / 2a and a little more.
    ideal = lim.loiter_speed_mps**2 / (2 * lim.loiter_accel_mps2)
    run_out = x_release - xs.min()
    assert ideal * 0.9 < run_out < ideal * 1.35 + 0.3
    # It stops where the spot stops: little overshoot and coming back (flown 0.15, 0.02
    # and 0.07 m; without the drag feed-forward 0.07, 0.22 and 0.20 m).
    assert xs[-1] - xs.min() < OVERSHOOT_M[name]
    assert np.linalg.norm(v.state.velocity[:2]) < 0.05
    # The stop took about speed / deceleration, not a long creep.
    stopped = np.argmax(np.abs(np.diff(xs)) / 0.02 < 0.1) * 0.02
    assert stopped < lim.loiter_speed_mps / lim.loiter_accel_mps2 + 1.0


def test_a_diagonal_is_no_faster():
    v = _airborne()
    v.set_sticks(Sticks(roll=-1.0, pitch=-1.0, throttle=0.5))
    v.run(5.0)
    assert np.linalg.norm(v.state.velocity[:2]) == pytest.approx(v.cfg.fc.loiter_speed_mps, rel=0.1)


def test_the_sticks_are_relative_to_the_nose():
    v = _airborne()
    v.set_sticks(Sticks(yaw=0.5, throttle=0.5))  # turn, then fly "forward"
    v.run(2.0)
    v.set_sticks(HOVER)
    v.run(1.0)
    yaw = v.state.euler[2]
    v.set_sticks(Sticks(pitch=-0.4, throttle=0.5))  # backwards, as the nose points now
    v.run(3.0)
    vel = v.state.velocity[:2]
    back = -np.array([math.cos(yaw), math.sin(yaw)])
    assert float(vel @ back) / np.linalg.norm(vel) > 0.98
    v.set_sticks(Sticks(roll=0.4, throttle=0.5))  # right
    v.run(3.0)
    vel = v.state.velocity[:2]
    right = np.array([math.sin(yaw), -math.cos(yaw)])
    assert float(vel @ right) / np.linalg.norm(vel) > 0.98


@pytest.mark.parametrize("sensors", ["ideal", "realistic"])
def test_it_holds_its_spot_in_the_wind_and_alt_hold_does_not(sensors):
    wind = WindConfig(speed_mps=4.0, direction_deg=90.0, gust_mps=1.0)
    drift = {}
    for mode in (FlightMode.LOITER, FlightMode.ALT_HOLD):
        v = _airborne(mode=mode, sensors=sensors, wind=wind)
        p0 = v.state.position[:2].copy()
        v.run(10.0)
        drift[mode] = float(np.linalg.norm(v.state.position[:2] - p0))
    # Gusts of 1 m/s push it about by a few decimetres and the GPS wanders by ~0.5 m (it
    # holds the estimate); the wind would carry it metres.
    assert drift[FlightMode.LOITER] < (0.6 if sensors == "ideal" else 1.2)
    assert drift[FlightMode.ALT_HOLD] > 3.0


def test_yawing_in_place_stays_in_place():
    v = _airborne()
    p0 = v.state.position[:2].copy()
    v.set_sticks(Sticks(yaw=1.0, throttle=0.5))
    v.run(4.0)
    assert np.linalg.norm(v.state.position[:2] - p0) < 0.15


def test_switching_in_at_speed_brakes_smoothly():
    v = _airborne(mode=FlightMode.ALT_HOLD)
    v.set_sticks(Sticks(pitch=-1.0, throttle=0.5))
    v.run(2.5)
    assert np.linalg.norm(v.state.velocity[:2]) > 4.0
    v.set_sticks(HOVER)
    v.set_mode(FlightMode.LOITER)
    tilt = []
    for _ in range(250):  # 5 s
        v.run(0.02)
        tilt.append(math.degrees(math.acos(min(1.0, v.state.rotation[2, 2]))))
    assert max(tilt) <= v.cfg.fc.max_angle_deg + 3.0
    assert np.linalg.norm(v.state.velocity[:2]) < 0.2
    assert v.armed and not v.state.crashed


def test_takeoff_and_landing_keep_loiter():
    v = _airborne()
    assert v.mode is FlightMode.LOITER
    p0 = v.state.position[:2].copy()
    v.land()
    v.run(8.0)
    assert v.mode is FlightMode.LOITER
    assert not v.armed and v.fc.disarm_reason == "landed"
    assert np.linalg.norm(v.state.position[:2] - p0) < 0.1  # straight down


def test_the_spot_stays_on_a_leash():
    """Something holds the drone back (a wall, a branch) while the stick is full on: the
    spot must not run on ahead, nor the speed it asks for, nor the integrator, or the
    drone shoots off when freed (16 m without the leash, 6 m with the leash alone)."""
    v = _airborne()
    v.set_sticks(Sticks(pitch=-1.0, throttle=0.5))
    m, d = v.sim.model, v.sim.data
    dof = m.jnt_dofadr[m.body_jntadr[v.sim.body_id]]
    anchor = d.xpos[v.sim.body_id].copy()
    k = 400.0 * v.cfg.mass_kg
    for _ in range(round(3.0 / v.dt)):
        e = d.xpos[v.sim.body_id] - anchor
        damp = 2 * math.sqrt(k * v.cfg.mass_kg) * np.asarray(v.state.velocity[:2])
        d.qfrc_applied[dof : dof + 2] = -k * e[:2] - damp
        v.step()
        lead = v.fc.loiter_pos - v.estimate.position[:2]
        assert np.linalg.norm(lead) <= LOITER_LEASH_M + 1e-3  # the estimate moved on a step
        # It stopped learning at the leash: 0.6 is what it had learned before (1.8 if not).
        assert np.linalg.norm(v.fc.vel_i) < 0.9
    assert np.linalg.norm(v.state.position[:2] - anchor[:2]) < 0.1  # it was held
    d.qfrc_applied[:] = 0.0
    v.set_sticks(HOVER)
    start = v.state.position[:2].copy()
    lurch = 0.0
    for _ in range(round(4.0 / v.dt)):
        v.step()
        lurch = max(lurch, float(np.linalg.norm(v.state.position[:2] - start)))
    assert lurch < 0.8  # 0.66 m; 0.98 m with the integrator learning at the leash
    assert v.armed and not v.state.crashed


def test_a_mission_handing_over_brakes_without_counting_the_drag_twice():
    """GUIDED's velocity integrator holds the drag at its cruise speed; LOITER feeds the
    drag forward. Kept as it was, the drag counts twice and the stop overshoots (0.45 m
    from 4 m/s on the micro and the 5"); with it taken out, as after a plain switch."""
    for name in ("esp32_mini", "quad5_pi5_hailo"):
        v = _airborne(name, mode=FlightMode.ALT_HOLD)
        v.set_mode(FlightMode.GUIDED)
        speed = min(4.0, v.cfg.fc.loiter_speed_mps * 2)
        for _ in range(round(4.0 / v.dt)):
            v.set_velocity(-speed, 0.0, 0.0)
            v.step()
        v.set_sticks(HOVER)
        v.set_mode(FlightMode.LOITER)
        xs = []
        for _ in range(300):
            v.run(0.02)
            xs.append(float(v.state.position[0]))
        assert xs[-1] - min(xs) < 0.22, name  # flown 0.17 and 0.10 m; 0.37 and 0.30 kept
        # And back: the wind it learned in LOITER goes on into GUIDED, the drag added back.
        i_loiter = v.fc.vel_i.copy()
        v.set_mode(FlightMode.GUIDED)
        assert np.allclose(v.fc.vel_i, i_loiter, atol=0.05)


def test_flow_above_the_rangefinder_drops_to_alt_hold():
    """Optical flow is scaled by the rangefinder's height; above its reach the speed is a
    guess, and holding a spot on it is not on (ArduPilot leaves Loiter too)."""
    v = _airborne("esp32_mini")
    reach = v.cfg.sensors.rangefinder_max_m
    v.set_sticks(Sticks(throttle=1.0))
    while v.state.altitude < reach + 0.3 and v.state.time < 30.0:
        v.step()
    assert v.mode is FlightMode.ALT_HOLD
    assert any("no flow above" in m for m in v.messages())
    assert v.armed and not v.state.crashed


def test_the_integrator_takes_out_a_steady_wind():
    """In a steady wind the drone sits on its spot, not blown off it by the wind's push
    over the position gain (0.3 m at 3 m/s on the micro without the integrator)."""
    for name, wind in (("esp32_mini", 3.0), ("quad5_pi5_hailo", 6.0)):
        v = _airborne(name, wind=WindConfig(speed_mps=wind, direction_deg=90.0, gust_mps=0.0))
        v.run(15.0)
        assert np.linalg.norm(v.state.position[:2] - v.fc.loiter_pos) < 0.05, name


def test_on_the_ground_nothing_is_held():
    v = Vehicle("esp32_mini", sensors="ideal")
    v.set_sticks(Sticks(pitch=1.0, throttle=0.5))
    v.set_mode(FlightMode.LOITER)
    v.arm()
    v.run(2.0)  # armed at idle, stick forward: it must not tip or creep
    assert v.fc.loiter_pos is None
    assert np.linalg.norm(v.state.position[:2]) < 0.01
    assert not v.state.crashed


def test_the_mode_button_cycles_through_loiter_but_not_acro():
    v = Vehicle("esp32_mini")
    seen = []
    for _ in range(4):
        v.cycle_mode()
        seen.append(v.mode)
    assert FlightMode.LOITER in seen and FlightMode.ACRO not in seen
