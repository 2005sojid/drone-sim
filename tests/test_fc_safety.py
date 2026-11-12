"""The flight controller's safety rules, each from a case an audit found going wrong:
setpoints from a companion computer, strong wind, the battery running out, mode changes,
arming, the rate loop against slow motors, and the sensors feeding all of it."""

import dataclasses
import math

import numpy as np
import pytest

from drone_sim.config import load_profile
from drone_sim.fc.controller import (
    BATT_CRIT_V,
    BATT_LOW_V,
    DISARM_DELAY_S,
    GUIDED_MAX_XY_MPS,
    THROTTLE_DEADBAND,
    TIP_OVER,
    FlightMode,
    Gains,
    Sticks,
)
from drone_sim.physics.battery import DEAD_CELL_V, SOC_MIN, Battery
from drone_sim.physics.wind import WindConfig
from drone_sim.sensors.estimator import StateEstimator
from drone_sim.vehicle import Vehicle

HOVER = Sticks(throttle=0.5)


def _airborne(name="quad5_pi5_hailo", mode=FlightMode.LOITER, wind=0.0, alt=None, **kw):
    v = Vehicle(name, sensors=kw.pop("sensors", "ideal"), seed=3, wind=WindConfig(speed_mps=wind))
    v.set_sticks(HOVER)
    v.run(0.2)
    v.set_mode(mode)
    v.takeoff(alt)
    v.run(6.0)
    assert v.armed and not v.fc.landed
    return v


# ---- companion-computer setpoints ---------------------------------------------------------


def test_a_non_finite_setpoint_is_refused():
    """One NaN in the velocity integrator never leaves it: the drone would be lost."""
    v = _airborne(alt=3.0)
    v.set_mode(FlightMode.GUIDED)
    for bad in (float("nan"), float("inf")):
        v.set_velocity(bad, 0.0, 0.0)
        v.run(0.2)
        assert any("non-finite" in m for m in v.messages())
        assert np.all(np.isfinite(v.fc.vel_i))
    assert v.armed and abs(v.state.altitude - 3.0) < 0.2
    assert np.linalg.norm(v.state.velocity) < 0.3


def test_setpoints_are_clamped_to_the_drones_limits():
    v = _airborne(alt=3.0)
    v.set_mode(FlightMode.GUIDED)
    v.set_velocity(50.0, 0.0, 20.0, 50.0)
    sp, lim = v.fc.guided_sp, v.cfg.fc
    assert math.hypot(sp.vx, sp.vy) == pytest.approx(GUIDED_MAX_XY_MPS)
    assert sp.vz == pytest.approx(lim.max_climb_mps)
    assert sp.yaw_rate == pytest.approx(math.radians(lim.max_yaw_rate_dps))
    v.set_velocity(0.0, 0.0, -20.0)
    assert v.fc.guided_sp.vz == pytest.approx(-lim.max_descent_mps)


def test_land_from_guided_holds_the_position_in_wind():
    """land() from GUIDED went to ALT_HOLD: in a 5 m/s wind the 5" drifted 34 m."""
    v = _airborne(wind=5.0, alt=4.0)
    v.set_mode(FlightMode.GUIDED)
    for _ in range(100):
        v.set_velocity(0.0, 0.0, 0.0)
        v.run(0.02)
    p0 = v.state.position[:2].copy()
    v.land()
    assert v.mode is FlightMode.LOITER and v.fc.auto == "land"
    while v.armed and v.state.time < 60.0:
        v.run(0.1)
    assert not v.armed and v.fc.disarm_reason == "landed"
    assert np.linalg.norm(v.state.position[:2] - p0) < 1.0


# ---- wind -----------------------------------------------------------------------------------


def test_a_drone_leaning_into_a_strong_wind_is_not_landed():
    """At 14 m/s the 5" leans 26 deg and needs less than its weight: the land detector
    called it landed at 8-20 m and the FC disarmed it. It is not landed while it leans."""
    v = _airborne(wind=14.0, alt=8.0)
    v.run(20.0)
    assert v.armed and not v.fc.landed, v.messages()
    assert v.state.altitude > 7.0


def test_the_wind_is_learned_up_to_what_the_tilt_can_hold():
    """The velocity integrator was capped at 0.35 g (~20 deg): 14 m/s then blew the drone
    away at 23 deg of its 35. Now it is capped at the tilt limit, with anti-windup."""
    v = _airborne(wind=14.0, alt=8.0)
    p0 = v.state.position[:2].copy()
    v.run(15.0)
    assert np.linalg.norm(v.state.position[:2] - p0) < 2.0
    assert np.linalg.norm(v.state.velocity[:2]) < 0.3


@pytest.mark.parametrize("name", ["quad5_pi5_hailo", "esp32_mini"])
def test_loiter_learns_a_steady_wind_at_the_leash(name):
    """At the leash with the sticks centred, the integrator stayed frozen: in 6 m/s the
    5" stayed leashed, drifting 0.27 m/s for good."""
    v = _airborne(name, wind=6.0)
    p0 = v.state.position[:2].copy()
    v.run(20.0)
    assert np.linalg.norm(v.state.velocity[:2]) < 0.05
    assert np.linalg.norm(v.state.position[:2] - p0) < 0.6


def test_switched_to_loiter_while_blown_along_it_stops():
    """Drifting at 7 m/s in ALT_HOLD in a 10 m/s wind, then LOITER: the spot is at the
    leash at once, with the sticks centred. Frozen there, the 5" kept drifting 0.44 m/s."""
    v = _airborne(mode=FlightMode.ALT_HOLD, wind=10.0, alt=2.0)
    v.run(4.0)
    assert np.linalg.norm(v.state.velocity[:2]) > 5.0
    v.set_mode(FlightMode.LOITER)
    v.run(20.0)
    assert np.linalg.norm(v.state.velocity[:2]) < 0.05


def test_the_land_detector_ignores_a_leaning_drone():
    """Not sinking while a descent is commanded, and needing less than its weight: on
    its legs that is "landed" (PX4 / ArduPilot), but leaning 26 deg into a 14 m/s wind it
    is the wind holding it up. (Called landed at 8-20 m, it disarmed.)"""
    from drone_sim.fc.controller import quat_from_euler

    results = {}
    for tilt in (0.0, 26.0):
        v = _airborne(alt=8.0)
        fc = v.fc
        v.land()
        q = quat_from_euler(0.0, math.radians(tilt), 0.0)
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        held = dataclasses.replace(
            v.state, quaternion=q, rotation=rot, euler=np.array([0.0, math.radians(tilt), 0.0]),
            velocity=np.zeros(3), angular_velocity=np.zeros(3),
        )  # fmt: skip
        for k in range(1500):  # 3 s held there, not sinking
            fc.update(dataclasses.replace(held, time=held.time + k * 0.002), HOVER, 0.002)
        results[tilt] = fc.landed
    assert results == {0.0: True, 26.0: False}


@pytest.mark.parametrize(("tilt", "landed", "reason"), [(26.0, True, ""), (40.0, True, TIP_OVER)])
def test_on_the_ground_a_tilted_drone_still_lands_or_tips_over(tilt, landed, reason):
    """The tilt gate is for leaning in wind high up. Resting tilted on a dock's lip it
    must still count as landed, and past 35 deg the tip-over cut must still fire: gated
    everywhere, neither did and the motors kept running."""
    from drone_sim.fc.controller import quat_from_euler

    v = _airborne(alt=0.5)
    fc = v.fc
    v.land()
    q = quat_from_euler(0.0, math.radians(tilt), 0.0)
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    pos = v.state.position.copy()
    pos[2] = fc.home_z + 0.05
    held = dataclasses.replace(
        v.state, quaternion=q, rotation=rot, euler=np.array([0.0, math.radians(tilt), 0.0]),
        velocity=np.zeros(3), angular_velocity=np.zeros(3), position=pos,
    )  # fmt: skip
    for k in range(1500):
        fc.update(dataclasses.replace(held, time=held.time + k * 0.002), HOVER, 0.002)
    assert fc.landed == landed
    assert (fc.disarm_reason == TIP_OVER) == (reason == TIP_OVER)


# ---- the battery ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["esp32_mini", "quad5_pi5_hailo"])
def test_a_flat_battery_warns_then_lands(name):
    v = _airborne(name, alt=1.5)
    v.sim.battery.soc = 0.12
    seen = {}
    while v.armed and v.state.time < 300.0:
        v.run(0.5)
        if v.fc.battery_failsafe:
            seen.setdefault(v.fc.battery_failsafe, v.state.time)
    chem = v.cfg.battery.chemistry
    assert set(seen) == {"low", "critical"}, v.messages()
    assert seen["low"] < seen["critical"]
    assert any("battery low" in m for m in v.messages())
    assert any("battery critical" in m and "landing" in m for m in v.messages())
    assert not v.armed and v.fc.disarm_reason == "landed" and not v.sim.crashed
    assert BATT_CRIT_V[chem] < BATT_LOW_V[chem]


def test_a_punch_out_sag_does_not_trigger_it():
    """The level must hold for BATT_TIMER_S: a 2 s full-throttle climb on a micro with
    15 % left sags to ~3.2 V a cell (below both levels) for a moment: not yet a flat pack.
    (It hovers at ~3.43 V there: below the low level too, but for less than the timer.)"""
    v = _airborne("esp32_mini", mode=FlightMode.ALT_HOLD, alt=2.0)
    v.sim.battery.soc = 0.15
    v.run(1.0)
    lowest = 9.0
    v.set_sticks(Sticks(throttle=1.0))
    for _ in range(40):
        v.run(0.05)
        lowest = min(lowest, v.state.battery_voltage / v.cfg.battery.cells)
    v.set_sticks(HOVER)
    v.run(1.0)
    assert lowest < BATT_CRIT_V["lipo"]  # it did sag that far
    assert v.fc.battery_failsafe == ""


@pytest.mark.parametrize("name", ["esp32_mini", "quad5_pi5_hailo"])
def test_it_will_not_arm_on_a_flat_pack(name):
    v = Vehicle(name, sensors="ideal")
    v.sim.battery.soc = 0.02
    v.run(0.2)
    v.set_mode(FlightMode.ALT_HOLD)
    v.set_sticks(HOVER)
    assert not v.arm()
    assert "battery low" in v.messages()[-1]
    fresh = Vehicle(name, sensors="ideal")
    fresh.run(0.2)
    fresh.set_mode(FlightMode.ALT_HOLD)
    fresh.set_sticks(HOVER)
    assert fresh.arm()


def test_a_pack_run_past_empty_collapses():
    """It held 2.5 V a cell for ever past empty: a micro hovered on that for 3000 s."""
    cfg = load_profile("esp32_mini").battery
    b = Battery(cfg)
    b.soc = SOC_MIN
    b.step(2.5, 0.01)
    assert b.cell_voltage == pytest.approx(DEAD_CELL_V, abs=0.05)
    v = _airborne("esp32_mini", mode=FlightMode.ALT_HOLD, alt=1.0)
    v.fc._battery_failsafe = lambda *a: None  # flown on regardless
    v.sim.battery.soc = 0.0
    v.run(60.0)
    assert v.state.altitude < 0.1 or v.sim.crashed  # it cannot hold itself up


# ---- modes and arming ----------------------------------------------------------------------


def test_a_takeoff_carries_on_through_a_mode_change():
    """LOITER -> ALT_HOLD mid-climb reset the target to the height it had reached."""
    v = Vehicle("quad5_pi5_hailo", sensors="ideal", seed=3, wind=WindConfig(speed_mps=0.0))
    v.set_sticks(HOVER)
    v.run(0.2)
    v.set_mode(FlightMode.LOITER)
    v.takeoff(6.0)
    v.run(1.5)
    assert v.state.altitude < 4.5
    v.set_mode(FlightMode.ALT_HOLD)
    v.run(8.0)
    assert v.state.altitude == pytest.approx(6.0, abs=0.15)


@pytest.mark.parametrize("mode", [FlightMode.ALT_HOLD, FlightMode.LOITER])
def test_it_will_not_arm_with_the_throttle_above_centre(mode):
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    v.run(0.2)
    v.set_mode(mode)
    v.set_sticks(Sticks(throttle=0.9))
    assert not v.arm()
    assert "throttle above centre" in v.messages()[-1]
    v.set_sticks(HOVER)
    assert v.arm()


def test_landed_in_alt_hold_it_disarms_after_the_delay():
    """ArduPilot's DISARM_DELAY: armed on the ground, nobody touching the sticks."""
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    v.run(0.2)
    v.set_mode(FlightMode.ALT_HOLD)
    v.set_sticks(HOVER)
    assert v.arm()
    v.run(DISARM_DELAY_S - 2.0)
    assert v.armed
    v.run(3.0)
    assert not v.armed and "landed" in v.fc.disarm_reason


def test_after_an_auto_disarm_it_can_be_armed_again():
    """The auto-disarm timer stood at 10 s from the last time: the re-arm disarmed on its
    first step."""
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    v.run(0.2)
    v.set_mode(FlightMode.ALT_HOLD)
    v.set_sticks(HOVER)
    assert v.arm()
    v.run(DISARM_DELAY_S + 0.5)
    assert not v.armed
    assert v.arm()
    v.run(DISARM_DELAY_S - 2.0)
    assert v.armed


def test_from_guided_to_loiter_it_holds_where_it_is():
    """GUIDED never moves the altitude target: from 6.9 m in GUIDED, LOITER sank back to
    the 3 m GUIDED started from."""
    v = _airborne(alt=3.0)
    v.set_mode(FlightMode.GUIDED)
    for _ in range(200):
        v.set_velocity(0.0, 0.0, 1.0)
        v.run(0.02)
    high = v.state.altitude
    assert high > 6.0
    v.set_mode(FlightMode.LOITER)
    v.run(4.0)
    assert v.state.altitude == pytest.approx(high, abs=0.3)


def test_the_throttle_stick_does_not_cancel_a_battery_landing():
    """A pilot holding a little climb: the failsafe's landing was cancelled at once as
    "pilot input" and never tried again (it climbed on to 67 m on a dead pack). As
    ArduPilot's, only a mode change takes over from it."""
    v = _airborne(alt=1.5)
    v.set_sticks(Sticks(throttle=0.5 + THROTTLE_DEADBAND))  # just outside the deadband
    v.sim.battery.soc = 0.12
    while v.armed and v.state.time < 400.0:
        v.run(0.5)
    assert v.fc.battery_failsafe == "critical", v.messages()
    assert not any("cancelled by pilot" in m for m in v.messages())
    assert not v.armed and v.fc.disarm_reason == "landed" and not v.sim.crashed


# ---- the rate loop against slow motors ------------------------------------------------------


def test_the_angle_loop_is_as_stiff_as_real_autopilots_fly():
    """The micro's motors lag 72 ms (Crazyflie 2.1, from flight data): a P-only rate loop
    gave an angle kp of 1.9 and a 0.66 s attitude step, and the micro drifted into the
    furniture. With D it flies the angle kp the Crazyflie firmware does (6)."""
    for name in ("esp32_mini", "quad450_jetson", "quad5_pi5_hailo"):
        g = Gains.derive(load_profile(name))
        assert g.angle_kp >= 6.0 - 1e-9, name
    mini = Gains.derive(load_profile("esp32_mini"))
    assert mini.rate_kd > 1.0
    assert Gains.derive(load_profile("quad5_pi5_hailo")).rate_kd == pytest.approx(0.0)
    v = _airborne("esp32_mini", mode=FlightMode.ALT_HOLD, alt=1.0)
    v.set_sticks(Sticks(roll=0.33, throttle=0.5))
    rolls, rates = [], []
    for _ in range(400):
        v.run(0.002)
        rolls.append(math.degrees(v.state.euler[0]))
        rates.append(math.degrees(v.state.angular_velocity[0]))
    r = np.abs(rolls)
    final = r[-50:].mean()
    assert np.argmax(r > 0.9 * final) * 0.002 < 0.35  # 0.66 s without the D term
    assert r.max() < 1.15 * final
    # The stiff kp needs the D term: without it the rate loop rings (15 deg/s, 0.4 with).
    assert np.std(rates[-100:]) < 3.0


# ---- sensors ---------------------------------------------------------------------------------


def _table_sim(cfg):
    from drone_sim.physics.room import SceneParts
    from drone_sim.physics.scene import GRASS_TEXTURE
    from drone_sim.physics.world import DroneSim

    xml = '<geom type="box" pos="0 0 0.375" size="0.5 0.5 0.375" rgba="0.5 0.4 0.3 1"/>'
    scene = SceneParts(xml, {}, "", GRASS_TEXTURE, 1.0, (0, 0, -1), 0.5, 0.3, spawn_xy=(2, 0))
    return DroneSim(cfg, scene=scene)


def test_the_rangefinder_sees_the_table_not_the_floor():
    import mujoco

    cfg = load_profile("esp32_mini")
    sim = _table_sim(cfg)
    for x, below in ((2.0, 1.5), (0.0, 0.75)):
        sim.reset()
        sim.data.qpos[:3] = (x, 0.0, 1.5)
        mujoco.mj_forward(sim.model, sim.data)
        sim._range_next = 0.0
        s = sim.state()
        assert s.range_down == pytest.approx(below, abs=0.01)
        est = StateEstimator(cfg.sensors, ideal=False, seed=1)
        assert est._height_below(s) == pytest.approx(s.altitude - (1.5 - below), abs=0.01)


def test_on_the_ground_the_flow_estimate_does_not_drift():
    """Sitting on the floor or the dock, the flow integrated out-of-focus noise: metres
    while it charged. Zero-velocity update: standing still, it holds."""
    v = Vehicle("esp32_mini", sensors="realistic", seed=5)
    v.set_sticks(Sticks(throttle=0.0))
    v.run(60.0)
    assert np.linalg.norm(v.estimate.position[:2] - v.state.position[:2]) < 0.05


def _heading_error_after(magnetometer: bool, seconds: float, seed: int) -> float:
    cfg = load_profile("esp32_mini")
    sensors = dataclasses.replace(cfg.sensors, magnetometer=magnetometer)
    v = Vehicle(dataclasses.replace(cfg, sensors=sensors), sensors="ideal")
    truth = dataclasses.replace(v.state, in_contact=False, velocity=np.array([0.5, 0.0, 0.0]))
    est = StateEstimator(sensors, seed=seed)
    e = 0.0
    for k in range(1, int(seconds / 0.05) + 1):
        e = est.estimate(dataclasses.replace(truth, time=k * 0.05)).euler[2] - truth.euler[2]
    return abs(math.degrees(e))


def test_without_a_compass_the_heading_wanders_off():
    """MPU6050-class boards have no magnetometer: the heading is the integral of the
    gyro's bias, unbounded; a compass keeps it within a few degrees."""
    free = [_heading_error_after(False, 600.0, s) for s in range(6)]
    held = [_heading_error_after(True, 600.0, s) for s in range(6)]
    assert np.mean(free) > 5.0 and max(held) < 8.0
    assert np.mean(free) > 2 * np.mean(held)
    assert load_profile("esp32_mini").sensors.magnetometer is False


# ---- scoring ---------------------------------------------------------------------------------


def test_motors_stopping_in_the_air_is_not_a_landing():
    """A brownout in ALIGN at 7.5 m was scored LANDED, 2.2 m from the pad."""
    from drone_sim.missions.precision_landing import Phase, run_landing

    def brownout(mission):
        if mission.phase is Phase.ALIGN and mission.v.armed:
            mission.v.fc.disarm("brownout")

    v = Vehicle("quad5_pi5_hailo", seed=10)
    r = run_landing(v, seed=10, on_step=brownout, max_time=60.0)
    assert r.phase is Phase.CRASHED, r.log
    assert any("disarmed in the air (brownout)" in why for _, why in r.log)
