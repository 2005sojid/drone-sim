"""Prop strikes and ArduPilot's crash check: a drone stuck on something stops its motors."""

import dataclasses
import math

import numpy as np
import pytest

from drone_sim.config import load_profile
from drone_sim.fc.controller import CRASHED, FlightMode, Sticks
from drone_sim.physics.room import SceneParts
from drone_sim.physics.scene import GRASS_TEXTURE
from drone_sim.vehicle import Vehicle

CEILING_M = 1.5


def _under_a_ceiling(guards: bool) -> Vehicle:
    cfg = load_profile("esp32_mini")
    cfg = dataclasses.replace(cfg, frame=dataclasses.replace(cfg.frame, prop_guards=guards))
    slab = f'<geom type="box" pos="0 0 {CEILING_M + 0.05}" size="3 3 0.05" rgba="1 1 1 1"/>'
    scene = SceneParts(slab, {}, "", GRASS_TEXTURE, 1.0, (0, 0, -1), 0.5, 0.3)
    v = Vehicle(cfg, sensors="ideal", scene=scene)
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(0.8)
    v.run(3.0)
    v.set_sticks(Sticks(throttle=1.0))  # full climb into the ceiling
    return v


def test_an_unguarded_prop_on_the_ceiling_is_a_prop_strike():
    v = _under_a_ceiling(guards=False)
    v.run(2.0)
    assert v.state.crashed and v.state.crash_reason == "prop strike"
    v.run(2.0)
    assert v.state.altitude < 0.1  # it falls; it does not stick to the ceiling


def test_a_guarded_drone_bumps_the_ceiling_and_flies_on():
    v = _under_a_ceiling(guards=True)
    v.run(2.0)
    assert not v.state.crashed and v.armed
    assert v.state.position[2] > CEILING_M - 0.2  # up against it
    v.set_sticks(Sticks(throttle=0.5))
    v.run(2.0)
    assert not v.state.crashed and v.armed


def test_a_drone_on_the_ground_is_no_prop_strike():
    v = Vehicle("esp32_mini", sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(1.0)
    v.run(4.0)
    v.land()
    v.run(8.0)
    assert not v.state.crashed and v.fc.disarm_reason == "landed"


def _held_tilted(
    mode: FlightMode,
    seconds: float,
    roll_deg: float = 45.0,
    stick_roll: float = 0.0,
    name: str = "esp32_mini",
    sensors: str = "ideal",
) -> Vehicle:
    """Hovering, then held at a roll and in place by an outside spring, as a drone wedged
    in a gap or caught on a branch is: it cannot level, and it does not move."""
    v = Vehicle(name, sensors=sensors)
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(1.0)
    v.run(4.0)
    if mode is FlightMode.ACRO:
        v.set_mode(mode)
        v.set_sticks(Sticks(throttle=v.fc.hover_stick(v.state.battery_voltage)))
    else:
        v.set_sticks(Sticks(roll=stick_roll, throttle=0.5))
    m, d = v.sim.model, v.sim.data
    dof = m.jnt_dofadr[m.body_jntadr[v.sim.body_id]]
    p0 = d.xpos[v.sim.body_id].copy()
    mass = v.cfg.mass_kg
    inertia = m.body_inertia[v.sim.body_id]
    k = 400.0 * mass  # 20 rad/s in translation, 60 rad/s in rotation: far stiffer than the FC
    kr, cr = inertia * 60.0**2, 2 * inertia * 60.0
    for _ in range(round(seconds / v.dt)):
        if not v.armed:
            break
        s = v.state
        roll, pitch = s.euler[0], s.euler[1]
        w = s.angular_velocity
        d.qfrc_applied[dof : dof + 3] = -k * (d.xpos[v.sim.body_id] - p0) - 2 * math.sqrt(
            k * mass
        ) * np.asarray(s.velocity)
        d.qfrc_applied[dof + 3 : dof + 6] = -kr * np.array(
            [roll - math.radians(roll_deg), pitch, 0.0]
        ) - cr * np.asarray(w)
        v.step()
    return v


def test_stuck_at_an_angle_the_crash_check_disarms_after_two_seconds():
    v = _held_tilted(FlightMode.ALT_HOLD, 1.8)
    assert abs(math.degrees(v.state.euler[0]) - 45) < 10  # held where the test puts it
    assert v.armed  # not yet: ArduPilot waits 2 s
    v = _held_tilted(FlightMode.ALT_HOLD, 3.0)
    assert not v.armed and v.fc.disarm_reason == CRASHED


@pytest.mark.parametrize("name", ["esp32_mini", "quad5_pi5_hailo", "quad450_jetson"])
def test_the_crash_check_works_on_noisy_sensors(name):
    """The FC sees its estimate, noise and all; the check must still fire (ArduPilot
    filters the acceleration vector, so the noise averages out)."""
    v = _held_tilted(FlightMode.ALT_HOLD, 3.0, name=name, sensors="realistic")
    assert not v.armed and v.fc.disarm_reason == CRASHED


def test_a_small_tilt_or_acro_is_not_a_crash():
    # 30 deg commanded one way, held at 12 the other: 42 deg off, but leaning under 15 deg.
    assert _held_tilted(FlightMode.ALT_HOLD, 3.0, roll_deg=12.0, stick_roll=-1.0).armed
    assert _held_tilted(FlightMode.ACRO, 3.0).armed  # ArduPilot skips ACRO too


@pytest.mark.parametrize("name", ["esp32_mini", "quad5_pi5_hailo", "quad450_jetson"])
def test_hard_flying_is_not_a_crash(name):
    """Full stick one way, then the other: big angle errors, but brief."""
    v = Vehicle(name, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(3.0)
    v.run(6.0)
    for stick in (1.0, -1.0, 1.0, -1.0):
        v.set_sticks(Sticks(roll=stick, throttle=0.5))
        v.run(0.6)
    v.set_sticks(Sticks(throttle=0.5))
    v.run(2.0)
    assert v.armed and not v.state.crashed


def test_a_disarmed_drone_on_its_side_is_no_prop_strike():
    """Props stopped: one resting on the floor is just the drone lying there."""
    v = Vehicle("esp32_mini", sensors="ideal")
    m, d = v.sim.model, v.sim.data
    adr = m.jnt_qposadr[m.body_jntadr[v.sim.body_id]]
    a = math.radians(80)
    d.qpos[adr + 2] = 0.04
    d.qpos[adr + 3 : adr + 7] = [math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]
    for _ in range(40):  # it falls onto its side props
        v.step()
        if _prop_touches(v):
            break
    assert _prop_touches(v) and not v.state.crashed


def _prop_touches(v: Vehicle) -> bool:
    d = v.sim.data
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 in v.sim.prop_geoms) != (c.geom2 in v.sim.prop_geoms):
            return True
    return False


@pytest.mark.parametrize("name", ["esp32_mini", "quad5_pi5_hailo", "quad450_jetson"])
def test_a_prop_at_ground_idle_tipped_onto_the_floor_strikes(name):
    v = Vehicle(name, sensors="ideal")
    v.set_mode(FlightMode.ANGLE)
    v.set_sticks(Sticks(throttle=0.0))
    assert v.arm()
    v.run(0.5)  # motors at ground idle
    assert v.armed and np.all(v.sim.omega > 0)
    m, d = v.sim.model, v.sim.data
    adr = m.jnt_qposadr[m.body_jntadr[v.sim.body_id]]
    a = math.radians(80)
    d.qpos[adr + 2] = 0.06
    d.qpos[adr + 3 : adr + 7] = [math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]
    for _ in range(100):
        v.step()
        if v.state.crashed:
            break
    assert v.state.crash_reason == "prop strike"
