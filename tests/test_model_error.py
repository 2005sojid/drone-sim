"""The flight controller still flies when its idea of the drone is off (as on real hardware)."""

import numpy as np
import pytest

from drone_sim.fc.controller import ModelError, Sticks
from drone_sim.vehicle import Vehicle

CENTER = Sticks(throttle=0.5)
# Mass and thrust off by 15 % each way, so the hover thrust it expects is off by up to
# x1.35 / x0.74; the inertia (the rate loop's gain) by 30 %. The corners that stress it.
ERRORS = [
    ModelError(mass=0.15, inertia=-0.3, thrust=-0.15),
    ModelError(mass=0.15, inertia=0.3, thrust=-0.15),
    ModelError(mass=-0.15, inertia=-0.3, thrust=0.15),
    ModelError(mass=-0.15, inertia=0.3, thrust=0.15),
]


def _flight(v: Vehicle) -> str:
    """Take off to 2 m, hold, fly forward, stop, land: what went wrong ("" = nothing)."""
    v.set_sticks(CENTER)
    v.takeoff(2.0)
    v.run(2.0 / v.cfg.fc.max_climb_mps * 2 + 4)
    alts = []
    for _ in range(12):
        v.run(0.25)
        alts.append(v.state.altitude)
    if abs(np.mean(alts) - 2.0) > 0.15 or np.ptp(alts) > 0.2:
        return f"height {np.mean(alts):.2f} +- {np.ptp(alts):.2f}"
    v.set_sticks(Sticks(pitch=-0.6, throttle=0.5))  # backwards: a gate's top bar is at 2 m ahead
    v.run(1.5)
    if v.state.velocity[0] > -0.5:
        return "no forward flight"
    v.set_sticks(CENTER)
    v.run(4.0)
    if np.degrees(np.abs(v.state.euler[:2])).max() > 5 or abs(v.state.altitude - 2.0) > 0.5:
        return "did not level out"
    v.land()
    v.run(12.0)
    if v.armed or v.fc.disarm_reason != "landed" or v.state.crashed:
        return f"landing: {v.fc.disarm_reason or 'still armed'}"
    return ""


@pytest.mark.parametrize("err", ERRORS, ids=lambda e: f"m{e.mass:+}_i{e.inertia:+}_t{e.thrust:+}")
def test_it_still_flies_and_after_learning_lands(profile_name, err):
    """First flight: it flies, holds its height and levels out (the integrators cover the
    error); the landing may still go wrong, as a first flight on a wrong profile can (the
    450 with x1.35 tipped over once on touchdown). Second flight, from what it learned of
    its hover thrust (ArduPilot's learn-and-save): all of it, landing included."""
    v = Vehicle(profile_name, sensors="ideal", model_error=err)
    first = _flight(v)
    assert first in ("", "landing: tipping over on touchdown"), first
    v.reset()  # back at the start (the field has gates further on); what it learned stays
    assert _flight(v) == ""
    expected = (1 + err.thrust) / (1 + err.mass)  # real hover thrust / the model's
    assert v.fc.hover_scale == pytest.approx(expected, rel=0.08)


def test_a_random_error_is_within_its_size():
    for seed in range(20):
        e = ModelError.random(0.2, seed)
        assert max(abs(e.mass), abs(e.inertia), abs(e.thrust)) <= 0.2
    assert ModelError.random(0.2, 1) == ModelError.random(0.2, 1)
    with pytest.raises(ValueError):
        ModelError(mass=-0.95)


def test_the_error_reaches_the_flight_controller():
    exact = Vehicle("esp32_mini", sensors="ideal")
    off = Vehicle("esp32_mini", sensors="ideal", model_error=ModelError(0.2, 0.3, 0.15))
    assert off.fc.mass == pytest.approx(exact.fc.mass * 1.2)
    assert np.allclose(off.fc.inertia, exact.fc.inertia * 1.3)
    assert off.fc.rotors.kt == pytest.approx(exact.fc.rotors.kt * 1.15)
    assert off.sim.airframe.mass == exact.sim.airframe.mass  # the drone itself is the same
