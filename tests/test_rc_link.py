"""The pilot's radio: delay, lost packets, and Betaflight's failsafe when it goes quiet."""

import numpy as np
import pytest

from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.rc_link import HOLD, OK, STAGE1, STAGE2, RcLink, RcLinkConfig
from drone_sim.vehicle import Vehicle

DT = 0.002


def _first_seen(link: RcLink, t0: float) -> float:
    """Pilot moves the roll stick at t0: when does the flight controller see it?"""
    t = 0.0
    while t < t0:
        link.update(t, Sticks())
        t += DT
    while True:
        sticks, _ = link.update(t, Sticks(roll=1.0))
        if sticks.roll == 1.0:
            return t - t0
        t += DT


def test_the_delay_is_the_measured_one():
    cfg = RcLinkConfig()
    delays = [_first_seen(RcLink(cfg), t0) for t0 in np.linspace(0.2, 0.21, 23)]
    assert np.mean(delays) == pytest.approx(cfg.latency_ms / 1000, abs=0.002)
    assert np.ptp(delays) == pytest.approx(1 / cfg.rate_hz, abs=2 * DT)  # waits for a packet


def test_losses_are_the_set_fraction_and_come_in_bursts():
    link = RcLink(RcLinkConfig(loss=0.1, loss_burst=4.0), seed=3)
    runs, run = [], 0
    for _ in range(40000):
        lost = link._lose()
        if lost:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    assert np.mean(runs) == pytest.approx(4.0, rel=0.1)
    assert sum(runs) / 40000 == pytest.approx(0.1, rel=0.1)


def _flying(mode=FlightMode.ANGLE, **rc) -> Vehicle:
    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig(**rc))
    v.run(0.2)
    v.set_mode(mode)
    v.set_sticks(Sticks(throttle=0.0))
    v.run(0.05)
    assert v.arm()
    v.set_sticks(Sticks(throttle=0.62))
    v.run(1.5)
    assert v.state.altitude > 0.3 and v.armed
    return v


def test_betaflights_failsafe_timeline():
    v = _flying()
    v.set_sticks(Sticks(pitch=0.3, throttle=0.62))
    v.run(0.1)
    t0 = v.state.time
    v.rc.outage(t0, 3.0)
    seen = {}
    while v.state.time < t0 + 2.0:
        v.step()
        seen.setdefault(v.rc.stage, v.state.time - t0)
    # The last packet before the outage arrived ~15 ms after it was sent.
    assert seen[HOLD] == pytest.approx(0.1 + 0.015, abs=0.01)
    assert seen[STAGE1] == pytest.approx(0.4 + 0.015, abs=0.01)
    assert seen[STAGE2] == pytest.approx(1.5 + 0.015, abs=0.01)
    assert not v.armed and "failsafe" in v.fc.disarm_reason


def test_sticks_during_the_failsafe():
    v = _flying()
    v.set_sticks(Sticks(pitch=0.3, throttle=0.62))
    v.run(0.1)
    v.rc.outage(v.state.time, 3.0)
    v.set_sticks(Sticks(pitch=-1.0, throttle=1.0))  # the pilot's sticks no longer arrive
    v.run(0.25)
    assert v.rc.stage == HOLD and v._fc_sticks.pitch == 0.3 and v._fc_sticks.throttle == 0.62
    v.run(0.3)
    assert v.rc.stage == STAGE1 and v._fc_sticks == Sticks(throttle=0.0)


def test_after_a_drop_arming_waits_for_the_signal():
    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig())
    v.set_mode(FlightMode.ANGLE)
    v.run(0.2)
    assert v.arm()  # armed on the ground (a drop in the air ends in a crash)
    v.rc.outage(v.state.time, 2.0)
    v.run(2.1)
    assert not v.armed and v.fc.disarm_reason.startswith("failsafe")
    v.run(0.1)  # signal back for ~0.1 s: not yet
    assert not v.arm()
    v.run(0.6)
    assert v.rc.stage == OK and v.arm()


def test_a_receiver_without_failsafe_flies_away():
    """FS-iA6B with no failsafe set: it repeats the last sticks, nothing notices."""
    v = _flying(receiver="hold")
    v.set_sticks(Sticks(pitch=0.4, throttle=0.62))
    v.run(0.1)
    v.rc.outage(v.state.time, 3.0)
    v.set_sticks(Sticks(throttle=0.0))  # the pilot cuts the throttle: in vain
    v.run(2.5)
    assert v.rc.stage == OK and v.armed and v._fc_sticks.pitch == 0.4


def test_a_companion_computer_flight_ignores_the_pilots_radio():
    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig())
    v.set_sticks(Sticks(throttle=0.5))
    v.run(0.2)
    v.takeoff(1.0)
    v.run(3.0)
    v.set_mode(FlightMode.GUIDED)
    v.rc.outage(v.state.time, 3.0)
    for _ in range(150):
        v.set_velocity(0.0, 0.0, 0.0)
        v.run(0.02)
    assert v.rc.stage == STAGE2 and v.armed


def test_without_a_radio_nothing_changes():
    a = Vehicle("esp32_mini", sensors="ideal")
    b = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig(latency_ms=0.0))
    assert a.rc is None
    for v in (a, b):
        v.set_sticks(Sticks(throttle=0.5))
        v.takeoff(1.0)
        v.run(3.0)
    assert np.allclose(a.state.position, b.state.position, atol=0.02)


@pytest.mark.parametrize(
    "kw", [{"receiver": "failsafe"}, {"rate_hz": 0}, {"loss": 1.0}, {"loss_burst": 0.5}]
)
def test_a_wrong_link_is_an_error(kw):
    with pytest.raises(ValueError):
        RcLinkConfig(**kw)


@pytest.mark.parametrize("argv", [["fly", "--rc-loss", "1.5"], ["fly", "--rc-latency", "-3"]])
def test_a_wrong_radio_flag_is_an_error(argv):
    from drone_sim.cli import main

    assert main(argv) == 2


def test_takeoff_waits_for_the_signal_too():
    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig())
    v.run(0.2)
    v.rc.outage(v.state.time, 2.0)
    v.run(2.1)
    assert v.rc.stage != OK
    v.takeoff(1.0)
    assert not v.armed
    v.run(0.6)
    v.takeoff(1.0)
    assert v.armed


def test_a_raised_throttle_cannot_arm_before_the_first_packet():
    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig())
    v.set_mode(FlightMode.ANGLE)
    v.set_sticks(Sticks(throttle=0.8))
    assert not v.arm()


def test_a_reset_run_repeats_a_fresh_one():
    def losses(v):
        v.set_sticks(Sticks(throttle=0.5))
        v.run(2.0)
        return v.rc.lost

    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig(loss=0.2), seed=3)
    first = losses(v)
    v.reset()
    assert losses(v) == first > 0


@pytest.mark.parametrize("loss, burst", [(0.85, 4.0), (0.6, 1.0), (0.3, 1.0)])
def test_heavy_loss_is_still_the_set_fraction(loss, burst):
    link = RcLink(RcLinkConfig(loss=loss, loss_burst=burst), seed=5)
    lost = sum(link._lose() for _ in range(60000))
    assert lost / 60000 == pytest.approx(loss, abs=0.015)
