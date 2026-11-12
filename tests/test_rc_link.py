"""The pilot's radio: delay, lost packets, and Betaflight's failsafe when it goes quiet."""

import dataclasses

import numpy as np
import pytest

from drone_sim.config import load_profile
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


def _blind():
    """The micro with no altitude sensor (no barometer, no rangefinder): no ALT_HOLD, so
    a lost link is Betaflight's: throttle off, then the motors stop (DROP)."""
    cfg = load_profile("esp32_mini")
    s = dataclasses.replace(cfg.sensors, baro=False, rangefinder_max_m=0.0, velocity_source="none")
    return dataclasses.replace(cfg, sensors=s)


def _flying(mode=FlightMode.ANGLE, profile=None, **rc) -> Vehicle:
    v = Vehicle(profile or _blind(), sensors="ideal", rc_link=RcLinkConfig(**rc))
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


@pytest.mark.parametrize("mode", [FlightMode.ANGLE, FlightMode.ALT_HOLD, FlightMode.LOITER])
def test_with_an_altitude_sensor_a_lost_link_lands(mode):
    """ArduPilot's FS_THR_ENABLE = Land: at stage 1 it lands where it is (holding the
    position with flow), sticks centred. Betaflight's throttle cut first dropped the micro
    from ANGLE at 6.8 m/s, and in ALT_HOLD the throttle-down frame was a full descent."""
    if mode is FlightMode.ANGLE:
        v = _flying(mode, profile="esp32_mini")
    else:
        v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig())
        v.set_sticks(Sticks(throttle=0.5))
        v.run(0.6)  # the first packets
        v.set_mode(mode)
        v.takeoff(1.0)
        v.run(4.0)
    z0, p0 = v.state.altitude, v.state.position[:2].copy()
    t0 = v.state.time
    v.rc.outage(t0, 60.0)
    v.set_sticks(Sticks(pitch=1.0, throttle=1.0))  # never arrives
    v.run(0.45)
    assert v.rc.stage == STAGE1 and v.fc.auto == "land", v.messages()
    assert v.mode in (FlightMode.LOITER, FlightMode.ALT_HOLD)
    assert v._fc_sticks == Sticks(throttle=0.5)
    assert any("no RC signal, landing" in m for m in v.messages(t0))
    assert not any("DROP" in m for m in v.messages(t0))
    worst_vz = 0.0
    while v.armed and v.state.time < t0 + 30.0:
        v.run(0.05)
        worst_vz = min(worst_vz, float(v.state.velocity[2]))
    assert not v.armed and v.fc.disarm_reason == "landed", v.messages()
    assert not v.sim.crashed and v.state.altitude < 0.05
    assert worst_vz > -1.2  # its descent speed, not a fall (it fell at 6.8 m/s)
    assert z0 > 0.3
    if mode is FlightMode.LOITER:
        assert np.linalg.norm(v.state.position[:2] - p0) < 0.3


def test_with_an_altitude_sensor_on_the_ground_it_still_disarms():
    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig())
    v.set_mode(FlightMode.ALT_HOLD)
    v.set_sticks(Sticks(throttle=0.5))
    v.run(0.2)
    assert v.arm()
    v.rc.outage(v.state.time, 3.0)
    v.run(1.6)
    assert not v.armed and v.fc.disarm_reason.startswith("failsafe")
    assert not v.sim.crashed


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
    v = Vehicle(_blind(), sensors="ideal", rc_link=RcLinkConfig())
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


def test_after_the_link_is_back_a_mode_change_takes_over():
    """As ArduPilot: when the signal returns the failsafe's landing carries on (a stick
    still held up from before must not climb away with it); a mode change takes over."""
    v = Vehicle("esp32_mini", sensors="ideal", rc_link=RcLinkConfig())
    v.set_sticks(Sticks(throttle=0.5))
    v.run(0.6)
    v.set_mode(FlightMode.LOITER)
    v.takeoff(2.0)
    v.run(5.0)
    t0 = v.state.time
    v.rc.outage(t0, 0.8)
    v.set_sticks(Sticks(throttle=0.8))
    v.run(2.0)
    assert v.rc.stage == OK and v.fc.auto == "land", v.messages(t0)
    assert not any("cancelled by pilot" in m for m in v.messages(t0))
    v.set_mode(FlightMode.ALT_HOLD)
    v.run(0.5)
    assert v.fc.auto is None and any("cancelled by pilot" in m for m in v.messages(t0))
    assert v.state.velocity[2] > 0.2
