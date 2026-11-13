"""The arm: servo torque and speed limits, the balance, the claw's grip, and a pick-up flown
end to end."""

import dataclasses
import math

import mujoco
import numpy as np
import pytest
import yaml

from drone_sim.config import PROFILES_DIR, ConfigError, load_profile, parse_profile
from drone_sim.missions.pickup import Cargo, fly_pickup, pickup_scene
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.arm import PALM_HALF_Z, SERVOS, geometry, hold_force_n
from drone_sim.physics.world import DroneSim

ARM = "quad450_arm"


def _with_servo(name: str):
    cfg = load_profile(ARM)
    return dataclasses.replace(cfg, arm=dataclasses.replace(cfg.arm, servo=name))


def _pinned(sim: DroneSim, pos, seconds: float, each=None) -> None:
    """Step the physics with the drone held still at ``pos`` (the arm moves freely).

    Zeroing the body's velocity alone is not enough: within each step the whole drone
    would fall freely and the arm, falling with it, would weigh nothing. A huge inertia on
    the free joint keeps the body put inside the step too."""
    m, d = sim.model, sim.data
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    m.dof_armature[va : va + 6] = 1e6
    end = d.time + seconds
    while d.time < end:
        d.qpos[qa : qa + 3] = pos
        d.qpos[qa + 3 : qa + 7] = (1.0, 0.0, 0.0, 0.0)
        d.qvel[va : va + 6] = 0.0
        sim.arm.step(sim.dt, d.time)
        mujoco.mj_step(m, d)
        if each is not None:
            each()


def test_a_servo_that_is_too_weak_cannot_hold_the_arm_out():
    """Straight out forward the arm needs ~0.45 N m at the shoulder: a DS3218 (1.86 N m)
    holds it, an MG90S (0.18 N m) stalls and the arm sags."""
    held = {}
    for name in ("ds3218", "mg90s"):
        sim = DroneSim(_with_servo(name))
        sim.arm.move(90.0, 0.0)
        _pinned(sim, (0.0, 0.0, 1.5), 2.0)
        held[name] = math.degrees(sim.arm.joints[0])
    assert held["ds3218"] == pytest.approx(90.0, abs=3.0)
    assert held["mg90s"] < 45.0


def test_a_servo_swings_no_faster_than_its_datasheet_speed():
    sim = DroneSim(load_profile(ARM))
    speed = SERVOS["ds3218"].speed_dps
    sim.arm.move(0.0, 90.0)  # shoulder from -90 to 0 deg
    t0, reached = sim.data.time, None

    def watch():
        nonlocal reached
        if reached is None and math.degrees(sim.arm.joints[0]) > -3.0:
            reached = sim.data.time - t0

    _pinned(sim, (0.0, 0.0, 1.5), 1.5, watch)
    assert reached is not None
    assert 87.0 / speed <= reached < 3 * 90.0 / speed


def test_the_frame_is_balanced_with_the_arm_stowed_and_the_arm_moves_it():
    sim = DroneSim(load_profile(ARM))
    m, d, b = sim.model, sim.data, sim.body_id
    assert np.allclose(d.subtree_com[b] - d.xpos[b], 0.0, atol=1e-5)
    sim.arm.move(0.0, 0.0)  # hanging straight down (in the air: it reaches below the feet)
    _pinned(sim, (0.0, 0.0, 1.5), 1.5)
    mujoco.mj_forward(m, d)
    assert np.allclose(np.degrees(sim.arm.joints), 0.0, atol=3.0)
    shift = d.subtree_com[b] - d.xpos[b]
    assert shift[0] > 0.005  # the claw came forward from behind the centre


def test_the_profile_counts_the_arm_and_rejects_unknown_servos():
    cfg = load_profile(ARM)
    names = [n for n, _ in cfg.mass_breakdown_g()]
    assert any("arm servos" in n for n in names) and any("claw" in n for n in names)
    raw = yaml.safe_load((PROFILES_DIR / f"{ARM}.yaml").read_text(encoding="utf-8"))
    raw["arm"]["servo"] = "sg9000"
    with pytest.raises(ConfigError, match="unknown servo"):
        parse_profile(raw)


def _over_the_box(seed: int, offset_y: float, cargo: Cargo):
    """A drone pinned with its open claw at the grip height round the box, ``offset_y`` off
    its centre along the closing direction; returns the sim and the drone position."""
    cfg = load_profile(ARM)
    scene, box = pickup_scene(seed, cargo=cargo)
    sim = DroneSim(cfg, scene=scene)
    g = geometry(cfg.arm, Airframe.from_config(cfg).body_half)
    cx, cy = g.claw_xy
    drop = -g.shoulder[2] + g.upper + g.fore + 2 * PALM_HALF_Z + g.finger
    top = sim.arm.cargo_position[2] + cargo.size_m / 2
    high = np.array([box[0] - cx, box[1] - cy + offset_y, top + drop + 0.15])
    sim.arm.move(0.0, 0.0)
    _pinned(sim, high, 1.5)  # arm out, above the box
    low = high - (0, 0, 0.15 + 0.035)  # finger tips 3.5 cm down its sides
    _pinned(sim, low, 0.5)
    return sim, low


def test_the_claw_grips_a_box_off_centre_and_lifts_it():
    """2.5 cm off centre: a finger pushes the box to the middle and both close on it."""
    cargo = Cargo()
    sim, low = _over_the_box(3, 0.025, cargo)
    sim.arm.grip(True)
    _pinned(sim, low, 1.0)
    assert sim.arm.holding and not sim.arm.claw_shut
    _pinned(sim, low + np.array([0, 0, 0.5]), 1.0)
    assert sim.arm.cargo_position[2] > 0.4


def test_the_claw_closes_on_nothing_when_the_box_is_outside_it():
    sim, low = _over_the_box(3, 0.09, Cargo())  # past the 6.5 cm half opening
    sim.arm.grip(True)
    _pinned(sim, low, 1.0)
    assert not sim.arm.holding and sim.arm.claw_shut


def test_a_box_heavier_than_the_grip_slips_out():
    cfg = load_profile(ARM)
    heavy = Cargo(mass_g=1000 * 1.3 * hold_force_n(cfg.arm) / 9.81)
    sim, low = _over_the_box(3, 0.0, heavy)
    sim.arm.grip(True)
    _pinned(sim, low, 1.0)
    assert sim.arm.holding  # gripped while it stands on the ground
    _pinned(sim, low + np.array([0, 0, 0.3]), 1.0)
    assert not sim.arm.holding
    assert any("slipped" in e for e in sim.arm.events)
    assert sim.arm.cargo_position[2] < 0.1  # it fell out, not gripped again
    assert sim.arm.claw_shut


def test_flow_fused_with_gps_holds_velocity_better_low_down():
    """PX4's EKF2 with GPS and flow: low down the flow's few cm/s beat the GPS's."""
    from drone_sim.config import SensorsConfig
    from drone_sim.physics.world import DroneState
    from drone_sim.sensors.estimator import StateEstimator

    def rms(source: str) -> float:
        est = StateEstimator(
            SensorsConfig(velocity_source=source, gps_vel_noise_mps=0.05, rangefinder_max_m=8),
            seed=4,
        )
        err = []
        for i in range(4000):
            truth = DroneState(
                time=i * 0.01, position=np.array([0, 0, 0.8]), velocity=np.zeros(3),
                velocity_body=np.zeros(3), quaternion=np.array([1.0, 0, 0, 0]),
                rotation=np.eye(3), euler=np.zeros(3), angular_velocity=np.zeros(3),
                altitude=0.5, battery_voltage=16, battery_current=10, battery_soc=1,
                battery_used_mah=0, power_w=0, motor_rpm=np.zeros(4),
                motor_thrust=np.zeros(4), throttle=np.zeros(4), in_contact=False,
                crashed=False, range_down=0.8,
            )  # fmt: skip
            err.append(np.hypot(*est.estimate(truth).velocity[:2]))
        return float(np.sqrt(np.mean(np.square(err))))

    gps, fused = rms("gps"), rms("gps+flow")
    assert fused < 0.8 * gps


def test_a_pick_up_flown_with_ideal_sensors_lifts_the_box():
    """The whole mission: find the board, the claw over the box (its camera on the claw),
    reach, grip, lift and hold it."""
    r = fly_pickup(ARM, seed=2, sensors="ideal", max_time=90.0)
    assert r.picked, r.log
    assert r.grips == 1
    assert r.grip_error_m is not None and r.grip_error_m < 0.03


def test_a_held_box_does_not_count_as_the_drone_touching_something():
    """The fingers touch the held box all the time. Counted as a contact, it hid every
    impact (an impact is a contact that was not there a moment ago) for the whole carry."""
    cargo = Cargo()
    sim, low = _over_the_box(3, 0.0, cargo)
    sim.arm.grip(True)
    _pinned(sim, low, 1.0)
    for k in range(1, 21):  # lift it 1 m in 1 s (a jump would shake it out)
        _pinned(sim, low + np.array([0, 0, 0.05 * k]), 0.05)
    assert sim.arm.holding
    sim._check_crash()
    assert not sim._in_contact and not sim.crashed


def test_marker_preference_bias_and_height_offset():
    """The pick-up's markers: a big one beside the box on the ground (offset 40 cm and a
    box height down), a small one on the box. The small one is used when it is big enough
    in the picture; the gap between them is learned and corrects the big one alone."""
    from types import SimpleNamespace

    import cv2

    from drone_sim.perception.aruco import ArucoDetector, MarkerDetection

    det = ArucoDetector({21: 0.3, 22: 0.05}, cv2.aruco.DICT_4X4_50,
                        offsets={21: (0.0, -0.4, -0.07), 22: (0.0, 0.0)}, prefer=(22,))  # fmt: skip
    frame = SimpleNamespace(cam_to_body=np.eye(3), cam_pos_body=np.zeros(3),
                            attitude=np.eye(3), t_capture=0.0)  # fmt: skip

    def seen(*markers):
        det.detect = lambda _f: [MarkerDetection(i, np.zeros((4, 2)), np.array(p), px, 0.1,
                                                 np.eye(3)) for i, p, px in markers]  # fmt: skip
        return det.observe(frame).offset_world

    big = (21, (0.0, -0.4, 1.0), 120.0)  # the box's top 1.07 m away, the big marker says
    np.testing.assert_allclose(seen(big), [0.0, 0.0, 1.07])  # its height offset applied
    small = (22, (0.02, 0.0, 0.93), 30.0)  # the box is really 2 cm off
    np.testing.assert_allclose(seen(big, small), [0.02, 0.0, 0.93])  # preferred, >= 26 px
    np.testing.assert_allclose(det.bias, [0.02, 0.0, 0.0])  # xy only
    np.testing.assert_allclose(seen(big), [0.02, 0.0, 1.07])  # the big one, corrected
    tiny = (22, (0.02, 0.0, 0.93), 20.0)  # too small to trust, but the largest in view
    np.testing.assert_allclose(seen(tiny, (21, (0.0, -0.4, 1.0), 15.0)), [0.02, 0.0, 0.93])


def test_the_velocity_trim_reads_the_fcs_velocity_error_off_the_box_fixes():
    """The box does not move, so its fixes in the odometry frame drift at the FC's
    velocity error; the slope is the trim. A marker switch (a jump) is not a drift, and
    with the box out of view the trim fades."""
    from collections import deque
    from types import SimpleNamespace

    from drone_sim.missions.pickup import PickUp

    rng = np.random.default_rng(0)
    m = SimpleNamespace(now=0.0, _fixes=deque(), _trim=np.zeros(2), _trim_t=0.0)
    trim = PickUp.velocity_trim.__get__(m)
    e = np.array([0.03, -0.02])  # the FC thinks it hovers; it creeps the other way
    for k in range(60):  # 2 s of fixes at 30 Hz, 3 mm of noise each
        t = k / 30
        jump = np.array([0.08, 0.0]) if k == 45 else 0.0  # one fix off the other marker
        m._fixes.append((t, 6.0 + e * t + rng.normal(0, 0.003, 2) + jump))
        m.now = t + 0.07  # the fix arrives 70 ms after its exposure
        got = trim()
    np.testing.assert_allclose(got, e, atol=0.008)
    m.now += 1.0  # a second without a fix
    assert np.linalg.norm(trim()) < 0.45 * np.linalg.norm(e)
