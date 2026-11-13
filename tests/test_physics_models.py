import mujoco
import numpy as np
import pytest

from drone_sim.calc import analyze
from drone_sim.config import G
from drone_sim.fc.mixer import Mixer
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.battery import Battery, cell_ocv
from drone_sim.physics.propulsion import RotorModel, ground_effect_factor


def test_thrust_grows_with_throttle(cfg):
    rotor = RotorModel.from_config(cfg)
    v = cfg.battery.cells * 3.8
    thrust = rotor.thrust(rotor.steady_omega(np.linspace(0, 1, 11), v))
    assert thrust[0] == 0
    assert np.all(np.diff(thrust[1:]) > 0)


def test_thrust_grows_with_voltage(cfg):
    rotor = RotorModel.from_config(cfg)
    assert rotor.max_thrust(cfg.battery.cells * 4.2) > rotor.max_thrust(cfg.battery.cells * 3.5)


def test_inverse_model_roundtrip(cfg):
    rotor = RotorModel.from_config(cfg)
    v = cfg.battery.cells * 3.9
    for frac in (0.1, 0.4, 0.8):
        target = frac * rotor.max_thrust(v)
        u = rotor.throttle_for_thrust(target, v)
        assert rotor.thrust(rotor.steady_omega(u, v)) == pytest.approx(target, rel=1e-6)


def test_ground_effect_only_near_ground():
    r = 0.06
    assert ground_effect_factor(np.array(5.0), r) == pytest.approx(1.0, abs=1e-3)
    assert 1.05 < ground_effect_factor(np.array(0.03), r) <= 1.3


def test_battery_drains_and_sags(cfg):
    bat = Battery(cfg.battery)
    rest = bat.voltage
    for _ in range(1000):
        bat.step(10.0, 0.01)  # 10 A for 10 s
    assert bat.used_mah == pytest.approx(10 * 10 / 3.6, rel=1e-6)
    assert bat.voltage < rest
    assert bat.soc < 1.0


def test_ocv_curve_is_monotonic():
    values = [cell_ocv(s) for s in np.linspace(0, 1, 50)]
    assert np.all(np.diff(values) >= 0)
    assert values[-1] == pytest.approx(4.2)


def test_shipped_profiles_are_flyable(cfg):
    perf = analyze(cfg)
    assert perf.thrust_to_weight > 1.8  # the flow-deck micro is honestly marginal
    assert 0.15 < perf.hover_throttle < 0.7
    assert 3 < perf.flight_time_min < 40


def test_overloaded_drone_gets_a_warning(cfg):
    import dataclasses

    heavy = dataclasses.replace(
        cfg,
        components=(*cfg.components, type(cfg.components[0])("anvil", cfg.mass_kg * 8000)),
    )
    perf = analyze(heavy)
    assert perf.thrust_to_weight < 1.3
    assert any("thrust-to-weight" in w for w in perf.warnings)


def test_allocation_signs(cfg):
    af = Airframe.from_config(cfg)
    rotor = RotorModel.from_config(cfg)
    alloc = af.allocation_matrix(rotor.torque_to_thrust)
    left = af.motor_xy[:, 1] > 0
    front = af.motor_xy[:, 0] > 0
    f = np.where(left, 1.0, 0.0)  # push only the left motors
    assert (alloc @ f)[1] > 0  # positive roll torque = roll right (FLU)
    f = np.where(front, 0.0, 1.0)  # push only the rear motors
    assert (alloc @ f)[2] > 0  # positive pitch torque = nose down (FLU)


def test_mixer_hover_is_symmetric(cfg):
    af = Airframe.from_config(cfg)
    rotor = RotorModel.from_config(cfg)
    mixer = Mixer(af, rotor, cfg.fc.idle_throttle)
    v = cfg.battery.cells * 3.8
    u, info = mixer.mix(af.mass * G, np.zeros(3), v)
    assert np.allclose(u, u[0])
    assert info["thrusts"].sum() == pytest.approx(af.mass * G, rel=1e-6)


def test_mixer_respects_limits_under_saturation(cfg):
    af = Airframe.from_config(cfg)
    rotor = RotorModel.from_config(cfg)
    mixer = Mixer(af, rotor, cfg.fc.idle_throttle)
    v = cfg.battery.cells * 3.8
    _, f_max = mixer.thrust_limits(v)
    all_out = af.motor_count * f_max  # every motor flat out
    # Roll / pitch torque beyond what the frame can give (all motors on one side at full
    # thrust, at the arm's length, is more than any layout has): 10 N*m on the 450 quad,
    # 45 on the heavy hexa.
    rp = 5.0 * af.arm_length * f_max
    u, info = mixer.mix(all_out, np.array([rp, -rp, 5.0]), v)
    assert np.all(u <= 1.0) and np.all(u >= cfg.fc.idle_throttle)
    assert np.all(info["thrusts"] <= f_max + 1e-9)
    assert info["rp_scale"] < 1.0


def _table_sim(cfg, extra=""):
    """A 1 x 1 m table, its top 0.75 m up, at the origin; the drone spawns 2 m away."""
    from drone_sim.physics.room import SceneParts
    from drone_sim.physics.scene import GRASS_TEXTURE
    from drone_sim.physics.world import DroneSim

    xml = '<geom type="box" pos="0 0 0.375" size="0.5 0.5 0.375" rgba="0.5 0.4 0.3 1"/>' + extra
    scene = SceneParts(xml, {}, "", GRASS_TEXTURE, 1.0, (0, 0, -1), 0.5, 0.3, spawn_xy=(2, 0))
    return DroneSim(cfg, scene=scene)


def _factor(sim, x, z):
    """Ground effect on each rotor, the drone level at (x, 0, z)."""
    sim._surface_next = 0.0  # look again
    rotor_z = np.full(sim.n, z)
    return sim._ground_effect(rotor_z, np.array([x, 0.0, z]), np.eye(3))


def test_a_table_under_the_rotors_gives_ground_effect(cfg):
    sim = _table_sim(cfg)
    r = sim.rotors.radius
    over_table = _factor(sim, 0.0, 0.75 + r)
    assert over_table == pytest.approx(ground_effect_factor(np.array(r), r))
    assert over_table.min() > 1.05
    # Beside the table at the same height: the floor's alone, as before.
    beside = _factor(sim, 2.0, 0.75 + r)
    assert np.array_equal(beside, ground_effect_factor(np.full(sim.n, 0.75 + r), r))
    # High over the table (more than four rotor radii, the cut-off): nothing.
    high = max(1.5, 0.75 + 4.5 * r)  # 15" props reach 0.76 m
    assert np.array_equal(_factor(sim, 0.0, high), ground_effect_factor(np.full(sim.n, high), r))


def test_drawn_meshes_and_thin_boards_change_nothing(cfg):
    # A world's drawn mesh (group 2) does not count, its collision boxes do; a 6 mm dock
    # board is below the furniture threshold, the floor's effect covers it.
    drawn = '<geom type="box" pos="3 0 0.4" size="0.5 0.5 0.4" group="2" contype="0"/>'
    board = '<geom type="box" pos="5 0 0.003" size="0.3 0.3 0.003"/>'
    sim = _table_sim(cfg, drawn + board)
    r = sim.rotors.radius
    for x, z in ((3.0, 0.8 + r), (5.0, 0.006 + r)):
        assert np.array_equal(_factor(sim, x, z), ground_effect_factor(np.full(sim.n, z), r))


def test_a_hover_over_a_table_needs_less_throttle(cfg):
    """The whole step: at the same throttle a drone just above a table gets more lift."""
    sim = _table_sim(cfg)
    r = sim.rotors.radius
    above = max(1.2 * r, sim.airframe.rest_height + 0.01)  # the legs clear the top
    if ground_effect_factor(np.array(above), r) < 1.02:  # the bound asserted below
        pytest.skip("its legs hold the props too high over the table (the arm drone's 270 mm)")
    lifts, heights = [], []
    for x in (0.0, 2.0):
        sim.reset()
        steps = int(8 * cfg.motor.time_constant / sim.dt) + 1  # the motors settle
        for _ in range(steps):  # held in place (a hand on a test stand)
            sim.data.qpos[:3] = (x, 0.0, 0.75 + above)
            sim.data.qvel[:] = 0.0
            mujoco.mj_forward(sim.model, sim.data)
            sim.step(np.full(sim.n, 0.5))
        lifts.append(sim.thrusts.sum())
        heights.append(float(sim.data.qpos[2]))
    # ...but the effect is steep that low: compare at where it is now.
    ge = ground_effect_factor
    expected = float(ge(np.array(heights[0] - 0.75), r) / ge(np.array(heights[1]), r))
    assert expected > 1.02
    assert lifts[0] / lifts[1] == pytest.approx(expected, rel=0.01)
