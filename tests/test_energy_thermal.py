"""Battery dynamics, motor / ESC heating and the in-flight aerodynamics (inflow, VRS)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from drone_sim.calc import _hover, analyze, simulate_hover_flight
from drone_sim.config import G, air_density, load_profile
from drone_sim.fc.controller import Sticks
from drone_sim.physics.battery import (
    CELL_FLOOR_V,
    DEAD_CELL_V,
    Battery,
    capacity_factor,
    resistance_scale,
)
from drone_sim.physics.propulsion import RotorModel, vortex_ring_severity
from drone_sim.physics.thermal import (
    ESC_FAIL_C,
    MOTOR_BURN_C,
    MOTOR_RISE_AT_RATED_K,
    PowertrainThermal,
    steady_state,
)
from drone_sim.physics.world import DroneSim
from drone_sim.vehicle import Vehicle


@pytest.fixture(scope="module")
def quad5():
    return load_profile("quad5_pi5_hailo")


# ---- battery --------------------------------------------------------------------------------


def test_sag_grows_under_sustained_load_and_recovers(quad5):
    b = Battery(quad5.battery)
    b.step(40.0, 0.01)
    instant = b.open_circuit_voltage - b.voltage
    for _ in range(3000):  # 30 s at 40 A
        b.step(40.0, 0.01)
    sustained = b.open_circuit_voltage - b.voltage
    # The slow (RC) part of the sag builds up (partly offset: the pack warms, R0 falls).
    assert sustained > 1.15 * instant
    for _ in range(6000):  # 60 s resting
        b.step(0.0, 0.01)
    assert b.open_circuit_voltage - b.voltage < 0.1 * sustained  # and recovers


def test_cold_pack_sags_more_and_warms_up(quad5):
    assert resistance_scale(0.5, 0.0) == pytest.approx(2.2, rel=0.15)
    assert resistance_scale(0.5, 25.0) == pytest.approx(1.0)
    assert resistance_scale(0.0, 25.0) == pytest.approx(2.0)  # near empty
    cold, warm = Battery(quad5.battery, ambient_c=0.0), Battery(quad5.battery, ambient_c=25.0)
    cold.step(30.0, 0.01)
    warm.step(30.0, 0.01)
    assert cold.voltage < warm.voltage - 0.3
    for _ in range(12000):  # 2 minutes at 30 A
        cold.step(30.0, 0.01)
    assert cold.temp_c > 5.0  # I^2 R heats it


def test_cold_pack_gives_less_of_its_charge():
    assert capacity_factor(25.0) == 1.0
    assert capacity_factor(0.0) == pytest.approx(0.85)
    assert capacity_factor(-20.0) == pytest.approx(0.70)


def test_empty_pack_collapses_and_never_creates_energy(quad5):
    b = Battery(dataclasses.replace(quad5.battery, capacity_mah=20))
    heat_bound = []
    for _ in range(4000):  # 40 s at 30 A from a 20 mAh pack
        before, ocv = b.temp_c, b.open_circuit_voltage
        b.step(30.0, 0.01)
        heat_bound.append((b.temp_c - before, 30.0 * (ocv - b.voltage)))
    assert b.remaining_fraction == 0.0
    # Run far past empty it collapses to DEAD_CELL_V (it held 2.5 V a cell for ever: a
    # micro hovered on that for 3000 s).
    assert b.cell_voltage == pytest.approx(DEAD_CELL_V)
    assert b.open_circuit_voltage / quad5.battery.cells < 3.0
    # Heat per step never exceeds the power actually lost inside the pack.
    c = b._heat_capacity
    assert all(dt_c * c <= lost * 0.01 + 1e-9 for dt_c, lost in heat_bound)


def test_capacity_counting_is_unchanged(quad5):
    b = Battery(quad5.battery)
    for _ in range(3600):
        b.step(10.0, 0.1)  # 10 A for 360 s = 1 Ah
    assert b.used_mah == pytest.approx(1000.0, rel=1e-6)
    assert b.soc == pytest.approx(1 - 1.0 / quad5.battery.capacity_ah, rel=1e-6)


# ---- motor / ESC heating -------------------------------------------------------------------


def test_time_stepping_settles_where_the_steady_state_formula_says(quad5):
    """Integrate the thermal ODE for 20 min at the rated current and compare with the
    closed-form rise the calibration promises (independent code paths)."""
    rotor = RotorModel.from_config(quad5)
    th = PowertrainThermal(quad5, rotor)
    v = quad5.battery.cells * 3.8
    u = np.ones(4)
    omega = rotor.steady_omega(u, v)
    current = np.full(4, quad5.motor.rated_current_a)
    for _ in range(12000):
        th.step(0.1, u, v, omega, current, rotor.thrust(omega))
    assert th.motor_c[0] - th.ambient_c == pytest.approx(MOTOR_RISE_AT_RATED_K, rel=0.02)
    # And from the calculator's steady-state helper at a partial throttle.
    st = steady_state(quad5, rotor, 0.4, v)
    th2 = PowertrainThermal(quad5, rotor)
    u = np.full(4, 0.4)
    omega = rotor.steady_omega(u, v)
    for _ in range(12000):
        th2.step(0.1, u, v, omega, rotor.current(u, v, omega), rotor.thrust(omega))
    assert th2.motor_c[0] == pytest.approx(st["motor_c"], abs=0.1)
    assert th2.esc_c[0] == pytest.approx(st["esc_c"], abs=0.1)


def test_power_drawn_equals_shaft_power_plus_heat(quad5):
    """Energy balance: what the motors + ESCs take from the battery is either shaft power
    or heat in a motor / ESC (nothing created, nothing lost)."""
    rotor = RotorModel.from_config(quad5)
    th = PowertrainThermal(quad5, rotor)
    v = 15.2
    for duty in (0.15, 0.3, 0.5, 0.8, 1.0):
        u = np.full(4, duty)
        omega = rotor.steady_omega(u, v)
        i_m = rotor.current(u, v, omega)
        drawn = float(np.sum(rotor.battery_current(u, v, omega))) * v
        shaft = float(np.sum((i_m - rotor.no_load_current) / rotor.kv_rad * omega))
        q_m, q_e = th.heat(u, v, omega, i_m)
        assert drawn == pytest.approx(shaft + float(np.sum(q_m + q_e)), rel=1e-9), duty


def test_overloaded_motor_burns_out_and_stops(quad5):
    rotor = RotorModel.from_config(quad5)
    th = PowertrainThermal(quad5, rotor)
    v = 16.0
    u = np.array([1.0, 0.3, 0.3, 0.3])
    omega = rotor.steady_omega(u, v)
    current = rotor.current(u, v, omega)
    current[0] = 3 * quad5.motor.rated_current_a  # e.g. a stalled / oversized prop
    events = []
    for _ in range(3000):  # up to 5 min
        events += th.step(0.1, u, v, omega, current, rotor.thrust(omega))
        if th.motor_dead[0]:
            break
    assert th.motor_dead[0] and not th.motor_dead[1:].any()
    assert not th.working[0] and th.working[1:].all()
    assert any("motor 1 burned out" in e for e in events)
    assert any("motor 1 hot" in e for e in events)  # warned first
    assert th.motor_c[0] >= MOTOR_BURN_C


def test_sim_stops_a_dead_motor_and_reports_it(quad5):
    v = Vehicle(quad5, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.sim.thermal.esc_c[2] = ESC_FAIL_C + 1
    v.sim.thermal.esc_dead[2] = True
    v.sim.thermal.motor_c[0] = MOTOR_BURN_C - 0.01
    v.sim.thermal.motor_dead[0] = False
    v.sim.thermal.p = dataclasses.replace(v.sim.thermal.p, motor_capacity=1e-3)
    v.takeoff()
    v.run(1.0)
    st = v.state
    assert st.throttle[2] == 0.0 and not st.motor_ok[2]
    # The burned motor heats instantly with tiny capacity: it dies, and the FC hears it.
    assert not st.motor_ok[0]
    assert any("burned out" in m for m in v.messages())


def test_hover_temperatures_are_plausible():
    """Long-hover temperatures of the shipped drones: warm, not hot (25 C air)."""
    for name in ("quad5_pi5_hailo", "quad450_jetson", "esp32_mini"):
        perf = analyze(load_profile(name))
        assert 30 < perf.hover_motor_c < 90, (name, perf.hover_motor_c)
        assert 25 < perf.hover_esc_c < 90, (name, perf.hover_esc_c)


# ---- calculator ------------------------------------------------------------------------------


def test_flight_time_integration_is_close_to_capacity_over_current_for_a_good_pack(quad5):
    perf = analyze(quad5)
    naive = quad5.battery.capacity_ah * 0.8 / perf.hover_current_a * 60  # at 50 % charge
    assert perf.flight_time_min == pytest.approx(naive, rel=0.08)
    assert "reserve" in perf.flight_end


def test_undersized_pack_ends_the_flight_on_voltage(quad5):
    small = dataclasses.replace(
        quad5,
        battery=dataclasses.replace(quad5.battery, capacity_mah=450, internal_resistance_mohm=150),
    )
    seconds, reason, _ = simulate_hover_flight(small, RotorModel.from_config(small))
    assert "sag" in reason
    perf = analyze(small)
    assert perf.flight_time_min * 60 == pytest.approx(seconds)


def test_cold_air_shortens_the_flight(quad5):
    warm, cold = analyze(quad5, 25.0), analyze(quad5, -5.0)
    assert cold.flight_time_min < warm.flight_time_min
    assert any("cold" in w for w in cold.warnings)


def test_calculator_agrees_with_the_simulator(quad5):
    """Same models, two ways: the steady-state solver and the time-stepped simulation."""
    v = Vehicle(quad5, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(2.0)
    v.run(8.0)
    currents = []
    for _ in range(200):
        v.step(5)
        currents.append(v.state.battery_current)
    sim_current = float(np.mean(currents))
    battery = Battery(quad5.battery, soc=v.sim.battery.soc)
    battery.v_rc = v.sim.battery.v_rc
    _, op, _, total = _hover(quad5, RotorModel.from_config(quad5), battery)
    assert sim_current == pytest.approx(total, rel=0.05)
    assert op["thrust_n"] * 4 == pytest.approx(quad5.mass_kg * G, rel=1e-3)


def test_calculator_never_reports_sag_below_the_simulators_floor(quad5):
    for temp in (-20.0, -40.0):
        perf = analyze(quad5, temp)
        for w in perf.warnings:
            if "V/cell" in w:
                cell = float(w.split("(")[1].split(" V/cell")[0])
                assert cell >= CELL_FLOOR_V - 1e-6


# ---- ambient temperature and determinism -------------------------------------------------


def test_ambient_temperature_reaches_battery_and_air(quad5):
    v = Vehicle(quad5, ambient_c=-10.0)
    assert v.sim.battery.temp_c == -10.0 and v.state.battery_temp_c == -10.0
    assert v.sim.thermal.motor_c[0] == -10.0
    assert v.sim.rho == pytest.approx(air_density(-10.0))
    assert v.sim.rotors.kt == pytest.approx(
        RotorModel.from_config(quad5).kt * air_density(-10.0) / air_density(25.0)
    )
    from drone_sim.cli import build_parser

    args = build_parser().parse_args(["land", "quad5_pi5_hailo", "--temp", "-5"])
    assert args.temp == -5.0
    assert build_parser().parse_args(["info", "--temp", "3"]).temp == 3.0


def test_reset_repeats_a_fresh_run_exactly(quad5):
    from drone_sim.physics.wind import WindConfig

    def descend(sim):
        sim.data.qpos[2] = 30.0
        sim.data.qvel[2] = -sim._v_hover  # in the vortex ring: random buffeting
        import mujoco

        mujoco.mj_forward(sim.model, sim.data)
        for _ in range(500):
            sim.step(np.full(4, 0.3))
        return sim.data.qpos.copy()

    wind = WindConfig(speed_mps=5.0)
    fresh = descend(DroneSim(quad5, wind=wind, seed=3))
    sim = DroneSim(quad5, wind=wind, seed=3)
    descend(sim)
    sim.thermal.motor_dead[1] = True
    sim.thermal.motor_c[:] = 150.0
    sim.reset()
    assert sim.thermal.working.all() and (sim.thermal.motor_c == 25.0).all()
    np.testing.assert_array_equal(descend(sim), fresh)


# ---- aerodynamics in the simulator ---------------------------------------------------------


def _thrust_with_velocity(cfg, vz: float, vx: float = 0.0) -> tuple[float, float]:
    sim = DroneSim(cfg)
    sim.data.qpos[2] = 20.0  # far from the ground
    sim.omega[:] = 2000.0
    sim.data.qvel[:3] = [vx, 0.0, vz]
    import mujoco

    mujoco.mj_forward(sim.model, sim.data)
    sim.step(np.full(4, 0.4))
    return float(np.sum(sim.thrusts)), sim.vrs


def test_climbing_lowers_thrust_descending_raises_it(quad5):
    still, _ = _thrust_with_velocity(quad5, 0.0)
    climb, _ = _thrust_with_velocity(quad5, 8.0)
    sink, vrs = _thrust_with_velocity(quad5, -1.0)
    assert climb < 0.97 * still
    assert sink > still and vrs == 0.0


def test_vortex_ring_state_costs_thrust_unless_moving_sideways(quad5):
    sim = DroneSim(quad5)
    v_h = sim._v_hover
    assert 4.0 < v_h < 12.0  # a 5" quad: induced velocity in hover ~7 m/s
    still, _ = _thrust_with_velocity(quad5, 0.0)
    vrs_thrust, vrs = _thrust_with_velocity(quad5, -v_h)
    assert vrs > 0.9 and vrs_thrust < 0.85 * still
    _, vrs_fwd = _thrust_with_velocity(quad5, -v_h, vx=v_h)
    assert vrs_fwd == 0.0
    assert vortex_ring_severity(0.1 * v_h, 0.0, v_h) == 0.0  # a normal landing is safe
