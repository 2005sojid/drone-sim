"""Frames with any number of fixed rotors: quad +, hexa, octo and custom layouts."""

import dataclasses

import numpy as np
import pytest

from drone_sim.calc import analyze
from drone_sim.config import ConfigError, FrameConfig, MotorPosition, load_profile, parse_profile
from drone_sim.fc.controller import Sticks
from drone_sim.fc.mixer import Mixer, UncontrollableLayoutError
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.propulsion import RotorModel
from drone_sim.vehicle import Vehicle


def _with_frame(cfg, **frame):
    return dataclasses.replace(cfg, frame=dataclasses.replace(cfg.frame, **frame))


def _custom(cfg, motors):
    return _with_frame(
        cfg,
        layout="custom",
        motor_spacing_mm=None,
        motors=tuple(MotorPosition(x, y, s) for x, y, s in motors),
    )


@pytest.fixture(scope="module")
def quad5():
    return load_profile("quad5_pi5_hailo")


def test_quad_x_keeps_the_px4_order(quad5):
    af = Airframe.from_config(quad5)
    arm = quad5.frame.arm_length
    np.testing.assert_allclose(
        af.motor_xy, arm * np.sqrt(0.5) * np.array([[1, -1], [-1, 1], [1, 1], [-1, -1]])
    )
    np.testing.assert_array_equal(af.spin_dirs, [1, 1, -1, -1])


@pytest.mark.parametrize("layout,n", [("quad_plus", 4), ("hex_x", 6), ("octo_plus", 8)])
def test_symmetric_layouts_are_balanced(quad5, layout, n):
    cfg = _with_frame(quad5, layout=layout)
    af = Airframe.from_config(cfg)
    assert af.motor_count == cfg.motor_count == n
    assert af.spin_dirs.sum() == 0  # as many CW as CCW: no yaw at equal thrust
    np.testing.assert_allclose(af.motor_xy.sum(axis=0), 0, atol=1e-12)
    rot = RotorModel.from_config(cfg)
    np.testing.assert_allclose(Mixer(af, rot, 0.05).share, 1 / n)
    # Neighbouring motors spin in opposite directions.
    assert np.all(af.spin_dirs * np.roll(af.spin_dirs, 1) < 0)


@pytest.mark.parametrize("layout", ["quad_plus", "hex_x", "octo_x"])
def test_other_layouts_take_off_hold_and_fly_forward(quad5, layout):
    cfg = _with_frame(quad5, layout=layout)
    v = Vehicle(cfg, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(2.0)
    v.run(6)
    st = v.state
    assert not st.crashed and st.altitude == pytest.approx(2.0, abs=0.1)
    assert np.degrees(np.abs(st.euler[:2])).max() < 1.0
    x0 = st.position[0]
    v.set_sticks(Sticks(pitch=0.5, throttle=0.5))
    v.run(1.5)
    assert v.state.position[0] - x0 > 0.5
    yaw0 = v.state.euler[2]
    v.set_sticks(Sticks(yaw=0.5, throttle=0.5))
    v.run(1.0)
    assert v.state.euler[2] < yaw0 - 0.5  # yaw right = clockwise = negative yaw (FLU)


def test_hexa_carries_the_same_weight_on_less_throttle(quad5):
    quad, hexa = analyze(quad5), analyze(_with_frame(quad5, layout="hex_x"))
    # Two more motors carry their own weight and draw more from the pack (more sag), so the
    # total thrust grows a bit less than 6 / 4.
    ratio = hexa.thrust_to_weight * hexa.mass_kg / (quad.thrust_to_weight * quad.mass_kg)
    assert 1.2 < ratio < 1.5
    assert hexa.hover_throttle < quad.hover_throttle


def test_custom_h_frame_flies(quad5):
    # A stretched "H": arms 150 mm forward / back and 90 mm to the side.
    cfg = _custom(
        quad5,
        [(150, -90, "ccw"), (-150, 90, "ccw"), (150, 90, "cw"), (-150, -90, "cw")],
    )
    v = Vehicle(cfg, sensors="ideal")
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(2.0)
    v.run(6)
    assert not v.state.crashed and v.state.altitude == pytest.approx(2.0, abs=0.1)


def test_layouts_that_cannot_fly_are_rejected(quad5):
    rot = RotorModel.from_config(quad5)
    same_spin = _custom(
        quad5, [(100, -100, "ccw"), (-100, 100, "ccw"), (100, 100, "ccw"), (-100, -100, "ccw")]
    )
    with pytest.raises(UncontrollableLayoutError, match="yaw"):
        Mixer(Airframe.from_config(same_spin), rot, 0.05)
    in_a_line = _custom(quad5, [(100, 0, "ccw"), (-100, 0, "cw"), (50, 0, "cw"), (-50, 0, "ccw")])
    with pytest.raises(UncontrollableLayoutError):
        Mixer(Airframe.from_config(in_a_line), rot, 0.05)
    # All motors ahead of the centre of mass: hover would need negative thrust at the back.
    lopsided = _custom(
        quad5, [(200, -100, "ccw"), (100, 100, "ccw"), (200, 100, "cw"), (100, -100, "cw")]
    )
    with pytest.raises(UncontrollableLayoutError, match="negative"):
        Mixer(Airframe.from_config(lopsided), rot, 0.05)


def test_frame_parsing_errors():
    base = {"body_size_mm": [50, 50, 20], "leg_height_mm": 10, "mass_g": 50}
    raw = {"layout": "custom", "motors": [{"x_mm": 100, "y_mm": 0, "spin": "cw"}] * 3, **base}
    with pytest.raises(ConfigError, match="servo"):
        _parse(raw)
    raw = {"layout": "hex_x", **base}
    with pytest.raises(ConfigError, match="motor_spacing_mm"):
        _parse(raw)
    raw = {"layout": "tri", "motor_spacing_mm": 200, **base}
    with pytest.raises(ConfigError, match="hex_x"):
        _parse(raw)
    raw = {"layout": "custom", "motors": [{"x_mm": 1, "y_mm": 1, "spin": "left"}] * 4, **base}
    with pytest.raises(ConfigError, match="spin"):
        _parse(raw)


def _parse(frame_raw):
    import yaml

    from drone_sim.config import PROFILES_DIR

    with (PROFILES_DIR / "quad5_pi5_hailo.yaml").open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["frame"] = frame_raw
    return parse_profile(raw)


def test_frame_config_custom_arm_length():
    f = FrameConfig(
        layout="custom",
        body_size_mm=(50, 50, 20),
        leg_height_mm=10,
        mass_g=50,
        motors=(MotorPosition(300, 400, "cw"), MotorPosition(-30, -40, "ccw")),
    )
    assert f.arm_length == pytest.approx(0.5)
    assert f.motor_count == 2
