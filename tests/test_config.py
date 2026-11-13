import dataclasses

import pytest
import yaml

from drone_sim.config import (
    LAYOUTS,
    PROFILES_DIR,
    ConfigError,
    list_profiles,
    load_profile,
    parse_profile,
)


def test_shipped_profiles_exist():
    assert {"esp32_mini", "quad5_pi5_hailo", "quad450_jetson"} <= set(list_profiles())


def test_profile_loads_and_mass_adds_up(cfg):
    total_g = sum(m for _, m in cfg.mass_breakdown_g())
    assert cfg.mass_kg == pytest.approx(total_g / 1000)
    assert cfg.frame.layout in LAYOUTS  # quad_x, and hex_x for the heavy hexa
    assert len(cfg.frame.motor_positions()) == cfg.frame.motor_count
    assert cfg.camera.vertical_fov_deg < cfg.camera.fov_deg


def test_load_by_path(profile_name):
    path = PROFILES_DIR / f"{profile_name}.yaml"
    assert load_profile(path).name == load_profile(profile_name).name


def test_unknown_profile_lists_available():
    with pytest.raises(ConfigError, match="available"):
        load_profile("does_not_exist")


def _raw(name="quad5_pi5_hailo"):
    with (PROFILES_DIR / f"{name}.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_missing_section_is_reported():
    raw = _raw()
    del raw["motor"]
    with pytest.raises(ConfigError, match="motor"):
        parse_profile(raw)


def test_unknown_key_is_reported():
    raw = _raw()
    raw["battery"]["voltage"] = 12
    with pytest.raises(ConfigError, match="battery"):
        parse_profile(raw)


def test_bad_layout_is_rejected():
    raw = _raw()
    raw["frame"]["layout"] = "hexa_x"
    with pytest.raises(ConfigError, match="quad_x"):
        parse_profile(raw)


def test_negative_kv_is_rejected():
    raw = _raw()
    raw["motor"]["kv"] = -5
    with pytest.raises(ConfigError, match="kv"):
        parse_profile(raw)


@pytest.mark.parametrize(
    ("section", "values", "match"),
    [
        ("fc", {"land_speed_mps": 0.3}, "land_speed_mps"),  # touchdown would be missed
        ("link", {"loss": 0.8, "loss_burst": 3}, "loss"),  # unreachable with 3-frame bursts
        ("link", {"loss_burst": 0.5}, "loss_burst"),
        ("link", {"stall_rate": 1.5}, "stall_rate"),
    ],
)
def test_settings_the_models_cannot_honour_are_rejected(section, values, match):
    raw = _raw("esp32_mini")
    raw.setdefault(section, {}).update(values)
    with pytest.raises(ConfigError, match=match):
        parse_profile(raw)


def test_shipped_profiles_pass_validation():
    for name in list_profiles():
        load_profile(name)  # raises if a shipped profile breaks a rule


def test_measured_prop_coefficients_override_estimate(cfg):
    prop = dataclasses.replace(cfg.propeller, ct=0.123, cp=0.045)
    assert prop.thrust_coefficient == 0.123
    assert prop.power_coefficient == 0.045
