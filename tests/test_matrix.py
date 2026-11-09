"""The hardware matrix: what each combination puts on the drone, and the statistics."""

from __future__ import annotations

import csv
import math

import pytest

from drone_sim.missions import matrix
from drone_sim.missions.matrix import BUILD_PREFIX, Cell, cell_config

LOCAL = BUILD_PREFIX + "local_a2212_3s"


def _grams(cfg) -> float:
    return cfg.mass_kg * 1000


def test_a_build_gets_a_down_camera_and_the_position_sensor_it_flies_with():
    bare = matrix._airframe(LOCAL)
    assert bare.landing_camera is None  # a build has no camera of its own
    gps = cell_config(Cell(LOCAL, "esp32", "aruco", "profile", "gps"))
    assert gps.landing_camera is not None and gps.landing_camera.tilt_deg == -90
    assert gps.landing_camera.fov_deg == matrix.CAMERAS["ov2640"].fov_deg
    assert gps.sensors.velocity_source == "gps"
    flow = cell_config(Cell(LOCAL, "esp32", "aruco", "ov2640", "flow"))
    assert flow.sensors.velocity_source == "flow" and flow.sensors.rangefinder_max_m >= 4
    # GPS module 10 g vs flow + ToF 2 g; the vision board (ESP32, 8 g) in both
    assert _grams(gps) - _grams(flow) == pytest.approx(10.0 - 2.0)
    board = matrix.CAMERAS["ov2640"].mass_g + 8.0 + 10.0
    assert _grams(gps) - _grams(bare) == pytest.approx(board)


def test_streaming_to_the_pc_needs_a_camera_board_on_a_build():
    """A build's ESP32 DevKit has no camera port: video to the PC goes through an
    ESP32-CAM, which weighs and draws as much as one."""
    ground = cell_config(Cell(LOCAL, "ground", "aruco", "ov2640", "gps"))
    assert ground.compute is None
    names = [c.name for c in ground.components]
    assert matrix.STREAMER.name in names
    onboard = cell_config(Cell(LOCAL, "esp32s3", "aruco", "ov2640", "gps"))
    assert matrix.STREAMER.name not in [c.name for c in onboard.components]
    assert onboard.compute is not None and onboard.compute.device == "esp32s3"


def test_a_sensor_the_profile_already_has_adds_nothing():
    mini = matrix._airframe("esp32_mini")
    assert mini.sensors.velocity_source == "flow"
    same = cell_config(Cell("esp32_mini", "ground", "aruco", "profile", "flow"))
    assert _grams(same) == pytest.approx(_grams(mini))
    wide = cell_config(Cell("esp32_mini", "ground", "aruco", "ov2640_wide"))
    assert wide.landing_camera.fov_deg == matrix.CAMERAS["ov2640_wide"].fov_deg
    assert _grams(wide) - _grams(mini) == pytest.approx(
        matrix.CAMERAS["ov2640_wide"].mass_g - mini.camera.mass_g
    )


def test_unknown_choices_are_refused():
    with pytest.raises(ValueError, match="camera"):
        cell_config(Cell("esp32_mini", camera="fisheye"))
    with pytest.raises(ValueError, match="position"):
        cell_config(Cell("esp32_mini", position="rtk"))
    with pytest.raises(ValueError, match="preset"):
        matrix.preset("everything")


def test_presets_cover_every_combination_once():
    micro, local = matrix.preset("micro"), matrix.preset("local")
    assert len(micro) == len(set(micro)) == 5 * 3 * 2 * 3
    assert len(local) == len(set(local)) == 5 * 3 * 2 * 2 * 3
    for c in {dataclasses_key(c) for c in micro + local}:
        cell_config(Cell(*c))  # every combination can be put together


def dataclasses_key(c: Cell) -> tuple:
    return (c.airframe, c.cv_on, "aruco", c.camera, c.position)


def test_wilson_interval():
    lo, hi = matrix.wilson(50, 50)
    assert lo == pytest.approx(0.9287, abs=1e-3) and hi == 1.0
    lo, hi = matrix.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = matrix.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


MINI = Cell("esp32_mini")


def _rows(errors_cm, n, cell=MINI):
    """CSV-like rows (all strings): landed with these misses, the rest crashed."""
    base = {k: str(v) for k, v in vars(cell).items()}
    rows = []
    for i in range(n):
        landed = i < len(errors_cm)
        rows.append(
            base
            | {
                "seed": str(i),
                "mass_g": "34.1",
                "thrust_to_weight": "2.08",
                "phase": "LANDED" if landed else "CRASHED",
                "landed": str(landed),
                "error_cm": str(errors_cm[i]) if landed else "",
                "flight_time_s": "20.0",
                "note": "",
            }
        )
    return rows


def test_a_run_that_did_not_land_is_a_miss_not_a_gap():
    (s,) = matrix.summarize(_rows([1, 2, 3, 4, 5, 6, 7, 8], n=10))
    assert s.n == 10 and s.landed == 8 and s.crashed == 2
    assert s.share(10) == pytest.approx(0.8)  # 8 of 10, not 8 of 8
    assert s.percentile(50) == 5
    assert math.isinf(s.percentile(90))  # the 9th of 10 did not land


def test_meeting_a_tolerance_needs_48_of_50():
    (ok,) = matrix.summarize(_rows([2.0] * 48 + [30.0] * 2, n=50))
    assert ok.meets(5)
    (no,) = matrix.summarize(_rows([2.0] * 47 + [30.0] * 3, n=50))
    assert not no.meets(5)
    (few,) = matrix.summarize(_rows([2.0] * 10, n=10))
    assert few.share(5) == 1.0 and not few.meets(5)  # 10 of 10 is not proof of 95 %


def test_run_writes_every_landing_and_resumes(tmp_path, monkeypatch):
    flown = []

    def fake_fly(cell, seed, max_time=150.0):
        flown.append((cell, seed))
        return vars(cell) | {
            "seed": seed,
            "mass_g": 34.1,
            "thrust_to_weight": 2.0,
            "phase": "LANDED",
            "landed": True,
            "error_cm": 4.0,
            "flight_time_s": 18.0,
            "note": "",
        }

    monkeypatch.setattr(matrix, "fly", fake_fly)
    out = tmp_path / "m.csv"
    cells = [Cell("esp32_mini"), Cell("esp32_mini", wind_mps=3.0)]
    matrix.run(cells, runs=3, seed0=7, jobs=1, out=out)
    assert len(flown) == 6
    flown.clear()
    rows = matrix.run(cells, runs=4, seed0=7, jobs=1, out=out)
    assert sorted(s for _, s in flown) == [10, 10]  # only the new seed of each cell
    with out.open(newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 8
    stats = {s.cell: s for s in matrix.summarize(rows)}
    assert stats[cells[1]].n == 4 and stats[cells[1]].share(5) == 1.0


def test_one_real_landing_of_a_build_with_a_wide_camera_on_flow():
    row = matrix.fly(Cell(LOCAL, "esp32s3", "aruco", "ov2640_wide", "flow"), seed=3)
    assert row["note"] == "" and row["phase"] == "LANDED", row
    assert float(row["error_cm"]) < 25
    assert row["frames"] > 0 and row["detections"] > 0


def test_sensor_what_ifs_change_only_what_they_name():
    nominal = cell_config(Cell("esp32_mini"))
    sun = cell_config(Cell("esp32_mini", sensors="tof_sun"))
    assert sun.sensors.rangefinder_max_m == 0.7
    assert sun.sensors.flow_noise_per_m == nominal.sensors.flow_noise_per_m
    plain = cell_config(Cell("esp32_mini", sensors="flow_plain_floor"))
    assert plain.sensors.flow_noise_per_m == 0.5
    assert plain.sensors.rangefinder_max_m == nominal.sensors.rangefinder_max_m
    # a drone without a rangefinder does not get one from a "shorter range" what-if
    gps = cell_config(Cell(LOCAL, "esp32", camera="ov2640", position="gps", sensors="tof_sun"))
    assert gps.sensors.rangefinder_max_m == 0.0
    with pytest.raises(ValueError, match="sensors"):
        cell_config(Cell("esp32_mini", sensors="lidar"))


def test_a_csv_from_an_older_version_is_not_appended_to(tmp_path):
    out = tmp_path / "old.csv"
    old = [f for f in matrix.FIELDS if f != "sensors"]
    out.write_text(",".join(old) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sensors"):
        matrix.run([MINI], runs=1, jobs=1, out=out)


def test_the_table_tells_sensor_variants_apart():
    rows = _rows([2.0] * 3, n=3) + _rows([2.0], n=3, cell=Cell("esp32_mini", sensors="tof_sun"))
    table = matrix.format_table(matrix.summarize(rows))
    body = table.splitlines()[2:]
    assert len(body) == 2 and len(set(body)) == 2
    assert "| nominal |" in body[0] and "| tof_sun |" in body[1]
    assert table.splitlines()[0].count("|") == body[0].count("|")


def test_a_build_must_name_its_vision_computer_and_position_sensor():
    with pytest.raises(ValueError, match="position"):
        cell_config(Cell(LOCAL, "esp32", camera="ov2640", position="profile"))
    with pytest.raises(ValueError, match="cv_on"):
        cell_config(Cell(LOCAL, "profile", camera="ov2640", position="gps"))


def test_counting_takes_only_the_asked_seeds_and_cells():
    rows = _rows([1.0] * 4, n=4) + _rows([1.0] * 3, n=3, cell=Cell("esp32_mini", wind_mps=3.0))
    for i, r in enumerate(rows):
        r["seed"] = str(1000 + i % 4)
    rows[1]["seed"] = "2000"  # another --seed in the same file
    picked = matrix.select(rows, [MINI], runs=4, seed0=1000)
    assert [r["seed"] for r in picked] == ["1000", "1002", "1003"]


def test_a_line_cut_off_by_a_kill_is_flown_again(tmp_path, monkeypatch):
    def fake_fly(cell, seed, max_time=150.0):
        return vars(cell) | {"seed": seed, "mass_g": 34.1, "thrust_to_weight": 2.0,
                             "phase": "LANDED", "landed": True, "error_cm": 4.0,
                             "note": ""}  # fmt: skip

    monkeypatch.setattr(matrix, "fly", fake_fly)
    out = tmp_path / "m.csv"
    matrix.run([MINI], runs=2, seed0=0, jobs=1, out=out)
    text = out.read_text(encoding="utf-8")
    out.write_text(text[: text.rstrip("\n").rfind("\n") + 12], encoding="utf-8")  # half a row
    rows = matrix.run([MINI], runs=2, seed0=0, jobs=1, out=out)
    with out.open(newline="", encoding="utf-8") as fh:
        on_disk = list(csv.DictReader(fh))
    assert sorted(r["seed"] for r in on_disk) == ["0", "1"]
    assert all(r["phase"] == "LANDED" for r in on_disk) and len(rows) == 2
