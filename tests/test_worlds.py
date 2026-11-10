"""Worlds for CV checks: mesh conversion, collision boxes, open floor, light, auto exposure."""

from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
import pytest

from drone_sim.config import load_profile
from drone_sim.physics.scene import build_mjcf, scene_assets
from drone_sim.sensors.camera import AE_TARGET, CameraSensor
from drone_sim.worlds import catalog, meshes


def test_merged_boxes_cover_exactly_the_occupied_cells():
    rng = np.random.default_rng(0)
    for _ in range(30):
        occ = rng.random(tuple(rng.integers(1, 7, 3))) > 0.4
        cover = np.zeros(occ.shape, int)
        for x0, y0, z0, x1, y1, z1 in meshes.merge_boxes(occ):
            cover[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1] += 1
        assert np.array_equal(cover, occ.astype(int))  # every cell once, nothing else


def test_a_flat_wall_becomes_one_box():
    occ = np.zeros((40, 1, 25), bool)
    occ[:, 0, :] = True
    assert len(meshes.merge_boxes(occ)) == 1


@pytest.mark.parametrize("seed", range(3))
def test_the_largest_open_rectangle_is_the_largest(seed):
    rng = np.random.default_rng(seed)
    for _ in range(60):
        free = rng.random(tuple(rng.integers(1, 8, 2))) > 0.25
        k = int(rng.integers(1, 3))
        best = 0
        rows, cols = free.shape
        for r0 in range(rows):
            for r1 in range(r0 + k - 1, rows):
                for c0 in range(cols):
                    for c1 in range(c0 + k - 1, cols):
                        if free[r0 : r1 + 1, c0 : c1 + 1].all():
                            best = max(best, (r1 - r0 + 1) * (c1 - c0 + 1))
        area, r0, r1, c0, c1 = meshes._largest_rectangle(free, k)
        assert area == best
        if area:
            assert free[r0 : r1 + 1, c0 : c1 + 1].all()
            assert r1 - r0 + 1 >= k and c1 - c0 + 1 >= k


def _room_boxes():
    """A 6 x 4 m room, walls 2.5 m, a doorway, a table in the west half; open outside."""
    w = 0.05
    boxes = [
        [0, 2, 1.25, 3, w, 1.25],  # north wall
        [0, -2, 1.25, 3, w, 1.25],
        [3, 0, 1.25, w, 2, 1.25],
        [-3, 1.25, 1.25, w, 0.75, 1.25],  # west wall with a 1 m doorway
        [-3, -1.25, 1.25, w, 0.75, 1.25],
        [-1.5, 0, 0.375, 0.6, 0.4, 0.375],  # table
    ]
    return boxes, [[-6, -5, 0], [6, 5, 2.5]]


def test_open_floor_is_inside_the_walls_and_clear_of_the_table():
    boxes, bounds = _room_boxes()
    areas = meshes.open_areas(boxes, bounds, indoor=True, margin=0.3)
    assert areas
    for x0, x1, y0, y1, ceiling in areas:
        assert -3 < x0 < x1 < 3 and -2 < y0 < y1 < 2  # not the garden, not through the door
        assert not (x0 < -0.9 and x1 > -2.1 and y0 < 0.4 and y1 > -0.4)  # not the table
        assert ceiling == 2.5
    big = areas[0]
    assert (big[1] - big[0]) * (big[3] - big[2]) > 4.0  # the east half of the room
    outside = meshes.open_areas(boxes, bounds, indoor=False, margin=0.3)
    assert max(a[1] for a in outside) > 3  # outdoors the garden counts


def _textured_scene(tmp_path):
    """A 4 x 4 m floor and a 2.5 m wall as one textured glTF, the way a download comes."""
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image

    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8))
    floor = trimesh.creation.box((4, 4, 0.02))
    floor.apply_translation((0, 0, -0.01))
    wall = trimesh.creation.box((4, 0.1, 2.5))
    wall.apply_translation((0, 1.95, 1.25))
    parts = []
    for m in (floor, wall):
        uv = m.vertices[:, :2] / 4 + 0.5
        m.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
        parts.append(m)
    path = tmp_path / "scene.glb"
    trimesh.Scene(parts).export(path)
    return path


def test_a_downloaded_scene_becomes_a_mujoco_world(tmp_path):
    path = _textured_scene(tmp_path)
    placed = [meshes.Placed("room", path, np.eye(4))]
    out = tmp_path / "mjcf"
    w = meshes.convert(placed, out, {"indoor": True, "lights": []}, log=lambda s: None)
    assert any(p["texture"] for p in w["pieces"])
    # The wall collides; the floor does not (the ground plane carries the drone there).
    boxes = np.array(w["boxes"])
    assert len(boxes) and (boxes[:, 2] - boxes[:, 5]).min() > meshes.FLOOR_SKIP_M - 1e-9
    top = boxes[:, 2] + boxes[:, 5]
    assert top.max() == pytest.approx(2.5, abs=meshes.PITCH_M)
    body, axml, assets = meshes.mjcf_parts(meshes.load(out), out)
    cfg = load_profile("esp32_mini")
    model = mujoco.MjModel.from_xml_string(
        build_mjcf(cfg, scenery=body, assets_xml=axml), scene_assets() | assets
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geomid = np.zeros(1, np.int32)
    # Looking north at 1 m height the ray hits the wall (its collision box) near y = 1.9.
    d = mujoco.mj_ray(model, data, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]),
                      None, 1, -1, geomid)  # fmt: skip
    assert d == pytest.approx(1.9, abs=meshes.PITCH_M + 0.01)


def test_unit_scale_reads_collada_units(tmp_path):
    p = tmp_path / "a.dae"
    p.write_text('<COLLADA><asset><unit meter="0.010000" name="centimeter"/></asset></COLLADA>')
    assert meshes.unit_scale(p) == pytest.approx(0.01)
    assert meshes.unit_scale(tmp_path / "b.glb") == 1.0


def test_an_archive_cannot_write_outside_its_folder(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("top/ok.txt", "fine")
        z.writestr("top/../../evil.txt", "no")
    with zipfile.ZipFile(buf) as z, pytest.raises(ValueError, match="unsafe"):
        catalog._safe_extract(z, tmp_path / "out", strip=1)
    assert not (tmp_path / "evil.txt").exists()


def _ae_sensor(**kw):
    cfg = SimpleNamespace(exposure_ms=8.0, max_exposure_ms=40.0, max_gain=16.0, **kw)
    return SimpleNamespace(cfg=cfg, _ae=None)


def test_auto_exposure_exposes_longer_then_raises_gain():
    s = _ae_sensor()
    dark = np.full((32, 32, 3), 10, np.uint8)
    img, exposure, gain = CameraSensor._auto_exposure(s, dark)
    assert exposure == 40.0  # all the exposure it has...
    assert gain == pytest.approx(min(16.0, AE_TARGET * 255 / 10 * 8 / 40), rel=0.02)
    assert img.mean() == pytest.approx(AE_TARGET * 255, rel=0.05)  # ...and it looks right
    s = _ae_sensor()
    bright = np.full((32, 32, 3), 230, np.uint8)
    img, exposure, gain = CameraSensor._auto_exposure(s, bright)
    assert exposure < 8.0 and gain == 1.0  # less blur in a bright scene
    s = _ae_sensor()
    black = np.zeros((32, 32, 3), np.uint8)
    img, exposure, gain = CameraSensor._auto_exposure(s, black)
    assert exposure == 40.0 and gain == 16.0  # out of range: it stays dark


def test_auto_exposure_settles_over_frames():
    s = _ae_sensor()
    CameraSensor._auto_exposure(s, np.full((8, 8, 3), 115, np.uint8))
    first = s._ae
    _, e1, _ = CameraSensor._auto_exposure(s, np.full((8, 8, 3), 28, np.uint8))  # lights off
    _, e2, _ = CameraSensor._auto_exposure(s, np.full((8, 8, 3), 28, np.uint8))
    assert first < s._ae and e1 < e2  # it catches up over a few frames, not at once


@pytest.fixture
def photo_world(tmp_path, monkeypatch):
    """The grass yard and the wooden room with a stand-in texture: no download."""
    monkeypatch.setattr(catalog, "DATA", tmp_path)
    tex = np.random.default_rng(1).integers(40, 200, (256, 256, 3), np.uint8)
    (tmp_path / "textures").mkdir()
    for name in ("grass", "wood"):
        _, png = cv2.imencode(".png", tex)
        catalog._texture_file(catalog.TEXTURES[name]).write_bytes(png.tobytes())
    return tmp_path


def test_a_place_is_lit_as_its_light_says(photo_world):
    noon = catalog.place("yard_grass", "noon").scene_parts()
    dusk = catalog.place("yard_grass", "dusk").scene_parts()
    assert noon.sun_diffuse > 4 * dusk.sun_diffuse and noon.ambient > 3 * dusk.ambient
    assert noon.headlight == 0.0  # no light from the camera
    night = catalog.place("room_wood", "night")
    assert night.scene_parts().scenery_xml.count("<light") == 1  # one lamp on
    assert catalog.place("room_wood", "evening").scene_parts().scenery_xml.count("<light") == 4
    assert night.with_camera(load_profile("esp32_mini")).landing_camera.auto_exposure


@pytest.mark.parametrize(
    "name, light, error",
    [("castle", None, "choose from"), ("yard_grass", "night", "outdoors"),
     ("house", "noon", "indoors")],
)  # fmt: skip
def test_a_wrong_world_or_light_is_named(photo_world, name, light, error):
    with pytest.raises(ValueError, match=error):
        catalog.place(name, light)


def test_a_world_not_downloaded_says_how_to_get_it(photo_world):
    with pytest.raises(FileNotFoundError, match="world fetch house"):
        catalog.place("house", "day")


def test_the_cv_check_scores_against_the_truth(photo_world):
    from drone_sim.worlds import cvcheck

    s = cvcheck.check("yard_grass", "overcast", frames=12, seed=0)
    found, seen = s.counts(1)
    assert seen > 0 and found >= 0.7 * seen  # an even light, a big marker
    assert s.false == 0
    assert np.median(s.errors_cm) < 3.0
    rows = cvcheck.table([s])
    assert rows[0]["big_in_view"] == seen and "yard_grass" in cvcheck.format_table(rows)


def test_a_docking_flight_runs_in_a_world(photo_world):
    from drone_sim.missions import docking

    case = docking.Case("w", world="yard_grass", light="overcast", airframe="esp32_mini")
    docking.check_case(case)
    row = docking.fly_case(case, 1)
    assert row["phase"] != "ERROR", row["reason"]


@pytest.mark.parametrize(
    "argv",
    [
        ["world", "check", "castle"],
        ["dock", "--light", "night"],  # a light without a world
        ["dock", "--world", "castle"],
        ["fly", "--world", "castle"],
        ["fly", "--light", "noon"],
        ["world", "check", "room_wood", "--lights", "noon"],  # not one of its lights
        ["world", "check", "room_wood", "--patches", "0"],
    ],
)
def test_world_typos_are_errors(argv, photo_world):
    from drone_sim.cli import main

    assert main(argv) == 2
