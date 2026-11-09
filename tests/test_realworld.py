"""Real places in the simulator: a floor from a photo, a room from YAML."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from drone_sim import realworld as rw
from drone_sim.physics.room import load_room, mirrored_tile, room_scene, surface_png

PPM = 512.0  # the synthetic floor: 2 m at 1024 px


def _floor_with_marker(size_m: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    floor = cv2.imdecode(np.frombuffer(surface_png("laminate", 3), np.uint8), cv2.IMREAD_COLOR)
    d = cv2.aruco.getPredefinedDictionary(rw.PHOTO_DICT)
    mk = cv2.aruco.generateImageMarker(d, rw.PHOTO_MARKER_ID, 600)
    mk = cv2.copyMakeBorder(mk, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    side = round(size_m * 8 / 6 * PPM)
    mk = cv2.resize(mk, (side, side), interpolation=cv2.INTER_AREA)
    c0 = 512 - side // 2
    scene = floor.copy()
    scene[c0 : c0 + side, c0 : c0 + side] = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)
    return floor, scene


def _photo(scene: np.ndarray) -> np.ndarray:
    """The floor photographed at a slant, rotated, from one side."""
    src = np.float32([[0, 0], [1024, 0], [1024, 1024], [0, 1024]])
    dst = np.float32([[180, 90], [880, 140], [1000, 900], [60, 820]])
    return cv2.warpPerspective(scene, cv2.getPerspectiveTransform(src, dst), (1100, 1000))


def test_a_slanted_photo_becomes_the_floor_seen_from_above_at_its_true_scale():
    floor, scene = _floor_with_marker()
    tile, covered = rw.rectify_floor(_photo(scene), 0.15, tile_m=1.0, px=512)
    assert covered == pytest.approx(1.0, abs=0.01)

    def g(im):
        return cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float), (0, 0), 3)

    a, b = g(tile), g(floor)
    keep = np.ones((512, 512), bool)
    keep[200:312, 200:312] = False  # the painted-out marker

    def corr(dx):
        return np.corrcoef(a[keep], b[256:768, 256 + dx : 768 + dx][keep])[0, 1]

    assert corr(0) > 0.95
    assert corr(0) > corr(5) > corr(10)  # 1 and 2 cm off: worse, so it is aligned
    # a wrong marker size scales the floor wrongly: it no longer matches
    wrong, _ = rw.rectify_floor(_photo(scene), 0.17, tile_m=1.0, px=512)
    assert np.corrcoef(g(wrong)[keep], b[256:768, 256:768][keep])[0, 1] < 0.8


def test_the_marker_is_painted_out_so_no_detector_finds_it():
    _, scene = _floor_with_marker()
    tile, _ = rw.rectify_floor(_photo(scene), 0.15)
    with pytest.raises(ValueError, match="no ArUco"):
        rw.find_marker(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY))


def test_the_printed_marker_has_the_size_asked_for():
    sheet = rw.marker_sheet(0.15, dpi=300)
    corners = rw.find_marker(sheet)
    edge_px = np.linalg.norm(corners[1] - corners[0])
    assert edge_px / 300 * 0.0254 == pytest.approx(0.15, rel=0.01)


def test_a_room_from_yaml(tmp_path):
    cv2.imwrite(str(tmp_path / "floor.png"), np.full((64, 64, 3), 120, np.uint8))
    (tmp_path / "room.yaml").write_text(
        "width_m: 3.6\ndepth_m: 3.0\nheight_m: 2.6\nsurface: carpet\n"
        "floor_photo: floor.png\nfloor_tile_m: 0.8\n"
        "furniture:\n  - {name: sofa, x: 0.0, y: -1.1, w: 2.0, d: 0.8, h: 0.8}\n"
        "open_area: [-1.3, 0.9, -0.4, 1.2]\n",
        encoding="utf-8",
    )
    room = load_room(tmp_path / "room.yaml")
    assert room.bounds == (-1.3, 0.9, -0.4, 1.2)
    assert room.furniture_boxes == (("sofa", 0.0, -1.1, 2.0, 0.8, 0.8),)
    parts = room_scene(room)
    assert "floor_photo.png" in parts.assets
    assert parts.ground_repeat == pytest.approx(1 / 1.6)  # the tile mirrored to 2 x 2
    assert 'name="furniture0"' in parts.scenery_xml and "furniture1" not in parts.scenery_xml


@pytest.mark.parametrize(
    "text, error",
    [
        ("width_m: 3\nsurface: carpet\ncolour: red\n", "unknown keys"),
        ("width_m: 3\ndepth_m: 3\nopen_area: [-2, 1, -1, 1]\n", "not inside"),
        ("width_m: 3\nfurniture:\n  - {x: 0, y: 0}\n", "needs x, y, w, d, h"),
        ("width_m: 3\nfloor_photo: nowhere.png\n", "not found"),
        ("width_m: '4'\n", "should be a number"),
        ("furniture: 3\n", "should be a list"),
        ("furniture:\n  sofa: {x: 0, y: 0, w: 1, d: 1, h: 1}\n", "should be a list"),
        ("furniture_boxes: []\n", "unknown keys"),
        ("open_area: [-1, 1, 0]\n", r"\[x0, x1, y0, y1\]"),
        ("- 1\n- 2\n", "expected keys"),
        (
            "furniture:\n  - {name: sofa, x: 0, y: 0, w: 1, d: 1, h: 0.8}\n"
            "open_area: [-1, 1, -1, 1]\n",
            "open_area overlaps sofa",
        ),
        # no open_area: the open floor is 0.7 m in from the walls, a table in the middle
        (
            "width_m: 4\ndepth_m: 4\n"
            "furniture:\n  - {name: table, x: 0, y: 0, w: 1.2, d: 0.8, h: 0.75}\n",
            "open floor .* overlaps table",
        ),
        ("width_m: -4\n", "must be positive"),
        ("floor_tile_m: 0\n", "must be positive"),
        (
            "width_m: 4\nfurniture:\n  - {name: bed, x: 1.8, y: 0, w: 1, d: 2, h: 0.5}\n",
            "outside the room",
        ),
        ("width_m: 4\ndepth_m: 4\nopen_area: [-0.4, 0.4, -1, 1]\n", "at least 1 m"),
    ],
)
def test_a_bad_room_file_says_what_is_wrong(tmp_path, text, error):
    (tmp_path / "room.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_room(tmp_path / "room.yaml")


def test_the_mirrored_tile_has_no_seams():
    img = np.random.default_rng(0).integers(0, 255, (32, 48, 3), dtype=np.uint8)
    _, png = cv2.imencode(".png", img)
    out = cv2.imdecode(np.frombuffer(mirrored_tile(png.tobytes()), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape == (64, 96, 3)
    # repeating it: the right edge meets the left edge with the same pixels, top and bottom too
    assert np.array_equal(out[:, -1], out[:, 0]) and np.array_equal(out[-1], out[0])


def test_floor_photo_reads_and_writes_paths_with_cyrillic(tmp_path):
    """OpenCV's imread / imwrite fail on non-ASCII paths on Windows (imwrite even says it
    succeeded); a Russian user's folders are often named in Cyrillic."""
    from drone_sim.cli import main

    folder = tmp_path / "мой пол"
    folder.mkdir()
    _, scene = _floor_with_marker()
    _, jpg = cv2.imencode(".jpg", _photo(scene))
    (folder / "фото.jpg").write_bytes(jpg.tobytes())
    out = folder / "плитка.png"
    code = main(["floor-photo", str(folder / "фото.jpg"), "--marker-size", "0.15",
                 "--size", "1.0", "--px", "256", "--out", str(out)])  # fmt: skip
    assert code == 0 and out.is_file()
    tile = cv2.imdecode(np.frombuffer(out.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert tile.shape == (256, 256, 3)


@pytest.mark.parametrize(
    "argv",
    [
        ["dock", "--dock", "stripes"],
        ["dock", "--surface", "lamiante"],
        ["dock", "--sweep", "--cases", "no such setup"],
        ["dock", "--surface", "grass", "--sun", "bogus"],
        ["dock", "--cases", "carpet"],  # without --sweep
        ["floor-photo", "nowhere.jpg"],
    ],
)
def test_a_typo_in_dock_is_an_error_not_a_missed_landing(argv, capsys):
    from drone_sim.cli import main

    assert main(argv) == 2
    assert "not charging" not in capsys.readouterr().out


def test_an_empty_photo_is_an_error_not_a_crash(tmp_path):
    from drone_sim.cli import main

    (tmp_path / "empty.jpg").write_bytes(b"")
    assert main(["floor-photo", str(tmp_path / "empty.jpg"), "--out", str(tmp_path / "o.png")]) == 2


def test_a_sweep_with_flights_that_could_not_start_fails(monkeypatch, tmp_path):
    from drone_sim.cli import main
    from drone_sim.missions import docking

    def broken(cases, runs, seed0, jobs, on_row):
        return [{"case": c.label, "seed": 0, "phase": "ERROR", "charging": False,
                 "reason": "KeyError: 'x'"} for c in cases]  # fmt: skip

    monkeypatch.setattr(docking, "sweep", broken)
    argv = ["dock", "--sweep", "--cases", "carpet", "--runs", "1", "--out", str(tmp_path / "s.csv")]
    assert main(argv) == 1
