"""Helipad vision: labels, classical detectors, the timing model, geometry, wiring."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from drone_sim.companion import devices as dv
from drone_sim.config import ComputeConfig, ConfigError, load_profile
from drone_sim.perception.classic import EdgeDetector, PadDetection, ThresholdDetector
from drone_sim.perception.dataset import Box, Pad, SceneRenderer, SceneSpec, project_pad
from drone_sim.perception.evaluate import score_frame
from drone_sim.perception.target import ARUCO, DETECTORS, HELIPAD, Seeker, pad_offset
from drone_sim.physics.scene import distractor_geoms, helipad_geoms
from drone_sim.sensors.camera import Frame

GRASS = 'builtin="checker" rgb1="0.42 0.55 0.33" rgb2="0.36 0.49 0.29" mark="edge" markrgb="0.36 0.49 0.29"'  # noqa: E501


def _scene(geoms: list[str], pads: list[Pad]) -> SceneSpec:
    return SceneSpec("grass", GRASS, 0.5, (0.15, 0.1, -1.0), 0.55, 0.35, pads, "\n".join(geoms))


@pytest.fixture(scope="module")
def mini():
    return load_profile("esp32_mini")


def _render(cfg, scene, pos, rpy=(0.0, 0.0, 0.3), cam_changes=None):
    cam = cfg.landing_camera
    if cam_changes:
        cam = dataclasses.replace(cam, **cam_changes)
    r = SceneRenderer(cfg, scene, cam, seed=1)
    try:
        return r.render(np.array(pos, float), rpy)
    finally:
        r.close()


PAD = Pad(0.0, 0.0, 20.0, 0.6)
PAD_SCENE = _scene(helipad_geoms(PAD.x, PAD.y, PAD.yaw_deg, PAD.radius), [PAD])


# --- labels ------------------------------------------------------------------------------


def test_label_from_straight_above_is_the_pinhole_size():
    """Camera looking straight down from h: the rim is a circle of f * r / h pixels."""
    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    r_wc = np.diag([1.0, -1.0, -1.0])  # camera z down, x east
    box = project_pad(PAD, r_wc, np.array([0.0, 0.0, 3.0]), k, np.zeros(5), (320, 240))
    from drone_sim.physics.scene import HELIPAD_TOP_M

    depth = 3.0 - HELIPAD_TOP_M
    assert box.cx == pytest.approx(160) and box.cy == pytest.approx(120)
    assert box.radius_px == pytest.approx(300 * 0.6 / depth, rel=1e-6)
    assert box.visible == pytest.approx(1.0)
    assert box.distance_m == pytest.approx(depth)
    assert box.radius_m == 0.6
    # Behind the camera: no label.
    assert project_pad(PAD, r_wc, np.array([0.0, 0.0, -1.0]), k, np.zeros(5), (320, 240)) is None


@pytest.mark.parametrize("k1", [None, -0.25])
def test_label_matches_the_rendered_pad(mini, k1):
    """The label (projected rim) is where the white disc is in the rendered image, with the
    profile's lens or a strongly distorting one, in an off-centre, tilted view."""
    changes = None if k1 is None else {"distortion_k1": k1}
    s = _render(mini, PAD_SCENE, (0.9, -0.5, 3.0), rpy=(0.12, -0.08, 0.7), cam_changes=changes)
    (b,) = s.boxes
    gray = s.image.astype(float).mean(axis=2)
    white = (gray > np.median(gray) + 60).astype(np.uint8)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(white)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # the pad (the H is inside it)
    x, y, w, h = stats[big, :4]
    # The rendered white disc's box is the label's box, to about a pixel (blur, noise).
    np.testing.assert_allclose([x, y, x + w - 1, y + h - 1], [b.x0, b.y0, b.x1, b.y1], atol=2.0)
    # And the labelled centre is the disc's middle: the H's crossing is dark there.
    assert gray[round(b.cy), round(b.cx)] < np.median(gray[lab == big]) - 60


def test_label_box_is_around_the_visible_part():
    """A pad seen only at the frame's corner: the box spans the visible piece of the disc,
    not the whole pad's box clipped to the frame (which would be twice as wide here)."""
    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    r_wc = np.diag([1.0, -1.0, -1.0])  # straight down, image x = east, image y = south
    from drone_sim.physics.scene import HELIPAD_TOP_M

    depth = 3.0 - HELIPAD_TOP_M
    r_px = 300 * 0.6 / depth
    # Put the pad centre at pixel (-0.6 r, -0.6 r): only a corner of it is in the frame.
    ex, ey = (-0.6 * r_px - 160) * depth / 300, (-0.6 * r_px - 120) * depth / 300
    box = project_pad(PAD, r_wc, np.array([-ex, ey, 3.0]), k, np.zeros(5), (320, 240))
    assert (box.cx, box.cy) == pytest.approx((-0.6 * r_px, -0.6 * r_px), abs=1e-6)
    # The disc crosses the frame's top edge at x = cx + sqrt(r^2 - cy^2) = 0.2 r.
    assert (box.x0, box.y0) == (0.0, 0.0)
    assert box.x1 == pytest.approx(0.2 * r_px, rel=0.02)
    assert box.y1 == pytest.approx(0.2 * r_px, rel=0.02)
    # Visible: the share of the disc's area in the frame (a small corner piece).
    corner = (math.pi / 4 - 0.6 * 0.8 - math.asin(0.6) + 0.36) / math.pi  # exact share
    assert box.visible == pytest.approx(corner, rel=0.2)  # 48 rim points, a tiny piece


def test_a_pad_seen_close_through_a_strong_lens_keeps_its_label():
    """Part of the rim lies beyond where the lens model is valid (far outside the frame):
    the pad is still labelled, as partly visible (not one a detector must find)."""
    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    r_wc = np.diag([1.0, -1.0, -1.0])
    dist = np.array([-0.25, 0, 0, 0, 0])
    # 0.4 m above the pad, 0.3 m to its side: the far rim is ~2.3 focal lengths out.
    box = project_pad(PAD, r_wc, np.array([-0.3, 0.0, 0.4]), k, dist, (320, 240))
    assert box is not None
    assert box.visible <= 0.5
    assert box.x0 == 0.0 or box.x1 == 319.0  # it runs out of the frame


# --- classical detectors -----------------------------------------------------------------


@pytest.mark.parametrize("det_cls", [ThresholdDetector, EdgeDetector])
@pytest.mark.parametrize("height", [2.0, 5.0])
def test_classical_detectors_find_the_pad(mini, det_cls, height):
    s = _render(mini, PAD_SCENE, (0.3, 0.2, height))
    (b,) = s.boxes
    det = det_cls().best(s.image)
    assert det is not None
    assert math.hypot(det.cx - b.cx, det.cy - b.cy) < 0.15 * b.radius_px
    assert det.radius_px == pytest.approx(b.radius_px, rel=0.2)


@pytest.mark.parametrize("det_cls", [ThresholdDetector, EdgeDetector])
def test_classical_detectors_ignore_look_alikes(mini, det_cls):
    """A white disc, a white square, a ring, a letter, stripes: none of them is a helipad."""
    geoms = []
    spots = {"disc": (-1.5, 1.2), "square": (1.5, 1.2), "ring": (-1.5, -1.2),
             "letter": (1.5, -1.2), "stripes": (0.0, 0.0)}  # fmt: skip
    for kind, (x, y) in spots.items():
        geoms += distractor_geoms(kind, x, y, 15.0, 1.0)
    scene = _scene(geoms, [])
    for pos in [(0.0, 0.0, 4.5), (-1.5, 1.2, 2.0), (1.5, -1.2, 2.0), (-1.5, -1.2, 2.0)]:
        s = _render(mini, scene, pos)
        assert det_cls().detect(s.image) == [], pos


def test_classical_cost_is_the_operations_actually_run(mini):
    s = _render(mini, PAD_SCENE, (0.3, 0.2, 3.0))
    det = EdgeDetector()
    det.detect(s.image)
    names = [op for op, _ in det.ops]
    # Every full-image step the detector runs is priced.
    assert {"gray", "blur5", "sobel", "percentile", "canny", "contours"} <= set(names)
    esp = dv.DEVICES["esp32"]
    n = s.image.shape[0] * s.image.shape[1]
    floor = sum(dv.ESP32_MS_PER_PX[o] for o in ("gray", "blur5", "sobel", "canny", "contours"))
    assert det.cost_ms(esp) >= floor * n
    # Same operations on a faster board: proportionally faster.
    assert det.cost_ms(dv.DEVICES["esp32s3"]) == pytest.approx(det.cost_ms(esp) / 1.8)


# --- timing / memory model ---------------------------------------------------------------


def test_device_speeds_reproduce_their_sources():
    s3, p4, esp = (dv.DEVICES[k] for k in ("esp32s3", "esp32p4", "esp32"))
    # ESP-DL espdet_pico 0.17 GFLOPs: 126.2 ms (S3), 51.4 ms (P4).
    assert s3.ms_per_gflop("pico") * 0.17 == pytest.approx(126.2, rel=0.01)
    assert p4.ms_per_gflop("pico") * 0.17 == pytest.approx(51.4, rel=0.01)
    # ESP-DL yolo11n 320 (1.63 GFLOPs): ~991 ms (S3), ~322 ms (P4) incl. post-processing.
    assert s3.ms_per_gflop("yolo11n") * 1.63 == pytest.approx(991, rel=0.01)
    assert p4.ms_per_gflop("yolo11n") * 1.63 == pytest.approx(322, rel=0.01)
    # esp32-opencv: threshold 11 ms at QVGA, linear in pixels (2.5 ms at QQVGA, 42 at VGA).
    assert esp.classical_ms([("threshold", 160 * 120)]) == pytest.approx(2.75)
    assert esp.classical_ms([("threshold", 640 * 480)]) == pytest.approx(44.0)
    assert s3.classical_factor == pytest.approx(1 / 1.8)
    assert p4.classical_factor == pytest.approx(1 / 1.8 / 2.25)


def test_profile_computers_come_from_their_benchmarks():
    cfg = load_profile("quad5_pi5_hailo")
    dev = dv.device_from_compute(cfg.compute, True)
    b = cfg.compute.benchmarks
    assert dev.aruco_vga_ms == pytest.approx(b["aruco_vga_ms"])
    # The benchmark is the whole frame: the fixed part plus the part that scales.
    per_frame = dev.dl_overhead_ms + dev.ms_per_gflop("yolo11n") * dv.YOLO11N_640_GFLOPS
    assert per_frame == pytest.approx(b["yolo11n_640_ms"])
    # Hailo on a Pi 5: ~11 ms a frame whatever the network (yolov8n measured 16 ms against
    # the zoo's 5): a tiny network is not 30 * its share of the GFLOPs.
    assert dev.dl_overhead_ms == pytest.approx(11.0)
    assert dev.dl_overhead_ms + dev.ms_per_gflop("pico") * 0.3 > 11.0


@pytest.mark.parametrize("fixed, yolo", [(30.0, 30.0), (40.0, 30.0), (5.0, None)])
def test_a_fixed_part_must_be_part_of_the_benchmark(fixed, yolo):
    from drone_sim.config import ConfigError, _check_compute

    cfg = load_profile("quad5_pi5_hailo")
    b = {k: x for k, x in cfg.compute.benchmarks.items() if k != "yolo11n_640_ms"}
    b["dl_fixed_ms"] = fixed
    if yolo is not None:
        b["yolo11n_640_ms"] = yolo
    with pytest.raises(ConfigError, match="dl_fixed_ms"):
        _check_compute(dataclasses.replace(cfg.compute, benchmarks=b), "test")
    ok = dict(b, dl_fixed_ms=11.0, yolo11n_640_ms=30.0)
    _check_compute(dataclasses.replace(cfg.compute, benchmarks=ok), "test")


def test_the_classic_esp32_runs_tflm_at_its_measured_rate():
    """TFLM person detection (0.0153 GFLOPs) takes 380 ms on a classic ESP32: the rate is
    that, not 7x the S3's ESP-DL (which mixed two frameworks: 4.8x too fast)."""
    dev = dv.DEVICES["esp32"]
    assert dev.ms_per_gflop("pico") * 0.0153 == pytest.approx(380.0, rel=0.01)


def test_memory_fit():
    yolo11n = (2_600_000, 192 * 256, 0.25)
    assert dv.fits(dv.DEVICES["esp32s3"], *yolo11n).fits
    no_dl = dataclasses.replace(dv.DEVICES["esp32s3"], dl_framework=None, dl_ms_per_gflop={})
    assert not dv.fits(no_dl, *yolo11n).fits
    tiny = dataclasses.replace(dv.DEVICES["esp32"], ram_mb=1.0)
    fit = dv.fits(tiny, *yolo11n)
    assert not fit.fits and fit.need_mb > 1.0
    # ESP-DL's figure: yolo11n at 640 x 640 needs ~6 MB of activations.
    assert dv.model_memory_mb(0, 640 * 640, 0.25) == pytest.approx(6.0)


def test_vision_board_moves_onto_the_drone(mini):
    s3 = dv.with_cv_on(mini, "esp32s3")
    assert s3.compute.device == "esp32s3"
    assert dv.device_from_compute(s3.compute, True) is dv.DEVICES["esp32s3"]
    quad5 = load_profile("quad5_pi5_hailo")
    assert quad5.cv_onboard
    ground = dv.with_cv_on(quad5, "ground")
    assert ground.compute is None and not ground.cv_onboard
    assert dv.with_cv_on(mini, "profile") is mini
    with pytest.raises(ValueError):
        dv.with_cv_on(mini, "esp8266")


# --- geometry ----------------------------------------------------------------------------


def _frame(k, attitude, altitude, cam_to_body, image_hw=(240, 320), dist=None):
    return Frame(
        image=np.zeros((*image_hw, 3), np.uint8),
        t_capture=0.0,
        seq=0,
        K=k,
        dist=np.zeros(5) if dist is None else dist,
        cam_to_body=cam_to_body,
        cam_pos_body=np.zeros(3),
        attitude=attitude,
        position=np.zeros(3),
        altitude=altitude,
    )


def _rot(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


@pytest.mark.parametrize("k1", [0.0, -0.2])
@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("tilt", [0.0, 0.15])
def test_pad_offset_points_at_the_pad(whole, tilt, k1):
    """A pad 1 m east and 0.5 m north, camera 3 m above it: the offset comes back, both from
    the pad's size (whole in view) and from the height (cut off)."""
    from drone_sim.physics.scene import HELIPAD_TOP_M

    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    down = np.diag([1.0, -1.0, -1.0])  # OpenCV camera -> body FLU, looking down
    att = _rot(2, 0.4) @ _rot(1, -tilt / 2) @ _rot(0, tilt)
    cam_h = 3.0
    truth = np.array([1.0, 0.5, -cam_h])
    p_c = (att @ down).T @ truth
    dist = np.array([k1, 0, 0, 0, 0])
    uv, _ = cv2.projectPoints(p_c.reshape(1, 3), np.zeros(3), np.zeros(3), k, dist)
    u, v = uv.reshape(2)  # through the lens: pad_offset must undo the distortion
    r_px = k[0, 0] * 0.6 / p_c[2]
    det = PadDetection(u, v, r_px, (0, 0, 1, 1), 1.0, whole)
    body_above_gear = 0.04
    frame = _frame(k, att, cam_h - body_above_gear + HELIPAD_TOP_M, down, dist=dist)
    offset, height = pad_offset(frame, det, 0.6, body_above_gear)
    np.testing.assert_allclose(offset, truth, atol=1e-6 if not whole else 0.05)
    assert height == pytest.approx(cam_h, abs=0.05)


# --- scoring -----------------------------------------------------------------------------


def _box(cx, cy, r, visible=1.0):
    return Box(cx - r, cy - r, cx + r, cy + r, cx, cy, visible, 3.0, r)


def test_scoring_matches_counts_and_ignores():
    det = lambda x, y: PadDetection(x, y, 10, (0, 0, 1, 1), 1.0, True)  # noqa: E731
    s = score_frame([det(103, 100), det(300, 50)], [_box(100, 100, 10)])
    assert (s.required, s.found, s.false_alarms) == (1, 1, 1)
    assert s.centre_err_rel == [pytest.approx(0.3)]
    # Half a radius away is not a match.
    s = score_frame([det(106, 100)], [_box(100, 100, 10)])
    assert (s.found, s.false_alarms) == (0, 1)
    # A cut-off or tiny pad is not required, and finding it is not a false alarm.
    s = score_frame([det(100, 100)], [_box(100, 100, 10, visible=0.3), _box(200, 50, 3)])
    assert (s.required, s.found, s.false_alarms) == (0, 0, 0)
    # On a partly visible pad but badly placed: not found, not a false alarm either; on a
    # fully visible one it is both a miss and a false alarm.
    s = score_frame([det(0, 100)], [_box(-5, 100, 10, visible=0.4)])
    assert (s.required, s.false_alarms) == (0, 0)
    s = score_frame([det(108, 100)], [_box(100, 100, 10)])
    assert (s.required, s.found, s.false_alarms) == (1, 0, 1)
    # One detection cannot be credited to two pads.
    s = score_frame([det(100, 100)], [_box(100, 100, 10), _box(101, 100, 10)])
    assert (s.required, s.found) == (2, 1)


# --- wiring ------------------------------------------------------------------------------


def test_cli_choices_match_the_library():
    from drone_sim import cli

    assert cli.DETECTOR_CHOICES == DETECTORS
    assert cli.CV_ON_CHOICES == dv.CV_ON
    assert cli._detector("my/model.ONNX") == "yolo-my/model.ONNX"
    with pytest.raises(Exception, match="choose from"):
        cli._detector("bogus")


def test_seeker_pairs_detectors_with_their_target():
    with pytest.raises(ConfigError):
        Seeker("aruco", HELIPAD, 0.03)
    with pytest.raises(ConfigError):
        Seeker("classic-edges", ARUCO, 0.03)
    with pytest.raises(ConfigError):
        Seeker("magic", HELIPAD, 0.03)


GOOD_META = '{"model": "x", "input_hw": [192, 256], "parameters": 800000, "gflops": 0.3}'


def test_broken_own_model_is_a_config_error(tmp_path):
    """Every mistake in a user's .onnx / .json is a clear error at load, never a crash in
    flight (or a model that silently never detects anything)."""
    from drone_sim.perception.yolo import MODELS_DIR, YoloDetector

    onnx, meta = tmp_path / "x.onnx", tmp_path / "x.json"
    with pytest.raises(ConfigError, match="not found"):
        YoloDetector(onnx)
    onnx.write_bytes(b"not a network")
    with pytest.raises(ConfigError, match="description"):
        YoloDetector(onnx)
    cases = {
        "{model: x": "not valid JSON",
        "[1, 2]": "JSON object",
        '{"model": "x", "input_hw": [192, 256]}': "parameters, gflops",
        GOOD_META.replace("[192, 256]", '"192x256"'): "input_hw must be",
        GOOD_META.replace("[192, 256]", "[192.5, 256]"): "input_hw must be",
        GOOD_META.replace("0.3", '"0.3 G"'): "gflops must be a number",
        GOOD_META.replace("0.3", "NaN"): "gflops must be a number",  # Python's json reads it
        GOOD_META.replace("800000", "null"): "must be numbers",
        GOOD_META.replace('"x"', "null"): "model must be a name",
        GOOD_META.replace("0.3}", '0.3, "max_fill": 0}'): "max_fill",
        # Above 1 the pad is cut at the top and the bottom: no centre (pad_centre).
        GOOD_META.replace("0.3}", '0.3, "max_fill": 1.5}'): "max_fill 1.5: expected 0.2-1",
        GOOD_META.replace("0.3}", '0.3, "max_fill": true}'): "max_fill must be a number",
        GOOD_META.replace("0.3}", '0.3, "width_multiple": 0}'): "width_multiple",
        GOOD_META.replace("0.3}", '0.3, "data": 5}'): "data must be a text",
        GOOD_META.replace("0.3}", '0.3, "family": "resnet"}'): "family",
        GOOD_META.replace("0.3}", '0.3, "classes": null}'): "classes must be",
        GOOD_META.replace("0.3}", '0.3, "classes": "helipad"}'): "classes must be",
        GOOD_META.replace("0.3}", '0.3, "data": null}'): "OpenCV cannot run it",  # = absent
        GOOD_META: "OpenCV cannot run it",  # the .onnx is garbage
    }
    for text, msg in cases.items():
        meta.write_text(text)
        with pytest.raises(ConfigError, match=msg):
            YoloDetector(onnx)
    real = MODELS_DIR / "helipad_pico.onnx"
    if real.exists():  # a real network told the wrong input size: caught by the dry run
        onnx.write_bytes(real.read_bytes())
        meta.write_text(GOOD_META.replace("[192, 256]", "[320, 320]"))
        with pytest.raises(ConfigError, match="input_hw"):
            YoloDetector(onnx)


def test_own_model_with_another_output_layout_is_rejected(tmp_path, monkeypatch):
    """An end-to-end export (NMS inside, output (1, 300, 6)) would parse as garbage and
    never detect anything: refused at load, with what is expected instead."""
    from drone_sim.perception.yolo import YoloDetector

    (tmp_path / "x.onnx").write_bytes(b"")
    (tmp_path / "x.json").write_text(GOOD_META)
    net = _FakeNet(0, 0, 0, 0, 0)
    net.out = np.zeros((1, 300, 6), np.float32)
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda path: net)
    with pytest.raises(ConfigError, match="export without NMS"):
        YoloDetector(tmp_path / "x.onnx")
    net.out = np.zeros((1, 5, 1008), np.float32)  # the raw head: accepted
    y = YoloDetector(tmp_path / "x.onnx")
    assert y.max_fill == 0.9  # not one of ours: the cautious close-up limit


def test_compute_section_errors(tmp_path):
    import yaml

    src = Path(load_profile("quad5_pi5_hailo").source)
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))

    def with_compute(**kw):
        f = tmp_path / "p.yaml"
        f.write_text(yaml.safe_dump(dict(raw, compute={**raw["compute"], **kw})))
        return str(f)

    with pytest.raises(ConfigError, match="choose from"):
        load_profile(with_compute(device="esp32-s3", benchmarks={}))
    with pytest.raises(ConfigError, match=r"remove compute.benchmarks"):
        load_profile(with_compute(device="esp32s3"))
    assert load_profile(with_compute(device="esp32s3", benchmarks={})).compute.device == "esp32s3"
    # Without a catalogue board, aruco_vga_ms prices all classical CV: needed at load.
    with pytest.raises(ConfigError, match="aruco_vga_ms"):
        load_profile(with_compute(benchmarks={"yolo11n_640_ms": 30.0}))
    bad = {0: "> 0 ms", -5: "> 0 ms", "fast": "number of ms", True: "number of ms"}
    for value, msg in bad.items():
        with pytest.raises(ConfigError, match=msg):
            load_profile(with_compute(benchmarks={"aruco_vga_ms": 2.0, "yolo11n_640_ms": value}))
    nan = with_compute(benchmarks={"aruco_vga_ms": float("nan")})
    assert ".nan" in Path(nan).read_text()
    with pytest.raises(ConfigError, match="number of ms"):
        load_profile(nan)
    # The ground station is checked the same way.
    f = tmp_path / "g.yaml"
    f.write_text(yaml.safe_dump(dict(raw, ground_station={**raw["compute"], "benchmarks": {}})))
    with pytest.raises(ConfigError, match=r"ground_station.*aruco_vga_ms"):
        load_profile(str(f))
    # "benchmarks:" left empty with a board named: fine; a list for a board name: an error.
    assert load_profile(with_compute(device="esp32s3", benchmarks=None)).compute.benchmarks == {}
    with pytest.raises(ConfigError, match="board name"):
        load_profile(with_compute(device=["esp32s3"], benchmarks={}))
    # A compute section built in code is checked when it is used.
    with pytest.raises(ConfigError, match="aruco_vga_ms"):
        dv.device_from_compute(ComputeConfig("x", 10.0, 1.0, benchmarks={}), True)


class _FakeNet:
    """Stands in for cv2.dnn: returns one box given in network-input pixels."""

    def __init__(self, cx, cy, w, h, score):
        self.out = np.zeros((1, 5, 10), np.float32)
        self.out[0, :, 3] = (cx, cy, w, h, score)
        self.blob = None

    def setInput(self, blob):  # OpenCV's name
        self.blob = blob

    def forward(self):
        return self.out


def test_yolo_boxes_map_back_through_the_letterbox():
    from drone_sim.perception.yolo import YoloDetector

    y = YoloDetector.__new__(YoloDetector)
    y.in_h, y.in_w, y.conf, y.iou = 192, 256, 0.4, 0.5
    # 640 x 480 camera -> 256 x 192 exactly (scale 0.4, no padding).
    y.net = _FakeNet(128, 96, 40, 40, 0.9)
    (d,) = y.detect(np.zeros((480, 640, 3), np.uint8))
    assert (d.cx, d.cy, d.radius_px) == pytest.approx((320, 240, 50))
    assert y.net.blob.shape == (1, 3, 192, 256)
    # 320 x 320 -> scale 0.6, 32 px of padding left and right.
    y.net = _FakeNet(32 + 60, 96, 30, 30, 0.9)
    (d,) = y.detect(np.zeros((320, 320, 3), np.uint8))
    assert (d.cx, d.cy, d.radius_px) == pytest.approx((100, 160, 25))
    assert d.whole
    # Plain floats: pygame rejects float32 points, and the HUD draws this box.
    assert all(type(v) is float for v in (d.cx, d.cy, d.radius_px, *d.box))
    # Below the confidence threshold: nothing.
    y.net = _FakeNet(128, 96, 40, 40, 0.3)
    assert y.detect(np.zeros((480, 640, 3), np.uint8)) == []


def test_landing_on_the_helipad_with_a_separate_vision_board(mini):
    """Classical edges on an added ESP32-S3: finds the plain pad and lands on it, with the
    S3's real frame time (most frames are skipped while it is busy)."""
    from drone_sim.missions.precision_landing import Phase, run_landing
    from drone_sim.vehicle import Vehicle

    cfg = dv.with_cv_on(mini, "esp32s3")
    errors = []
    for seed in (16, 1, 2):  # one landing is one draw: 0.03-0.26 m over 12 seeds
        v = Vehicle(cfg, seed=seed)
        r = run_landing(v, seed=seed, detector="classic-edges")
        assert r.phase is Phase.LANDED, r.log
        assert not v.state.crashed
        assert r.detections > 0
        assert r.dropped_busy > r.frames / 2  # an S3 cannot keep up with the camera's fps
        errors.append(r.error_m)
    assert max(errors) < 0.3 and sum(errors) / 3 < 0.2, errors


def test_cut_off_pad_centre_from_its_uncut_side():
    from drone_sim.perception.yolo import pad_centre

    w, h = 320, 240
    # A pad of radius 50 centred at (20, 120): the frame cuts its left side.
    cx, cy, r = pad_centre((0, 70, 70, 170), w, h)
    assert (cx, cy, r) == pytest.approx((20, 120, 50))
    # Cut at the bottom (centre at (160, 220)).
    cx, cy, r = pad_centre((110, 170, 160 + 50, h - 1), w, h)
    assert (cx, cy, r) == pytest.approx((160, 220, 50))
    # Cut at the left and the top: the radius from the height, the centre from the far edges.
    cx, cy, r = pad_centre((0, 0, 40, 30), w, h, radius_hint=50)
    assert (cx, cy, r) == pytest.approx((-10, -20, 50))
    # ... without a height: unknown.
    assert pad_centre((0, 0, 40, 30), w, h) is None
    # Taller than the frame (cut at the top and the bottom): the box is the frame's edges,
    # whatever the vertical offset - unknown, not "centred".
    assert pad_centre((40, 0, 300, h - 1), w, h, radius_hint=150) is None
    assert pad_centre((0, 20, w - 1, 200), w, h) is None
    # Whole pad: the box. Seen tilted, it is shorter along one axis: the radius (and so
    # the range) comes from the longer side.
    assert pad_centre((100, 50, 200, 150), w, h) == pytest.approx((150, 100, 50))
    assert pad_centre((100, 50, 260, 150), w, h) == pytest.approx((180, 100, 80))
    assert pad_centre((100, 20, 200, 180), w, h) == pytest.approx((150, 100, 80))


class _FixedPad:
    """A pad detector that always reports the same detection."""

    def __init__(self, det):
        self.det = det
        self.hint = "not given"

    def best(self, image, **kw):
        self.hint = kw.get("radius_hint", "not given")
        return self.det


def test_seeker_ignores_a_pad_closer_than_its_detector_works():
    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    down = np.diag([1.0, -1.0, -1.0])
    seeker = Seeker("classic-edges", HELIPAD, 0.03)
    seeker.pad = _FixedPad(PadDetection(160, 120, 60, (100, 60, 220, 180), 1.0, True))
    assert seeker.max_fill == 0.9
    # At 2 m the 1.2 m pad is 300 * 0.6 / 2 = 90 px in radius: 0.75 of the frame height.
    assert seeker.observe(_frame(k, np.eye(3), 2.0, down)) is not None
    # At 0.5 m it would be 3 frame heights: whatever is reported is not the pad's centre.
    assert seeker.observe(_frame(k, np.eye(3), 0.5, down)) is None
    assert Seeker("aruco", ARUCO, 0.03).max_fill == 0.8


def test_detection_of_a_cut_off_pad_is_not_a_false_alarm():
    """The pad is mostly out of the frame (not one a detector must find). A detector that
    works out its centre from the uncut side may put it outside the frame too; within the
    pad's radius of the true centre it found the pad, not something else."""
    pad = Box(0, 0, 40, 60, -30, 30, 0.3, 3.0, 50)
    near = PadDetection(-30, 65, 50, (0, 0, 40, 60), 0.9, False)  # 0.7 r off, out of the box
    assert score_frame([near], [pad]).false_alarms == 0
    far = PadDetection(200, 150, 20, (180, 130, 220, 170), 0.9, True)
    assert score_frame([far], [pad]).false_alarms == 1


def test_cv_bench_runs_and_reports():
    import json

    from drone_sim.perception import bench

    res = bench.run(frames=6, seed=5, detectors=("classic-edges",), progress=lambda m: None)
    (r,) = res
    assert r.seen["all"].frames == 6 and r.unseen["all"].frames == 6
    assert set(r.timing_ms) == {d.name for d in bench.boards()}
    text = bench.format_results(res)
    assert "classic-edges" in text and "ESP32-S3" in text
    assert json.loads(bench.to_json(res))[0]["detector"] == "classic-edges"


def test_bench_scores_yolo_as_it_flies():
    """The bench gives a YOLO model the radius expected from the height and the real size
    of the pad in view (test pads vary in size), as the Seeker does in flight; a
    classical detector gets the image only."""
    from drone_sim.perception import bench
    from drone_sim.perception.dataset import Sample
    from drone_sim.physics.scene import HELIPAD_TOP_M

    calls = []

    class FakeYolo:
        family = "pico"

        def detect(self, image, radius_hint=None):
            calls.append(radius_hint)
            return []

    class FakeClassic:
        def detect(self, image):
            calls.append("image only")
            return []

    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    small = Box(0, 0, 50, 50, 25, 25, 1.0, 1.0, 25, radius_m=0.42)
    big = Box(0, 0, 319, 239, 160, 120, 0.5, 1.0, 200, radius_m=0.84)  # the near one
    s = Sample(np.zeros((240, 320, 3), np.uint8), [small, big], None, k, np.zeros(5), 1.5, 0.0, "x")
    bench._as_in_flight(FakeYolo())(s)
    bench._as_in_flight(FakeClassic())(s)
    assert calls[0] == pytest.approx(300 * 0.84 / (1.5 - HELIPAD_TOP_M))
    assert calls[1] == "image only"


def test_cli_checks_the_detector_before_flying():
    from drone_sim import cli
    from drone_sim.perception.bench import TEST_SEED

    assert cli.build_parser().parse_args(["cv-bench"]).seed == TEST_SEED
    mini = load_profile("esp32_mini")
    cli._check_detector(mini, "classic-edges")  # runs anywhere
    with pytest.raises(ConfigError, match="not found"):
        cli._check_detector(mini, "yolo-missing/model.onnx")


def test_yolo_keeps_only_boxes_that_tell_the_centre():
    """YOLO's box of a pad taller than the frame is the frame's top and bottom edge: no
    vertical position in it. Such a box is dropped rather than read as "centred"; cut on
    one side, the centre comes from the uncut side; cut on both axes, from the hint."""
    from drone_sim.perception.yolo import YoloDetector

    y = YoloDetector.__new__(YoloDetector)
    y.in_h, y.in_w, y.conf, y.iou = 240, 320, 0.4, 0.5  # = the image: no letterbox

    def found(x0, y0, x1, y1, hint=None):
        y.net = _FakeNet((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.9)
        return y.detect(np.zeros((240, 320, 3), np.uint8), radius_hint=hint)

    assert found(40, 0, 300, 239) == []  # taller than the frame
    (d,) = found(0, 40, 120, 200)  # cut on the left only
    assert (d.cx, d.cy, d.radius_px) == pytest.approx((120 - 80, 120, 80))
    assert not d.whole
    assert found(0, 0, 40, 30) == []  # cut on two axes, no height to tell the size
    (d,) = found(0, 0, 40, 30, hint=50)
    assert (d.cx, d.cy) == pytest.approx((-10, -20))


def test_seeker_gives_yolo_the_size_expected_from_the_height():
    from drone_sim.perception.yolo import MODELS_DIR

    if not (MODELS_DIR / "helipad_pico.onnx").exists():
        pytest.skip("no trained model")
    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    down = np.diag([1.0, -1.0, -1.0])
    frame = _frame(k, np.eye(3), 2.0, down)
    seeker = Seeker("yolo-pico", HELIPAD, 0.03)
    seeker.pad = _FixedPad(PadDetection(160, 120, 60, (100, 60, 220, 180), 1.0, True))
    assert seeker.observe(frame) is not None
    assert seeker.pad.hint == pytest.approx(seeker._expected_radius_px(frame))
    classic = Seeker("classic-edges", HELIPAD, 0.03)
    classic.pad = _FixedPad(PadDetection(160, 120, 60, (100, 60, 220, 180), 1.0, True))
    classic.observe(frame)
    assert classic.pad.hint == "not given"  # its detect has no such parameter


def test_yolo_cost_counts_the_resize_once():
    """ESP-DL's and ncnn's benchmarks include resizing the camera image; a profile's
    accelerator benchmark does not, so the CPU's resize is added there."""
    from drone_sim.perception.yolo import YoloDetector

    y = YoloDetector.__new__(YoloDetector)
    y.family, y.gflops, y._resize_px = "pico", 0.3, 640 * 480
    s3 = dv.DEVICES["esp32s3"]
    assert y.cost_ms(s3) == pytest.approx(s3.dl_overhead_ms + 742.0 * 0.3)
    hailo = dv.device_from_compute(load_profile("quad5_pi5_hailo").compute, True)
    net_only = hailo.dl_overhead_ms + hailo.ms_per_gflop("pico") * 0.3
    resize = dv.ESP32_MS_PER_PX["resize"] * 640 * 480 * hailo.classical_factor
    assert y.cost_ms(hailo) == pytest.approx(net_only + resize)


def test_scores_are_plain_numbers_for_json():
    """numpy scalars from the labels must not leak into the scores (json cannot write them)."""
    import json

    b = Box(0.0, 0.0, 20.0, 20.0, 10.0, 10.0, np.float64(0.9), 3.0, np.float64(10.0))
    d = PadDetection(10, 10, 10, (0, 0, 20, 20), 1.0, True)
    s = score_frame([d], [b])
    json.dumps([s.required, s.found, s.false_alarms])
    assert type(s.required) is int
