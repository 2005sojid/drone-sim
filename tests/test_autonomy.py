"""Drone classes, the AI catalogue and the requirements derived from flight physics."""

import dataclasses
import math

import pytest

from drone_sim.autonomy import catalog as cat
from drone_sim.autonomy import requirements as req
from drone_sim.autonomy.classes import CLASSES, MOTOR_OUT_TW, evaluate, minimum

# ---- requirements --------------------------------------------------------------------------


def test_the_safe_speed_stops_exactly_at_the_margin():
    vt = req.VisionTiming(0.1, 0.15)
    rng = req.detection_range_m(req.PERSON_WIDTH_M, 640, 90.0)
    v = req.max_safe_speed(rng, vt, 30.0)
    assert req.stopping_distance_m(v, vt, 30.0) == pytest.approx(rng - req.SAFETY_MARGIN_M)
    # Slower vision, slower flight; nothing seen beyond the margin, no flight.
    assert req.max_safe_speed(rng, req.VisionTiming(1.0, 1.0), 30.0) < v
    assert req.max_safe_speed(0.5, vt, 30.0) == 0.0


def test_a_person_is_min_px_wide_at_the_survey_height():
    h = req.max_survey_height_m(640, 77.0)
    px = req.PERSON_WIDTH_M * req.focal_px(640, 77.0) / h
    assert px == pytest.approx(req.MIN_OBJECT_PX)
    assert req.max_survey_height_m(320, 77.0) == pytest.approx(h / 2)


# ---- catalogue -----------------------------------------------------------------------------


def test_every_timing_names_a_source_and_a_known_tag():
    for t in list(cat.T.values()):
        assert t.source in cat.SOURCES and t.tag in "VIFE" and t.ms > 0
    for lt in cat.L.values():
        assert lt.source in cat.SOURCES and lt.decode_tps > 0


def test_the_hailo_overhead_fit_gives_the_two_pi5_measurements():
    """Hailo forum, a Pi 5: YOLOv8n 16 ms and YOLOv8s 54 fps (18.5 ms) on the 8L."""
    assert cat.timing("pi5_hailo8l", "yolov8n").ms == pytest.approx(16.0, abs=0.5)
    assert cat.timing("pi5_hailo8l", "yolov8s").ms == pytest.approx(18.5, abs=2.0)
    # the 26 TOPS chip through a C++ app: 144 and 105 fps
    assert cat.timing("pi5_hailo8", "yolov8n").ms == pytest.approx(1000 / 144, rel=0.15)
    assert cat.timing("pi5_hailo8", "yolov8s").ms == pytest.approx(1000 / 105, rel=0.15)


def test_disagreeing_sources_count_the_worse_and_keep_both():
    t = cat.timing("rk3588", "yolo11n")
    assert t.ms == 99.5 and t.other_ms == pytest.approx(1000 / 64.0 + 5.0)


def test_an_accelerator_without_a_build_leaves_it_to_the_pis_cpu():
    assert cat.timing("pi5_hailo8l", "yolo11n_pose") is cat.timing("pi5", "yolo11n_pose")
    assert cat.llm_timing("pi5_hailo8", "llama32_1b") is cat.L[("pi5", "llama32_1b")]
    assert cat.timing("orin_nano", "yolov8s") is None  # not published: not guessed


# ---- classes -------------------------------------------------------------------------------


def test_the_class_report_agrees_with_the_landing_missions_preflight_check():
    """Two routes to the same number: the micro with a classic ESP32 gets an ArUco result
    every 0.158 s (missions/precision_landing refuses above 0.5 s)."""
    from drone_sim.companion.runtime import VisionPipeline
    from drone_sim.missions.matrix import Cell, cell_config
    from drone_sim.vehicle import Vehicle

    for board in ("esp32", "esp32s3"):
        r = evaluate(CLASSES["micro"], board)
        land = next(j for j in r.jobs if j.job == "land")
        cfg = cell_config(Cell("esp32_mini", cv_on=board))
        pipe = VisionPipeline(Vehicle(cfg, sensors="ideal"))
        try:
            assert land.value == f"a result every {pipe.result_period_s():.2f} s"
        finally:
            pipe.close()


def test_the_minimum_computers():
    micro = [evaluate(CLASSES["micro"], b) for b in CLASSES["micro"].boards]
    # A ground PC sees for it only while the link holds: the minimum is on board.
    assert minimum(CLASSES["micro"], micro).board.key == "esp32"
    assert minimum(CLASSES["micro"], micro, onboard=False).board.key == "ground"
    small = {b: evaluate(CLASSES["small"], b) for b in CLASSES["small"].boards}
    assert not small["esp32"].does_all  # no network fast enough for people or obstacles
    assert small["esp32s3"].does_all


def test_too_much_payload_breaks_the_hexas_motor_out_margin():
    heavy = CLASSES["heavy"]
    ok = evaluate(heavy, "orin_nano")
    assert ok.motor_out_tw >= MOTOR_OUT_TW and ok.flies
    over = evaluate(dataclasses.replace(heavy, payload_g=5000), "orin_nano")
    assert over.tw >= 1.4  # still lifts it on six...
    assert over.motor_out_tw < MOTOR_OUT_TW and not over.flies  # ...but not on four
    assert math.isclose(over.motor_out_tw, over.tw * 4 / 6)
