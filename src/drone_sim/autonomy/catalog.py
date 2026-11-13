"""Which AI models run on which drone computer, and how fast: published numbers only.

Each time is one frame (or one answer) at batch 1, as the drone would run it. Where a
benchmark leaves out the work around the network (resizing to the input, decoding and
NMS), a fixed part per frame is added and the timing says so. Tags:

* ``V`` vendor / framework maintainer's number, ``I`` independent measurement,
* ``F`` our fit of a board's overhead to independent measurements (said how),
* ``E`` an estimate (rare, always explained).

A model with no published number on a board is **not** estimated: ``timing()`` returns
None and the reports say "not published". Where two sources disagree the worse one is
used and both are kept. The sources were read 2026-11-13; links in ``SOURCES``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---- sources ----------------------------------------------------------------------------
SOURCES = {
    "ul_pi": "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.100/docs/en/guides/raspberry-pi.md",
    "ul_jetson": "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.100/docs/en/guides/nvidia-jetson.md",
    "ul_rknn": "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.100/docs/en/integrations/rockchip-rknn.md",
    "ul_models": "https://docs.ultralytics.com/models/yolo11/ ; /models/yolov8/",
    "hailo8l_zoo": "https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_object_detection.rst",
    "hailo8_zoo": "https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_object_detection.rst",
    "hailo_pi5_8l": "https://community.hailo.ai/t/issue-with-yolo-fps-on-raspberry-pi-5/11706",
    "hailo_pi5_8": "https://community.hailo.ai/t/the-performance-on-the-raspberry-pi-5-with-the-hailo-8-chip-seems-not-good-as-he-official-results/17473",
    "rknn_zoo": "https://github.com/airockchip/rknn_model_zoo (README, RK3588 column)",
    "rkllm": "https://github.com/airockchip/rknn-llm/blob/main/benchmark.md",
    "espdl": "https://github.com/espressif/esp-dl/tree/master/models",
    "nyu_llm": "https://huggingface.co/spaces/nyunai/edge-llm-leaderboard (Raspberry Pi 5 8GB csv)",
    "nv_super": "https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/",
    "jetson_slm": "https://www.jetson-ai-lab.com/archive/tutorial_slm.html",
    "da_jetson": "https://github.com/IRCVLab/Depth-Anything-for-Jetson-Orin",
    "orbslam_pi5": "https://arxiv.org/html/2611.16472",
    "orbslam_orin": "https://arxiv.org/html/2608.17874",
    "luxonis_rvc2": "https://docs.luxonis.com/hardware/platform/rvc/rvc2.md",
    "aallan": "https://github.com/aallan/benchmarking-ml-on-the-edge",
    "rovai_pizero": "Rovai, YOLO on the Raspberry Pi Zero 2W (ncnn), via companion/devices.py",
    "tflm_esp32": "TFLM person detection on a classic ESP32: 380 ms for 0.0153 GFLOPs "
    "(companion/devices.py)",
    "devices": "companion/devices.py: esp32-opencv's benchmark scaled per chip, the drone profiles",
}


# ---- models -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    task: str  # a key of TASKS
    input_px: int  # square side the benchmarks used (an LLM: 0)
    params_m: float | None = None
    gflops: float | None = None
    accuracy: str = ""  # the task's published metric
    ram_mb: float | None = None  # working memory where published (LLMs: the weights)


TASKS = {
    "detect": "object detection (boxes)",
    "segment": "instance segmentation (masks)",
    "pose": "keypoints (people / objects)",
    "depth": "depth from one camera",
    "open_vocab": "detection by a text prompt",
    "slam": "visual(-inertial) odometry / SLAM",
    "llm": "language model (commands, plans)",
    "vlm": "vision-language model (describe, answer about a picture)",
    "marker": "ArUco marker pose (classical)",
}

MODELS: dict[str, Model] = {
    m.key: m
    for m in (
        Model("aruco", "ArUco marker (OpenCV, classical)", "marker", 640, accuracy="exact pose"),
        Model("yolo11n", "YOLO11n", "detect", 640, 2.6, 6.5, "COCO mAP50-95 39.5"),
        Model("yolo11n_320", "YOLO11n at 320", "detect", 320, 2.6, 1.63, "lower on small objects"),
        Model("yolo11s", "YOLO11s", "detect", 640, 9.4, 21.6, "COCO mAP50-95 47.0"),
        Model("yolov8n", "YOLOv8n", "detect", 640, 3.2, 8.7, "COCO mAP50-95 37.3"),
        Model("yolov8s", "YOLOv8s", "detect", 640, 11.2, 28.6, "COCO mAP50-95 44.9"),
        Model("ssd_mbv2", "SSD-MobileNetV2", "detect", 300, 4.46, 1.52, "COCO mAP 24.2"),
        Model("pico_person", "ESP-DL pedestrian pico", "detect", 224, accuracy="not published"),
        Model("yolo11n_seg", "YOLO11n-seg", "segment", 640, 2.9, 9.8, "COCO mask 32.0"),
        Model("yolov8n_seg", "YOLOv8n-seg", "segment", 640, 3.4, 12.0, "COCO mask 30.5"),
        Model("yolo11n_pose", "YOLO11n-pose", "pose", 640, 2.9, 7.5, "COCO pose 50.0"),
        Model("yolov8n_pose", "YOLOv8n-pose", "pose", 640, 3.3, 9.2, "COCO pose 50.4"),
        Model("yolov8s_pose", "YOLOv8s-pose", "pose", 640, 11.6, 30.2, "COCO pose 59.2"),
        Model(
            "depth_anything_s",
            "Depth Anything V1 Small",
            "depth",
            308,
            24.8,
            None,
            "relative depth",
        ),
        Model("scdepthv3", "SC-DepthV3", "depth", 320, accuracy="NYU RMSE 0.48"),
        Model("fast_depth", "FastDepth", "depth", 224, accuracy="NYU RMSE 0.6"),
        Model("yolo_world_s", "YOLO-World v2 S", "open_vocab", 640, accuracy="LVIS AP 18.5"),
        Model("grounding_dino", "Grounding DINO", "open_vocab", 0, accuracy="open-set boxes"),
        Model("orbslam3", "ORB-SLAM3 (640x480 / 752x480)", "slam", 640, accuracy="cm-level drift"),
        Model("qwen25_05b", "Qwen2.5 0.5B (4-bit)", "llm", 0, 0.5, ram_mb=540),
        Model("llama32_1b", "Llama 3.2 1B (4-bit)", "llm", 0, 1.2, ram_mb=1020),
        Model("qwen25_15b", "Qwen2.5 1.5B (4-bit)", "llm", 0, 1.5, ram_mb=1170),
        Model("llama32_3b", "Llama 3.2 3B (4-bit)", "llm", 0, 3.2, ram_mb=2340),
        Model("smolvlm_256m", "SmolVLM 256M", "vlm", 512, 0.256),
        Model("qwen2vl_2b", "Qwen2-VL 2B", "vlm", 392, 2.2),
    )
}


# ---- boards -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Board:
    key: str
    name: str
    mass_g: float  # as flown: board + its cooling (+ carrier)
    power_w: float  # under an AI load
    idle_w: float
    ram_mb: float
    engines: tuple[str, ...]  # what runs networks: "cpu", "npu", "gpu"
    price_usd: float | None = None
    device: str | None = None  # companion.devices key, for boards the matrix flies
    notes: str = ""


BOARDS: dict[str, Board] = {
    b.key: b
    for b in (
        Board(
            "esp32",
            "ESP32 (classic)",
            8.0,
            0.45,
            0.25,
            3.0,
            ("cpu",),
            5,
            "esp32",
            "TFLM only, no ESP-DL",
        ),
        Board("esp32s3", "ESP32-S3 (8 MB PSRAM)", 5.0, 0.4, 0.2, 7.0, ("cpu",), 8, "esp32s3"),
        Board(
            "esp32p4",
            "ESP32-P4",
            10.0,
            0.8,
            0.35,
            30.0,
            ("cpu",),
            20,
            "esp32p4",
            "no radio on the chip",
        ),
        Board("pizero2w", "Raspberry Pi Zero 2 W", 11.0, 2.9, 1.4, 400.0, ("cpu",), 15, "pizero2w"),
        # Pi 5: retailers list 45-62 g; with the active cooler ~60 g [E]. Under a vision load
        # ~7 W [E]; an LLM pushed it to 13.9 W at the wall (Geerling).
        Board("pi5", "Raspberry Pi 5 8GB (CPU)", 60.0, 7.0, 3.0, 7000.0, ("cpu",), 80),
        # The AI HAT+: Hailo-8L 1.5 W, Hailo-8 2.5 W typical [V]; HAT mass not published (~20 g
        # [E]). The drone profiles' Pi 5 + Hailo-8L: 85 g, 9 W.
        Board(
            "pi5_hailo8l",
            "Raspberry Pi 5 + Hailo-8L (13 TOPS)",
            85.0,
            9.0,
            3.5,
            7000.0,
            ("cpu", "npu"),
            150,
        ),
        Board(
            "pi5_hailo8",
            "Raspberry Pi 5 + Hailo-8 (26 TOPS)",
            85.0,
            10.0,
            3.5,
            7000.0,
            ("cpu", "npu"),
            190,
        ),
        # Orange Pi 5 / Rock 5B class: board mass and power not published by the makers;
        # ~9 W peak in one review; ~70 g with a heatsink [E].
        Board(
            "rk3588", "Rockchip RK3588 (6 TOPS NPU)", 70.0, 8.0, 3.0, 8000.0, ("cpu", "npu"), 130
        ),
        # Dev kit 174 g (NVIDIA forum); module + small carrier + fan ~200 g as the quad450
        # profile carries it. 15 W mode under load (7 / 15 / 25 W modes).
        Board(
            "orin_nano", "Jetson Orin Nano 8GB Super", 200.0, 15.0, 7.0, 7000.0, ("cpu", "gpu"), 249
        ),
        Board(
            "orin_nx",
            "Jetson Orin NX 16GB",
            220.0,
            25.0,
            8.0,
            15000.0,
            ("cpu", "gpu"),
            700,
            notes="module mass not published; carrier + fan [E]",
        ),
        # A camera with a Myriad X inside: depth + small networks on the camera itself.
        Board(
            "oak_d_lite",
            "OAK-D Lite (Myriad X, on the camera)",
            61.0,
            4.0,
            2.5,
            500.0,
            ("npu",),
            150,
            notes="also the depth camera; users report slower custom models",
        ),
        Board(
            "ground",
            "Ground PC over Wi-Fi (desktop GPU)",
            0.0,
            0.0,
            0.0,
            16000.0,
            ("cpu", "gpu"),
            notes="adds the video link: ~90 ms and dropouts",
        ),
    )
}


# ---- timings ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Timing:
    ms: float  # one frame at batch 1, what the drone waits (LLM: see LlmTiming)
    tag: str  # V / I / F / E
    source: str  # key of SOURCES
    engine: str = "cpu"  # where it runs (engines on one board run in parallel)
    note: str = ""
    other_ms: float | None = None  # a disagreeing source's time (the worse one is ``ms``)
    other_source: str = ""


@dataclass(frozen=True)
class LlmTiming:
    prefill_tps: float | None  # prompt tokens per second (None: not published)
    decode_tps: float
    tag: str
    source: str
    engine: str = "cpu"
    note: str = ""
    image_s: float | None = None  # VLM: encoding one picture


# Work around the network that the chip-only benchmarks leave out, on these boards:
# Pi 5 + Hailo-8L: the zoo's chip times + 11 ms give the two Pi 5 measurements on the Hailo
# forum (YOLOv8n 16 ms against 5.0; YOLOv8s 18.5 against 9.1) [F]. Pi 5 + Hailo-8 (one
# PCIe lane on the Pi): YOLOv8n 144 fps and YOLOv8s 105 fps through a C++ app against
# 1036 / 491 on the chip -> ~6.7 ms [F]. CPU / GPU frameworks: letterbox + NMS [E].
PREPOST_MS = {"pi5_hailo8l": 11.0, "pi5_hailo8": 6.7, "pi5": 5.0, "rk3588": 5.0,
              "orin_nano": 2.0, "orin_nx": 2.0}  # fmt: skip


def _fps(fps: float) -> float:
    return 1000.0 / fps


def _chip(board: str, ms: float, src: str, engine: str = "npu", note: str = "") -> Timing:
    """A chip-only benchmark, made a per-frame time on ``board``."""
    extra = PREPOST_MS[board]
    tag = "F" if board.startswith("pi5_hailo") else "V"
    n = f"chip {ms:.1f} ms + {extra:g} ms around it"
    return Timing(ms + extra, tag, src, engine, f"{n}; {note}" if note else n)


T: dict[tuple[str, str], Timing] = {}


def _add(board: str, model: str, t: Timing) -> None:
    assert board in BOARDS and model in MODELS, (board, model)
    T[(board, model)] = t


# Classical ArUco at 640x480, from companion/devices.py (and the drone profiles).
for _b, _ms, _tag in (("esp32", 630.0, "E"), ("esp32s3", 350.0, "E"), ("esp32p4", 156.0, "E"),
                      ("pizero2w", 45.0, "E"), ("pi5", 8.0, "E"), ("pi5_hailo8l", 8.0, "E"),
                      ("pi5_hailo8", 8.0, "E"), ("rk3588", 8.0, "E"), ("orin_nano", 10.0, "E"),
                      ("orin_nx", 10.0, "E"), ("ground", 2.0, "E")):  # fmt: skip
    _add(_b, "aruco", Timing(_ms, _tag, "devices", "cpu", "OpenCV, one core"))

# ESP32 family: ESP-DL int8 (pre + model + post published) and the classic ESP32's TFLM.
_add(
    "esp32",
    "yolo11n_320",
    Timing(
        1.63 * 380.0 / 0.0153,
        "F",
        "tflm_esp32",
        "cpu",
        "TFLM's rate per GFLOP; nobody has run a YOLO11 graph on it",
    ),
)
_add("esp32s3", "yolo11n_320", Timing(991.5, "V", "espdl"))
_add("esp32p4", "yolo11n_320", Timing(321.9, "V", "espdl"))
_add("esp32s3", "pico_person", Timing(10.6 + 113.3 + 1.1, "V", "espdl"))
_add("esp32p4", "pico_person", Timing(3.6 + 45.9 + 0.4, "V", "espdl"))
_add("esp32s3", "yolo11n_pose", Timing(51.3 + 4422.9 + 7.4, "V", "espdl"))
_add("esp32p4", "yolo11n_pose", Timing(15.3 + 1541.0 + 4.0, "V", "espdl"))
_add("esp32s3", "yolo11n_seg", Timing(51.2 + 4993.4 + 139.0, "V", "espdl"))
_add("esp32p4", "yolo11n_seg", Timing(15.3 + 1815.1 + 39.5, "V", "espdl"))
# Pi Zero 2 W, ncnn (Rovai): YOLO11n 640 2748 ms, YOLOv8n 320 519 ms.
_add("pizero2w", "yolo11n", Timing(2748.0, "I", "rovai_pizero"))
_add(
    "pizero2w",
    "yolo11n_320",
    Timing(
        1.63 * 318 + 20,
        "F",
        "rovai_pizero",
        note="ncnn rate between YOLOv8n 320 and YOLO11n 640, +-35 %",
    ),
)
# Pi 5 CPU (ultralytics 8.3.39, ncnn FP32, pre/post excluded); SSD on TFLite (aallan).
_add("pi5", "yolo11n", Timing(88.0 + PREPOST_MS["pi5"], "V", "ul_pi", note="ncnn FP32 + 5 ms"))
_add("pi5", "yolo11s", Timing(194.9 + PREPOST_MS["pi5"], "V", "ul_pi", note="ncnn FP32 + 5 ms"))
_add("pi5", "ssd_mbv2", Timing(23.5, "I", "aallan", note="TFLite, 300x300"))
_add("pi5", "yolo11n_pose", Timing(234.0, "V", "ul_pi", note="Arm ExecuTorch int8, end to end"))
_add(
    "pi5",
    "orbslam3",
    Timing(62.5, "I", "orbslam_pi5", note="RGB-D 640x480: 61-64 ms a frame, 33-42 % of the CPU"),
)
# Hailo-8L / Hailo-8 on a Pi 5 (zoo chip fps at batch 1, + the Pi's overhead).
for _m, _l, _h in (("yolov8n", 201, 1036), ("yolov8s", 110, 491), ("yolo11n", 157, 185),
                   ("yolo11s", 91.9, 111), ("ssd_mbv2", 130, 784), ("yolov8n_seg", 168, 528),
                   ("yolo11n_seg", 145, 132), ("yolov8s_pose", 107, 393),
                   ("scdepthv3", 144, 929), ("fast_depth", 1090, 2519)):  # fmt: skip
    _add("pi5_hailo8l", _m, _chip("pi5_hailo8l", _fps(_l), "hailo8l_zoo"))
    _add(
        "pi5_hailo8",
        _m,
        _chip(
            "pi5_hailo8",
            _fps(_h),
            "hailo8_zoo",
            note="multi-context models degrade on the Pi's one PCIe lane",
        ),
    )
# RK3588 NPU, rknn_model_zoo (one core, int8, chip only). Ultralytics' rknn export of
# YOLO11n / s on a Rock 5B: 99.5 / 122.3 ms - six times slower; the worse one counts.
for _m, _f in (("yolov8n", 76.3), ("yolov8s", 38.6), ("yolo11n", 64.0), ("yolo11s", 34.6),
               ("yolov8n_seg", 63.2), ("yolov8n_pose", 58.3), ("yolo_world_s", 20.6)):  # fmt: skip
    _add("rk3588", _m, _chip("rk3588", _fps(_f), "rknn_zoo"))
for _m, _ms in (("yolo11n", 99.5), ("yolo11s", 122.3)):
    _zoo = T[("rk3588", _m)]
    T[("rk3588", _m)] = Timing(_ms, "V", "ul_rknn", "npu", "Ultralytics' rknn export, Rock 5B",
                               _zoo.ms, "rknn_zoo")  # fmt: skip
# Jetson (ultralytics 8.3.51, TensorRT FP16, 640; pre/post not stated -> + 2 ms).
for _b, _n, _s in (("orin_nano", 4.91, 7.30), ("orin_nx", 4.85, 7.55)):
    _add(_b, "yolo11n", Timing(_n + 2.0, "V", "ul_jetson", "gpu", "TensorRT FP16 + 2 ms"))
    _add(_b, "yolo11s", Timing(_s + 2.0, "V", "ul_jetson", "gpu", "TensorRT FP16 + 2 ms"))
_add(
    "orin_nano",
    "depth_anything_s",
    Timing(23.5, "I", "da_jetson", "gpu", "308x308, TensorRT; 98 ms at 518"),
)
_add("orin_nano", "grounding_dino", Timing(_fps(6.23), "V", "nv_super", "gpu", "TensorRT FP16"))
_add(
    "orin_nano",
    "orbslam3",
    Timing(
        62.1,
        "I",
        "orbslam_orin",
        note="stereo-inertial 752x480 on the CPU; 31 ms with the GPU build",
    ),
)
# OAK-D (Myriad X), Luxonis (incl. the USB transfer); users report custom YOLOv8n at 6-7 fps.
_add(
    "oak_d_lite",
    "yolov8n",
    Timing(
        123.6,
        "V",
        "luxonis_rvc2",
        "npu",
        "640; 56.9 ms at 416; custom models 6-7 fps in user reports",
    ),
)
# Ground PC (desktop GPU), as the drone profiles have it.
_add("ground", "yolo11n", Timing(4.0, "E", "ul_jetson", "gpu", "+ the video link"))
_add("ground", "yolo11s", Timing(8.0, "E", "ul_jetson", "gpu", "+ the video link"))

L: dict[tuple[str, str], LlmTiming] = {
    # Pi 5 8GB, llama.cpp, 4 threads, Q4_0_4_4 (512-token prompt, 128 generated) [I]
    ("pi5", "qwen25_05b"): LlmTiming(189.9, 26.7, "I", "nyu_llm"),
    ("pi5", "llama32_1b"): LlmTiming(86.8, 12.36, "I", "nyu_llm"),
    ("pi5", "qwen25_15b"): LlmTiming(65.9, 10.13, "I", "nyu_llm"),
    ("pi5", "llama32_3b"): LlmTiming(31.7, 5.03, "I", "nyu_llm"),
    # Orin Nano Super, MLC INT4; prompt speed not published (GPU prefill is fast) [V]
    ("orin_nano", "llama32_3b"): LlmTiming(None, 43.07, "V", "nv_super", "gpu"),
    ("orin_nano", "llama32_1b"): LlmTiming(
        None, 54.8, "V", "jetson_slm", "gpu", "the original Orin Nano (the Super is faster)"
    ),
    # RK3588, rkllm w8a8: TTFT for a 128-token prompt -> prompt speed [V]
    ("rk3588", "qwen25_15b"): LlmTiming(128 / 0.3783, 16.69, "V", "rkllm", "npu"),
    ("rk3588", "smolvlm_256m"): LlmTiming(
        None, 78.0, "V", "rkllm", "npu", "prompt 77 ms", image_s=0.842 + 0.077
    ),
    ("rk3588", "qwen2vl_2b"): LlmTiming(
        None, 16.6, "V", "rkllm", "npu", "prompt 633 ms", image_s=3.28 + 0.633
    ),
}


def timing(board: str, model: str) -> Timing | None:
    """Published time of ``model`` on ``board``; None: nobody published one."""
    if board in PREPOST_MS and board.startswith("pi5_hailo") and (board, model) not in T:
        # The Pi itself still runs what the HAT has no zoo entry for, on its CPU.
        return T.get(("pi5", model))
    return T.get((board, model))


def llm_timing(board: str, model: str) -> LlmTiming | None:
    if board.startswith("pi5_") and (board, model) not in L:
        return L.get(("pi5", model))  # the HAT does not run LLMs: the Pi's CPU does
    return L.get((board, model))


@dataclass
class Load:
    """What a set of models running at once asks of each engine of a board."""

    busy: dict[str, float] = field(default_factory=dict)  # engine -> share of its time

    def add(self, t: Timing, hz: float) -> None:
        self.busy[t.engine] = self.busy.get(t.engine, 0.0) + t.ms / 1000.0 * hz

    @property
    def worst(self) -> float:
        return max(self.busy.values(), default=0.0)


def format_table(boards=None, tasks=None) -> str:
    """Every published model time, by task, one column per board (ms; '-' not published)."""
    boards = [b for b in (boards or BOARDS) if b in BOARDS]
    show_llm = tasks is None or "llm" in tasks or "vlm" in tasks
    tasks = [t for t in (tasks or TASKS) if t not in ("llm", "vlm")]
    short = {b: b[:11] for b in boards}
    lines = [f"{'model':26s}" + "".join(f"{short[b]:>12s}" for b in boards)]
    for task in tasks:
        rows = [m for m in MODELS.values() if m.task == task]
        lines.append(f"-- {TASKS[task]}")
        for m in rows:
            cells = []
            for b in boards:
                t = timing(b, m.key)
                if t is None:
                    cells.append("-")
                else:  # * the Pi's CPU runs it: the accelerator has no build of it
                    cpu = (
                        "*"
                        if b.startswith("pi5_") and m.key != "aruco" and t.engine == "cpu"
                        else ""
                    )
                    cells.append(f"{t.ms:.0f}{t.tag}{cpu}")
            if any(c != "-" for c in cells):
                lines.append(f"  {m.name[:24]:24s}" + "".join(f"{c:>12s}" for c in cells))
    llm = [m for m in MODELS.values() if m.task in ("llm", "vlm")]
    if show_llm:
        lines.append("-- language models: tokens/s written (prompt tokens/s)")
        for m in llm:
            cells = []
            for b in boards:
                lt = llm_timing(b, m.key)
                if lt is None:
                    cells.append("-")
                else:
                    pre = f"({lt.prefill_tps:.0f})" if lt.prefill_tps else ""
                    cells.append(f"{lt.decode_tps:.0f}{pre}{lt.tag}")
            if any(c != "-" for c in cells):
                lines.append(f"  {m.name[:24]:24s}" + "".join(f"{c:>12s}" for c in cells))
    lines += ["", "ms per frame at batch 1, as the drone runs it. V vendor, I independent, "
              "F our fit of the board's overhead to measurements, E estimate; * on the Pi's CPU "
              "(no accelerator build published).",
              "Sources: drone_sim/autonomy/catalog.py SOURCES; docs/drone-classes.md."]  # fmt: skip
    return "\n".join(lines)
