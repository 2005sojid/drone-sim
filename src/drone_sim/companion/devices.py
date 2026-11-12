"""How long vision code takes, and whether it fits, on the computer that would run it.

The detectors really run (on your PC); this module says how long the *same* work takes on
the target board, so the simulated drone gets its results as late as the real one would.

Sources (docs/vision.md has the links):

* Classical image operations on the classic ESP32: the esp32-opencv port's benchmark table
  (QVGA, ms). Costs are linear in pixel count there (threshold 2.5 / 11 / 42 ms at 160x120 /
  320x240 / 640x480), so they are kept per pixel.
* ESP32-S3 vs classic ESP32 on plain C: TensorFlow Lite Micro without ESP-NN, 2300 vs
  4084 ms -> 1.8x. ESP32-P4 vs S3: Espressif's motion_detect, 22 vs 49.4 ms -> 2.25x.
* Neural networks on ESP32-S3 / P4: ESP-DL int8 benchmarks. espdet_pico (a shrunk YOLO11):
  126.2 / 51.4 ms at 0.17 GFLOPs incl. pre/post-processing -> 742 / 302 ms per GFLOP;
  yolo11n 320 (1.63 GFLOPs) 961.5 + ~30 / 312.5 + ~9.4 ms -> 608 / 197 ms per GFLOP.
* Classic ESP32 has no ESP-DL builds: only TFLM (+ ESP-NN), whose person detection
  (MobileNetV1-0.25 at 96x96, 15.3 M ops = 0.0153 GFLOPs, SiLabs MLTK) takes 380 ms there
  (54 ms on the S3, i.e. TFLM is ~4.8x slower than ESP-DL on the same chip). So a network
  costs ~24,800 ms per GFLOP on it [E: a per-op rate from a small CNN; nobody has shown a
  YOLO11 graph running under TFLM on it].
* Linux boards: ArUco at VGA and yolo11n at 640 from the drone profiles' benchmarks;
  Pi Zero 2W, ncnn (Rovai): YOLOv8n 320 (2.18 GFLOPs) 519 ms, YOLO11n 640 (6.55) 2748 ms,
  i.e. 238 vs 420 ms per GFLOP (big inputs spill its cache); 318 is between them, +-35 %.
  ArUco ~ Pi 3 class (~45 ms VGA). Checks against other boards' data: docs/validation.md.

Every number marked [E] is an estimate, not a measurement: replace it with your board's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from drone_sim.config import ComputeConfig, ConfigError

QVGA = 320 * 240
# Classic ESP32 (240 MHz, PSRAM), ms per QVGA frame, esp32-opencv README benchmark.
_ESP32_QVGA_MS = {
    "threshold": 11.0,
    "otsu": 20.0,  # histogram + threshold
    "blur3": 20.0,
    "blur5": 33.0,  # [E] 5 taps instead of 3 per pass
    "dilate3": 22.0,  # 5x5 dilate measured 22; a 3x3 is no more
    "morph_close5": 41.0,  # = "open 5x5" (erode + dilate)
    "resize": 16.0,
    "sobel": 100.0,  # [E] two 3x3 Sobel passes (x and y; one measured 50)
    "canny": 108.0,
    "gray": 16.0,  # [E] not in the table: ~1.5x a threshold (3 bytes in, 1 out)
    "contours": 16.0,  # [E] not in the table: one pass over a binary image + tracing
    "percentile": 11.0,  # [E] a histogram pass
    "median": 11.0,  # [E] a histogram pass
    "mask_stats": 11.0,  # [E] per masked pixel, like a threshold
}
ESP32_MS_PER_PX = {k: v / QVGA for k, v in _ESP32_QVGA_MS.items()}
ELLIPSE_FIT_MS_PER_POINT = 0.01  # [E] fitEllipse: a 5x5 least-squares per contour

# ArUco at VGA expressed in those operations (gray + 3 adaptive thresholds + contours +
# polygon tests, OpenCV's defaults) on a classic ESP32: ~630 ms [E]. It turns the profiles'
# measured ArUco times into "how much faster than an ESP32 on classical image code".
ARUCO_VGA_ESP32_MS = 630.0
YOLO11N_640_GFLOPS = 6.55  # COCO, 80 classes (ultralytics: 6.5-6.6)
TFLM_ESP32_MS_PER_GFLOP = 380.0 / 0.0153  # person detection on a classic ESP32 (header)
# A board's network time = a fixed part per frame (the framework, copying to and from an
# accelerator, pre/post-processing) + a part per GFLOP. A profile gives its yolo11n 640 time
# and, if known, the fixed part (benchmarks.dl_fixed_ms); without it this is assumed.
DL_FIXED_MS_DEFAULT = 1.5  # [E]


@dataclass(frozen=True)
class Device:
    key: str
    name: str
    onboard: bool
    mass_g: float  # what the board adds to the drone
    power_w: float  # under full vision load
    idle_power_w: float
    ram_mb: float  # memory the model and its buffers may use (PSRAM on an ESP)
    classical_factor: float  # time of classical code relative to a classic ESP32
    dl_framework: str | None  # None: no neural-network runtime for this board
    dl_ms_per_gflop: dict[str, float] = field(default_factory=dict)  # by model family
    dl_overhead_ms: float = 0.0  # pre/post-processing not proportional to FLOPs
    # True: the network benchmark already includes resizing the camera image to the input
    # (ESP-DL's figures are "incl. pre/post-processing"; ncnn's overhead below covers it).
    dl_includes_resize: bool = False
    notes: str = ""

    @property
    def aruco_vga_ms(self) -> float:
        return ARUCO_VGA_ESP32_MS * self.classical_factor

    def ms_per_gflop(self, family: str) -> float:
        if not self.dl_ms_per_gflop:
            raise ValueError(f"{self.name}: no neural-network runtime")
        return self.dl_ms_per_gflop.get(family, max(self.dl_ms_per_gflop.values()))

    def classical_ms(self, ops: list[tuple[str, int]]) -> float:
        """Time of a list of (operation, pixels or contour points) on this board."""
        ms = 0.0
        for op, n in ops:
            if op == "ellipse_fit":
                ms += ELLIPSE_FIT_MS_PER_POINT * n
            else:
                ms += ESP32_MS_PER_PX[op] * n
        return ms * self.classical_factor


_S3 = 1 / 1.8
_P4 = _S3 / 2.25

DEVICES: dict[str, Device] = {
    d.key: d
    for d in (
        Device(
            "esp32",
            "ESP32 (classic, e.g. ESP32-CAM)",
            True,
            mass_g=8.0,  # ESP32-CAM board without the camera module
            power_w=0.45,  # [E] board at full load; the camera is counted with the camera
            idle_power_w=0.25,
            ram_mb=3.0,  # 4 MB of PSRAM mapped, ~1 MB for the camera driver, Wi-Fi, stacks
            classical_factor=1.0,
            dl_framework="TFLM (no ESP-DL builds for the classic ESP32)",
            # TFLM's measured rate there (header); it was 7x ESP-DL's S3 rate, which mixed
            # two frameworks and came out 4.8x too fast.
            dl_ms_per_gflop={"pico": TFLM_ESP32_MS_PER_GFLOP, "yolo11n": TFLM_ESP32_MS_PER_GFLOP},
            dl_includes_resize=True,
            notes="no SIMD; ESP-DL's model zoo is S3/P4 only",
        ),
        Device(
            "esp32s3",
            "ESP32-S3 (240 MHz, 8 MB octal PSRAM)",
            True,
            mass_g=5.0,  # [E] XIAO ESP32S3 Sense class board without its camera
            power_w=0.4,  # [E] XIAO Sense: ~140 mA at 5 V with its camera, ~0.3 W of it
            idle_power_w=0.2,  # the board; the camera is counted with the camera
            ram_mb=7.0,  # 8 MB PSRAM, ~1 MB for the camera driver, Wi-Fi, stacks
            classical_factor=_S3,
            dl_framework="ESP-DL (int8)",
            dl_ms_per_gflop={"pico": 742.0, "yolo11n": 608.0},
            dl_includes_resize=True,
        ),
        Device(
            "esp32p4",
            "ESP32-P4 (400 MHz, 32 MB PSRAM)",
            True,
            mass_g=10.0,  # [E] smallest P4 module boards
            power_w=0.8,  # [E]
            idle_power_w=0.35,
            ram_mb=30.0,
            classical_factor=_P4,
            dl_framework="ESP-DL (int8)",
            dl_ms_per_gflop={"pico": 302.0, "yolo11n": 197.0},
            dl_includes_resize=True,
            notes="no Wi-Fi on the chip (needs a companion C6 for a link)",
        ),
        Device(
            "pizero2w",
            "Raspberry Pi Zero 2 W",
            True,
            mass_g=11.0,
            power_w=2.9,  # 580 mA at 5 V under stress
            idle_power_w=1.4,
            ram_mb=400.0,
            classical_factor=45.0 / ARUCO_VGA_ESP32_MS,  # ArUco VGA ~45 ms (Pi 3 class) [E]
            dl_framework="ncnn (CPU, 4 cores)",
            dl_ms_per_gflop={"pico": 318.0, "yolo11n": 318.0},  # see the header
            dl_overhead_ms=20.0,  # [E] C++ pre/post-processing incl. the resize
            dl_includes_resize=True,
        ),
    )
}


def device_from_compute(cfg: ComputeConfig, onboard: bool) -> Device:
    """A profile's computer (Pi 5 + Hailo, Jetson, the ground PC...) from its benchmarks."""
    if cfg.device:
        check_device(cfg)
        return DEVICES[cfg.device]
    b = cfg.benchmarks
    if "aruco_vga_ms" not in b:
        raise ConfigError(
            f"compute {cfg.name!r}: benchmarks need aruco_vga_ms (ms per 640x480 frame; it "
            f"prices classical CV) - or set compute.device to one of {', '.join(DEVICES)}"
        )
    dl = {}
    fixed = b.get("dl_fixed_ms", DL_FIXED_MS_DEFAULT)
    if "yolo11n_640_ms" in b:
        # The benchmark is the whole frame: only what is left after the fixed part scales
        # with the network (it was all scaled, then 1.5 ms added on top: yolo11n came out
        # 31.5 ms on a board measured at 30, and a tiny model at 3 ms where ~12 is real).
        k = max(b["yolo11n_640_ms"] - fixed, 0.0) / YOLO11N_640_GFLOPS
        dl = {"pico": k, "yolo11n": k}
    return Device(
        "profile",
        cfg.name,
        onboard,
        cfg.mass_g,
        cfg.power_w,
        cfg.idle_w,
        ram_mb=4000.0,
        classical_factor=b["aruco_vga_ms"] / ARUCO_VGA_ESP32_MS,
        dl_framework="from the profile's yolo11n benchmark" if dl else None,
        dl_ms_per_gflop=dl,
        dl_overhead_ms=fixed if dl else 0.0,
    )


def check_device(cfg: ComputeConfig) -> None:
    """A compute section naming a catalogue board: a known one, and no benchmarks of its
    own (the board's timing model would silently override them)."""
    if cfg.device not in DEVICES:
        raise ConfigError(
            f"compute.device {cfg.device!r}: choose from {', '.join(DEVICES)} "
            "(or leave it out and give benchmarks)"
        )
    if cfg.benchmarks:
        raise ConfigError(
            f"compute.device {cfg.device!r} brings its own timing: remove compute.benchmarks "
            "(or remove device to use your measured benchmarks)"
        )


def compute_for(dev: Device) -> ComputeConfig:
    """A profile compute section for a catalogue board (to put it on a drone)."""
    return ComputeConfig(
        name=dev.name,
        mass_g=dev.mass_g,
        power_w=dev.power_w,
        idle_power_w=dev.idle_power_w,
        device=dev.key,
    )


@dataclass(frozen=True)
class ModelFit:
    fits: bool
    need_mb: float
    have_mb: float
    why: str = ""


def model_memory_mb(params: int, input_pixels: int, width: float) -> float:
    """int8 weights + the largest activations. ESP-DL reports 6 MB of working memory for
    yolo11n (width 0.25) at 640x640; activations scale with input pixels and width."""
    act = 6.0 * input_pixels / (640 * 640) * width / 0.25
    return params / 1e6 + act


def fits(dev: Device, params: int, input_pixels: int, width: float) -> ModelFit:
    need = model_memory_mb(params, input_pixels, width)
    if dev.dl_framework is None:
        return ModelFit(False, need, dev.ram_mb, "no neural-network runtime")
    ok = need <= dev.ram_mb
    return ModelFit(ok, need, dev.ram_mb, "" if ok else "model + activations exceed the RAM")


def fps(ms: float) -> float:
    return 1000.0 / ms if ms > 0 else math.inf


CV_ON = ("profile", "ground", *DEVICES)


def with_cv_on(cfg, where: str):
    """The profile with its vision moved: "profile" (as it is), "ground" (the PC over the
    link, no onboard computer) or a catalogue board as the vision computer, in place of the
    profile's own if it has one (on a drone without one: added; the
    two-board setup: the flight controller stays as it is, the camera moves to the vision
    board, which sends the result to the FC over UART)."""
    import dataclasses

    if where == "profile":
        return cfg
    if where == "ground":
        return dataclasses.replace(cfg, compute=None)
    if where not in DEVICES:
        raise ValueError(f"--cv-on {where!r}: choose from {', '.join(CV_ON)}")
    return dataclasses.replace(cfg, compute=compute_for(DEVICES[where]))
