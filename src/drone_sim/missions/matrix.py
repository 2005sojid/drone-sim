"""Many landings over combinations of hardware: which is the least that lands well enough?

A cell is one combination: an airframe (a profile, or a build from ``builds/``), the
computer that runs the vision, the detector, the down camera, the position sensor and the
wind. Each cell is flown ``runs`` times with different seeds (the pad's GPS error, sensor
errors, link losses, gusts, wind direction), and the misses are counted against landing
tolerances: a dock that centres the drone mechanically forgives more than fixed contacts.

Ten landings per cell are not enough for this: on ``esp32_mini`` with ArUco, seeds 10-19
give a median of 4 cm and seeds 100-139 give 6 cm (90 % within 8 vs 12 cm). So a cell has
50 runs by default, and every share comes with its 95 % interval.

Repeatability: the same cell and seed fly the same landing, with one exception. MuJoCo's
OpenGL render is not always bit-exact: about one frame in 400, with the scene identical to
the last bit, a couple of pixels come out 1 level apart, and which frame depends on the
process (its memory layout; PYTHONHASHSEED changes it). ArUco and the classical detectors
do not see that; a YOLO model does, and from there the flight diverges. So a YOLO cell is
repeatable as statistics (two runs of the same 50 seeds: medians within ~0.5 cm), not
landing by landing.
"""

from __future__ import annotations

import csv
import dataclasses
import math
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from drone_sim.config import CameraConfig, ComponentConfig, DroneConfig

# Landing tolerances (cm). What a dock needs depends on its design; see docs/hardware-matrix.md.
TOLERANCES_CM = (3, 5, 10, 15, 25)

# Down cameras a home build can use. "profile" keeps the profile's own.
CAMERAS: dict[str, CameraConfig] = {
    # The stock ESP32-CAM / XIAO module: OV2640 with its ~66 deg lens, read at QVGA.
    "ov2640": CameraConfig(
        name="OV2640, stock lens (66 deg)",
        mass_g=2.0,
        tilt_deg=-90.0,
        fov_deg=66.0,
        resolution=(320, 240),
        power_w=0.4,
        fps=15.0,
        exposure_ms=15.0,
        noise_std=4.0,
        distortion_k1=-0.05,
        pipeline_latency_ms=40.0,
    ),
    # The same sensor with a wide lens (sold as "120 deg" for the same boards, ~1-3 USD
    # more). The lens model here is a pinhole with one barrel term, which cannot bend as
    # much as a real wide lens: 110 deg is the widest it holds without the image corners
    # running out of rays. It also spreads the pixels more evenly than a real wide lens,
    # which packs more of them into the centre, so a pad looks smaller here than it would:
    # the wide camera's detection range is, if anything, underestimated.
    "ov2640_wide": CameraConfig(
        name="OV2640, wide lens (110 deg)",
        mass_g=3.0,
        tilt_deg=-90.0,
        fov_deg=110.0,
        resolution=(320, 240),
        power_w=0.4,
        fps=15.0,
        exposure_ms=15.0,
        noise_std=4.0,
        distortion_k1=-0.05,
        pipeline_latency_ms=40.0,
    ),
}

# Position sensors: (velocity source, rangefinder range m, parts added to the drone).
POSITION: dict[str, tuple[str, float, tuple[ComponentConfig, ...]]] = {
    "gps": ("gps", 0.0, (ComponentConfig("GPS module (M8N / M10 class)", 10.0, 0.3),)),
    "flow": (
        "flow",
        4.0,
        (
            ComponentConfig("optical-flow sensor (PMW3901 class)", 1.0, 0.15),
            ComponentConfig("ToF rangefinder (VL53L1X class)", 1.0, 0.1),
        ),
    ),
}

# The board that streams the camera to the PC when a build's own flight controller has no
# camera port (an ESP32 DevKit): an ESP32-CAM, streaming only.
STREAMER = ComponentConfig("ESP32-CAM (camera -> Wi-Fi stream to the PC)", 10.0, 0.7)

BUILD_PREFIX = "build:"

# What-ifs on the sensors, where published measurements say the defaults may be optimistic
# (docs/validation.md): the field changes applied on top of the cell's sensors.
SENSOR_VARIANTS: dict[str, dict[str, float]] = {
    "nominal": {},
    # The flow's velocity error is 0.02 + flow_noise_per_m x height (sensors/estimator.py).
    # BatDeck (arXiv 2412.10048, Table III, flow fused with the IMU, PMW3901 at 0.55 m):
    # mean squared error 0.001 on carpet -> ~0.032 m/s -> 0.022 per metre (the profiles'
    # 0.03-0.04 give 0.037-0.042 m/s there: a little pessimistic) ...
    "flow_measured": {"flow_noise_per_m": 0.022},
    # ... and 0.082 on a plain table -> ~0.29 m/s -> 0.5 per metre: a low-texture surface.
    "flow_plain_floor": {"flow_noise_per_m": 0.5},
    # VL53L1X long mode, white target: 3.6 m in the dark, 1.66 m at 50 kcps ambient,
    # 0.73 m at 200 kcps (ST DS12385): outdoors the rangefinder gives out low.
    "tof_daylight": {"rangefinder_max_m": 1.6},
    "tof_sun": {"rangefinder_max_m": 0.7},
}


@dataclass(frozen=True)
class Cell:
    airframe: str  # profile name / path, or "build:<name in builds/>"
    cv_on: str = "profile"  # "profile", "ground" or a board in companion.devices.DEVICES
    detector: str = "aruco"
    camera: str = "profile"  # "profile" or a key of CAMERAS
    position: str = "profile"  # "profile" or a key of POSITION
    wind_mps: float = 0.0
    sensors: str = "nominal"  # a key of SENSOR_VARIANTS

    @property
    def label(self) -> str:
        return (
            f"{self.airframe} | cv {self.cv_on} | {self.detector} | cam {self.camera} | "
            f"pos {self.position} | wind {self.wind_mps:g} | sensors {self.sensors}"
        )


@lru_cache(maxsize=8)
def _airframe(name: str) -> DroneConfig:
    if name.startswith(BUILD_PREFIX):
        from drone_sim.build import assemble, load_build

        return assemble(load_build(name[len(BUILD_PREFIX) :])).profile()
    from drone_sim.config import load_profile

    return load_profile(name)


def cell_config(cell: Cell) -> DroneConfig:
    """The profile a cell flies: the airframe with its camera, position sensor and vision
    computer replaced, and their mass and power added."""
    from drone_sim.companion.devices import with_cv_on

    cfg = _airframe(cell.airframe)
    build = cell.airframe.startswith(BUILD_PREFIX)
    if build and "profile" in (cell.cv_on, cell.position):
        # a build has no vision computer and no velocity sensor of its own: say which
        raise ValueError(
            f"{cell.airframe}: a build needs cv_on (ground or a board) and position "
            f"({', '.join(POSITION)}), not 'profile'"
        )
    camera = cell.camera
    if camera == "profile" and build:
        camera = "ov2640"  # a build has no camera of its own
    if camera != "profile":
        if camera not in CAMERAS:
            raise ValueError(f"camera {camera!r}: choose from profile, {', '.join(CAMERAS)}")
        cam = CAMERAS[camera]
        if cfg.down_camera is not None:
            cfg = dataclasses.replace(cfg, down_camera=cam)
        elif cfg.camera.tilt_deg <= -60 or build:
            cfg = dataclasses.replace(cfg, camera=cam)
        else:  # keep a forward camera; add a down one
            cfg = dataclasses.replace(cfg, down_camera=cam)
    if cell.position != "profile":
        if cell.position not in POSITION:
            raise ValueError(
                f"position {cell.position!r}: choose from profile, {', '.join(POSITION)}"
            )
        source, range_m, parts = POSITION[cell.position]
        sensors = dataclasses.replace(
            cfg.sensors,
            velocity_source=source,
            rangefinder_max_m=max(cfg.sensors.rangefinder_max_m, range_m),
        )
        if cfg.sensors.velocity_source != source:
            cfg = dataclasses.replace(cfg, components=cfg.components + parts)
        cfg = dataclasses.replace(cfg, sensors=sensors)
    if cell.sensors not in SENSOR_VARIANTS:
        raise ValueError(f"sensors {cell.sensors!r}: choose from {', '.join(SENSOR_VARIANTS)}")
    tweak = SENSOR_VARIANTS[cell.sensors]
    if tweak:
        if "rangefinder_max_m" in tweak and cfg.sensors.rangefinder_max_m <= 0:
            tweak = {k: v for k, v in tweak.items() if k != "rangefinder_max_m"}
        cfg = dataclasses.replace(cfg, sensors=dataclasses.replace(cfg.sensors, **tweak))
    if cell.cv_on == "ground" and build:
        cfg = dataclasses.replace(cfg, components=(*cfg.components, STREAMER))
    return with_cv_on(cfg, cell.cv_on)


def wind_direction(seed: int) -> float:
    """A different wind direction for every run, the same for a seed in every cell."""
    return (seed * 137.508) % 360.0  # golden angle: evenly spread over a few runs


def fly(cell: Cell, seed: int, max_time: float = 150.0) -> dict:
    """One landing of a cell; a flat row for the CSV."""
    from drone_sim.calc import analyze
    from drone_sim.missions.precision_landing import run_landing
    from drone_sim.physics.wind import WindConfig
    from drone_sim.vehicle import Vehicle

    cfg = cell_config(cell)
    perf = analyze(cfg)
    wind = WindConfig(
        speed_mps=cell.wind_mps,
        direction_deg=wind_direction(seed),
        gust_mps=0.25 * cell.wind_mps,
    )
    row = dataclasses.asdict(cell) | {
        "seed": seed,
        "mass_g": round(cfg.mass_kg * 1000, 1),
        "thrust_to_weight": round(perf.thrust_to_weight, 2),
    }
    try:
        vehicle = Vehicle(cfg, wind=wind, sensors="realistic", seed=seed)
        r = run_landing(vehicle, seed=seed, max_time=max_time, detector=cell.detector)
    except Exception as e:  # a combination that cannot even start (no fit, no camera...)
        return row | {"phase": "ERROR", "landed": False, "error_cm": "", "note": str(e)[:200]}
    return row | {
        "phase": r.phase.value,
        "landed": r.landed,
        "error_cm": "" if r.error_m is None else round(r.error_m * 100, 2),
        "flight_time_s": round(r.flight_time_s, 1),
        "energy_mah": round(r.energy_mah, 1),
        "detections": r.detections,
        "frames": r.frames,
        "retries": r.retries,
        "losses": r.losses,
        "max_latency_ms": round(r.max_latency_s * 1000),
        "note": "",
    }


def _one_thread() -> None:
    """Each worker process uses one thread for OpenCV (and its DNN, which runs YOLO): the
    processes already fill the CPU. The results do not depend on it: every time on the
    simulated drone comes from the board's timing model, not from the PC's clock."""
    import cv2

    cv2.setNumThreads(1)


def _fly_task(args: tuple[Cell, int, float]) -> dict:
    return fly(*args)


def run(
    cells: Iterable[Cell],
    runs: int = 50,
    seed0: int = 1000,
    jobs: int | None = None,
    out: Path | None = None,
    on_row: Callable[[dict], None] | None = None,
    max_time: float = 150.0,
) -> list[dict]:
    """Fly every cell ``runs`` times (seeds seed0..seed0+runs-1, the same in every cell, so
    cells differ only in hardware). Rows are appended to ``out`` as they come, and a cell
    already flown in ``out`` is not flown again (a long matrix can be resumed; a row that
    could not even start, phase ERROR, counts as flown: fix the cause and use a new file).
    Returns the rows of these cells and seeds, old and new."""
    cells = list(cells)
    done: set[tuple] = set()
    rows: list[dict] = []
    if out is not None and out.exists():
        _drop_partial_line(out)
        with out.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            missing = [f for f in FIELDS if f not in (reader.fieldnames or FIELDS)]
            if missing:  # appending under an old header would shift the columns
                raise ValueError(
                    f"{out} has no column(s) {', '.join(missing)} (written by an older "
                    "version): give a new file"
                )
            for r in reader:
                rows.append(r)
                done.add((_cell_of(r), int(r["seed"])))
    tasks = [
        (c, seed0 + i, max_time) for c in cells for i in range(runs) if (c, seed0 + i) not in done
    ]
    jobs = jobs or max(1, min(16, (os.cpu_count() or 2) // 2))
    writer = fh = None
    try:
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            new = not out.exists() or out.stat().st_size == 0
            fh = out.open("a", newline="", encoding="utf-8")
            writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
        if jobs == 1:
            results = (_fly_task(t) for t in tasks)
            for row in results:
                _keep(row, rows, writer, fh, on_row)
        else:
            with ProcessPoolExecutor(max_workers=jobs, initializer=_one_thread) as pool:
                futures = [pool.submit(_fly_task, t) for t in tasks]
                for f in as_completed(futures):
                    _keep(f.result(), rows, writer, fh, on_row)
    finally:
        if fh is not None:
            fh.close()
    return select(rows, cells, runs, seed0)


def _drop_partial_line(path: Path) -> None:
    """A run killed mid-write leaves a last line without its newline: cut it off (that
    landing is flown again) rather than append the next row to it."""
    data = path.read_bytes()
    newline = b"\n"
    if data and not data.endswith(newline):
        path.write_bytes(data[: data.rfind(newline) + 1])


def select(rows: Iterable[dict], cells: Iterable[Cell], runs: int, seed0: int) -> list[dict]:
    """The rows of these cells with seeds seed0..seed0+runs-1: a CSV can hold more (other
    presets, other seeds), and counting them would change what a share means."""
    want = set(cells)
    seeds = range(seed0, seed0 + runs)
    return [r for r in rows if int(r["seed"]) in seeds and _cell_of(r) in want]


FIELDS = [
    "airframe", "cv_on", "detector", "camera", "position", "wind_mps", "sensors", "seed",
    "mass_g",
    "thrust_to_weight", "phase", "landed", "error_cm", "flight_time_s", "energy_mah",
    "detections", "frames", "retries", "losses", "max_latency_ms", "note",
]  # fmt: skip


def _keep(row, rows, writer, fh, on_row) -> None:
    rows.append(row)
    if writer is not None:
        writer.writerow(row)
        fh.flush()
    if on_row is not None:
        on_row(row)


def _cell_of(row: dict) -> Cell:
    return Cell(
        airframe=row["airframe"],
        cv_on=row["cv_on"],
        detector=row["detector"],
        camera=row["camera"],
        position=row["position"],
        wind_mps=float(row["wind_mps"]),
        sensors=row.get("sensors") or "nominal",
    )


# ---- statistics ---------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval of a share k/n (Wilson: sensible at 0/n and n/n, unlike k/n +- 2 SE)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _truthy(v) -> bool:
    return v is True or str(v).lower() == "true"


@dataclass
class CellStats:
    cell: Cell
    n: int
    landed: int
    crashed: int
    errors: list[float]  # cm, landed runs only
    within: dict[int, int]  # tolerance cm -> landed within it
    mass_g: float
    thrust_to_weight: float
    mean_time_s: float
    notes: list[str] = field(default_factory=list)

    def share(self, tol_cm: int) -> float:
        return self.within[tol_cm] / self.n if self.n else 0.0

    def interval(self, tol_cm: int) -> tuple[float, float]:
        return wilson(self.within[tol_cm], self.n)

    def percentile(self, q: float) -> float | None:
        """q-th percentile of the miss over ALL runs; a run that did not land counts as an
        infinite miss (it is not a landing on the dock)."""
        if not self.n:
            return None
        xs = sorted(self.errors) + [math.inf] * (self.n - len(self.errors))
        k = min(len(xs) - 1, max(0, math.ceil(q / 100 * len(xs)) - 1))
        return xs[k]

    def meets(self, tol_cm: int, share: float = 0.95) -> bool:
        """Lands within ``tol_cm`` in at least ``share`` of the runs, with 95 % confidence
        not far below: the interval's lower end at least share - 10 points (48 of 50 for
        95 %)."""
        lo, _ = self.interval(tol_cm)
        return self.share(tol_cm) >= share and lo >= share - 0.10


def summarize(rows: Iterable[dict]) -> list[CellStats]:
    by_cell: dict[Cell, list[dict]] = {}
    for r in rows:
        by_cell.setdefault(_cell_of(r), []).append(r)
    out = []
    for cell, rs in by_cell.items():
        errs = [float(r["error_cm"]) for r in rs if _truthy(r["landed"]) and r["error_cm"] != ""]
        times = [float(r["flight_time_s"]) for r in rs if r.get("flight_time_s") not in ("", None)]
        out.append(
            CellStats(
                cell=cell,
                n=len(rs),
                landed=len(errs),
                crashed=sum(r["phase"] == "CRASHED" for r in rs),
                errors=errs,
                within={t: sum(e <= t for e in errs) for t in TOLERANCES_CM},
                mass_g=float(rs[0]["mass_g"]),
                thrust_to_weight=float(rs[0]["thrust_to_weight"]),
                mean_time_s=sum(times) / len(times) if times else 0.0,
                notes=sorted({r["note"] for r in rs if r.get("note")}),
            )
        )
    return out


def format_table(stats: list[CellStats]) -> str:
    """A Markdown table, one row per cell."""
    head = (
        "| Airframe | Vision on | Detector | Camera | Position | Sensors | Wind | n | "
        + " | ".join(f"<={t} cm" for t in TOLERANCES_CM)
        + " | Median | 90 % | Mass | T/W |"
    )
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for s in stats:
        c = s.cell
        p50, p90 = s.percentile(50), s.percentile(90)

        def cm(x):
            return "-" if x is None or math.isinf(x) else f"{x:.0f} cm"

        shares = [f"{s.share(t) * 100:.0f} %" for t in TOLERANCES_CM]
        lines.append(
            f"| {c.airframe} | {c.cv_on} | {c.detector} | {c.camera} | {c.position} | "
            f"{c.sensors} | {c.wind_mps:g} | {s.n} | "
            + " | ".join(shares)
            + f" | {cm(p50)} | {cm(p90)} | {s.mass_g:.0f} g | {s.thrust_to_weight:.1f} |"
        )
    return "\n".join(lines)


# ---- presets ------------------------------------------------------------------------------

BOARDS = ("ground", "esp32", "esp32s3", "esp32p4", "pizero2w")
DETECTORS = ("aruco", "classic-threshold", "yolo-pico")
WINDS = (0.0, 3.0, 5.0)


def preset(name: str) -> list[Cell]:
    """``micro``: the 1S micro (esp32_mini). ``local``: the 3S A2212 build from shop parts
    (builds/local_a2212_3s.yaml), with GPS or optical flow. ``sensors``: the micro with
    the flow / rangefinder what-ifs. ``smoke``: a few cells, to check that everything
    runs."""
    if name == "micro":
        return [
            Cell("esp32_mini", b, d, cam, "profile", w)
            for b in BOARDS
            for d in DETECTORS
            for cam in ("profile", "ov2640_wide")
            for w in WINDS
        ]
    if name == "local":
        return [
            Cell(BUILD_PREFIX + "local_a2212_3s", b, d, cam, pos, w)
            for b in BOARDS
            for d in DETECTORS
            for cam in ("ov2640", "ov2640_wide")
            for pos in ("gps", "flow")
            for w in WINDS
        ]
    if name == "sensors":  # the micro's flow / ToF what-ifs, ArUco and YOLO, calm and 3 m/s
        return [
            Cell("esp32_mini", b, d, "profile", "profile", w, v)
            for v in SENSOR_VARIANTS
            for b in ("ground", "esp32s3")
            for d in ("aruco", "yolo-pico")
            for w in (0.0, 3.0)
        ]
    if name == "smoke":
        return [
            Cell("esp32_mini", "ground", "aruco"),
            Cell("esp32_mini", "esp32s3", "yolo-pico", "ov2640_wide", wind_mps=3.0),
            Cell(BUILD_PREFIX + "local_a2212_3s", "esp32", "classic-threshold", "ov2640", "gps"),
            Cell(BUILD_PREFIX + "local_a2212_3s", "ground", "aruco", "ov2640_wide", "flow"),
            Cell("esp32_mini", "pizero2w", "aruco"),
        ]
    raise ValueError(f"preset {name!r}: choose from micro, local, sensors, smoke")
