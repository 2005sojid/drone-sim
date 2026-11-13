"""Drone classes for autonomous work, and the least computer each one needs.

A class is a drone shape with a job: what it carries, how fast it must fly, what it must
see on its own. For every candidate computer the report says, from published timings
(``catalog``) and the drone's own physics (``requirements``, the flight-time calculator,
a simulated hover for the sway):

* whether it can do each job (land on a marker, stop for an obstacle at its cruise speed,
  see people before descending, hold a grasp point) and with which model;
* what the computer costs in flight time and thrust-to-weight;
* the cheapest computer on board that does every job: the class's minimum (a
  ground PC over Wi-Fi is shown apart: with it the drone is blind once the link drops).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from functools import lru_cache

from drone_sim.autonomy import catalog as cat
from drone_sim.autonomy import requirements as req
from drone_sim.config import ComponentConfig, ComputeConfig, DroneConfig

LAND_PERIOD_S = 0.5  # missions/precision_landing: two results within lost_hold_s (1 s)
LLM_PROMPT, LLM_ANSWER, LLM_MAX_S = 200, 40, 5.0  # a command in, a short plan out [E]
MIN_TW = 1.4  # the constructor fails a drone below this (no margin to stay level)
# A hexa that loses a motor flies on four (PX4): it held its height with 4/6 of its
# thrust at 1.33 times its weight (tests/test_motor_failure.py); ask for 1.3.
MOTOR_OUT_TW = 1.3


@dataclass(frozen=True)
class DroneClass:
    key: str
    name: str
    uses: str
    profile: str  # a drone profile, or "build:<name>"
    boards: tuple[str, ...]  # candidate computers (catalog.BOARDS)
    jobs: tuple[str, ...]  # of JOBS
    payload_g: float = 0.0
    cruise_mps: float = 0.0  # "avoid": the speed it must be able to stop from
    survey_m: float = 0.0  # "people": the height it checks the ground from
    grasp_tol_m: float = 0.0  # "grasp": half the gripper's free opening around the object
    extra: tuple[ComponentConfig, ...] = ()  # sensors / arm the class adds to the profile


JOBS = {
    "land": "land on its dock's ArUco marker",
    "avoid": "stop for a person-sized obstacle at its cruise speed",
    "people": "see a person below before descending / dropping",
    "grasp": "keep a grasp point fresh enough for the gripper",
    "commands": "understand a typed command (small language model, < 5 s)",
}

CLASSES: dict[str, DroneClass] = {
    c.key: c
    for c in (
        DroneClass(
            "micro",
            "Indoor micro (34 g, 1S)",
            "indoor patrol and inventory flights between charges; a ceiling camera's eyes",
            "esp32_mini",
            ("ground", "esp32", "esp32s3", "esp32p4", "pizero2w"),
            ("land",),
        ),
        DroneClass(
            "small",
            "Small outdoor (0.8 kg, 3S)",
            "yard / greenhouse rounds, photos of plants, a camera that docks itself",
            "build:local_a2212_3s",
            ("ground", "esp32", "esp32s3", "esp32p4", "pizero2w", "pi5", "pi5_hailo8l"),
            ("land", "people", "avoid"),
            cruise_mps=3.0,
            survey_m=6.0,
        ),
        DroneClass(
            "mid",
            "Mid 450 mm (1.7 kg, 4S)",
            "inspection, mapping, carrying up to ~0.5 kg; learning autonomy",
            "quad450_jetson",
            ("pi5", "pi5_hailo8l", "pi5_hailo8", "rk3588", "orin_nano"),
            ("land", "people", "avoid", "commands"),
            payload_g=300,
            cruise_mps=5.0,
            survey_m=10.0,
        ),
        DroneClass(
            "arm",
            "Manipulator 450 mm with an arm (1.9 kg + 0.25 kg box, 4S)",
            "picking up small items (samples, parts) in calm or light air; flown in "
            "`drone-sim pick` "
            "with the arm's servos simulated (putting down: not yet)",
            "quad450_arm",
            ("pi5", "pi5_hailo8l", "pi5_hailo8", "rk3588", "orin_nano"),
            ("land", "grasp", "people", "commands"),
            payload_g=250,
            survey_m=8.0,
            grasp_tol_m=0.03,  # the claw's 130 mm opening round a 70 mm box
        ),
        DroneClass(
            "heavy",
            "Heavy-lift hexa (4.2 kg + 2 kg, 6S)",
            "delivering 1-3 kg (parts, samples, medicine) to a marked spot, spraying, "
            "lifting sensors; flies on four motors if one stops",
            "hexa_heavy_6s",
            ("pi5_hailo8l", "pi5_hailo8", "rk3588", "orin_nano", "orin_nx"),
            ("land", "people", "avoid", "commands"),
            payload_g=2000,
            cruise_mps=8.0,
            survey_m=15.0,
        ),
    )
}


# ---- one class on one board ------------------------------------------------------------


@dataclass
class JobResult:
    job: str
    ok: bool | None  # None: nothing published to judge by
    model: str = ""
    value: str = ""  # what it reaches (speed, height, latency)
    need: str = ""


@dataclass
class BoardResult:
    board: cat.Board
    tw: float
    flight_min: float
    motor_out_tw: float | None
    jobs: list[JobResult] = field(default_factory=list)

    @property
    def flies(self) -> bool:
        ok = self.tw >= MIN_TW
        return ok and (self.motor_out_tw is None or self.motor_out_tw >= MOTOR_OUT_TW)

    @property
    def does_all(self) -> bool:
        return self.flies and all(j.ok for j in self.jobs)


def config_with(cls: DroneClass, board: cat.Board) -> DroneConfig:
    """The class's drone carrying ``board`` (in place of its own computer) and its payload."""
    from drone_sim.missions.matrix import STREAMER, _airframe

    cfg = _airframe(cls.profile)
    comps = list(cfg.components) + list(cls.extra)
    if cls.payload_g:
        comps.append(ComponentConfig("payload", cls.payload_g))
    if board.key == "ground":
        if cfg.compute is not None or cls.profile.startswith("build:"):
            comps.append(STREAMER)  # a camera that streams to the PC
        return dataclasses.replace(cfg, compute=None, components=tuple(comps))
    compute = ComputeConfig(
        name=board.name,
        mass_g=board.mass_g,
        power_w=board.power_w,
        idle_power_w=board.idle_w,
        benchmarks={"aruco_vga_ms": cat.T[(board.key, "aruco")].ms},
    )
    return dataclasses.replace(cfg, compute=compute, components=tuple(comps))


def _vision_timing(cfg: DroneConfig, board: cat.Board, t: cat.Timing, cam) -> req.VisionTiming:
    fps = cam.fps if board.key != "ground" else min(cam.fps, cfg.link.video_fps)
    period = max(t.ms / 1000.0, 1.0 / fps)
    latency = cam.pipeline_latency_ms / 1000.0 + t.ms / 1000.0
    if board.key == "ground":
        latency += (cfg.link.video_latency_ms + cfg.link.command_latency_ms) / 1000.0
    return req.VisionTiming(period, latency)


def _models(board: str, tasks: tuple[str, ...]):
    for m in cat.MODELS.values():
        if m.task in tasks:
            t = cat.timing(board, m.key)
            if t is not None:
                yield m, t


def _best(jobname, board, cfg, tasks, cam, score, need_text, ok_if):
    best = None
    for m, t in _models(board.key, tasks):
        v = score(m, _vision_timing(cfg, board, t, cam))
        if best is None or v > best[0]:
            best = (v, m, t)
    if best is None:
        return JobResult(jobname, None, need=need_text, value="no published model")
    v, m, t = best
    return JobResult(jobname, ok_if(v), f"{m.name} ({t.ms:.0f} ms, {t.tag})", v, need_text)


def evaluate(cls: DroneClass, board_key: str, sway_mps: float | None = None) -> BoardResult:
    from drone_sim.calc import analyze

    board = cat.BOARDS[board_key]
    cfg = config_with(cls, board)
    perf = analyze(cfg)
    n = cfg.motor_count
    # Flying on after a motor stops: a hexa keeps four (PX4 stops the opposite one too).
    mo = perf.thrust_to_weight * (n - 2) / n if n == 6 else None
    out = BoardResult(board, perf.thrust_to_weight, perf.flight_time_min, mo)
    fwd = cfg.camera
    down = cfg.landing_camera or cfg.camera
    for job in cls.jobs:
        if job == "land":
            t = cat.timing(board.key, "aruco")  # 640x480; it scales with the pixels
            w, h = down.resolution
            t = dataclasses.replace(t, ms=t.ms * w * h / (640 * 480))
            vt = _vision_timing(cfg, board, t, down)
            out.jobs.append(JobResult(job, vt.period_s <= LAND_PERIOD_S, f"ArUco ({t.ms:.0f} ms)",
                                      f"a result every {vt.period_s:.2f} s",
                                      f"<= {LAND_PERIOD_S} s"))  # fmt: skip
        elif job == "avoid":
            tilt = cfg.fc.max_angle_deg

            def speed(m, vt, cam=fwd, tilt=tilt):
                rng = req.detection_range_m(req.PERSON_WIDTH_M, m.input_px, cam.fov_deg)
                return req.max_safe_speed(rng, vt, tilt)

            r = _best(job, board, cfg, ("detect",), fwd, speed, f">= {cls.cruise_mps:g} m/s",
                      lambda v: v >= cls.cruise_mps)  # fmt: skip
            if isinstance(r.value, float):
                r.value = f"stops from {r.value:.1f} m/s"
            out.jobs.append(r)
        elif job == "people":

            def height(m, vt, cam=down):
                h = req.max_survey_height_m(m.input_px, cam.fov_deg)
                return h if vt.period_s <= 1.0 else 0.0  # at least once a second

            r = _best(job, board, cfg, ("detect",), down, height, f">= {cls.survey_m:g} m",
                      lambda v: v >= cls.survey_m)  # fmt: skip
            if isinstance(r.value, float):
                r.value = f"sees people from {r.value:.0f} m"
            out.jobs.append(r)
        elif job == "grasp":
            sway = sway_mps if sway_mps is not None else hover_sway(cls.profile)
            limit = req.grasp_latency_limit_s(cls.grasp_tol_m, sway)

            def fresh(m, vt):
                return -(vt.period_s + vt.latency_s)  # the newer the better

            r = _best(job, board, cfg, ("detect", "pose", "segment"), down, fresh,
                      f"<= {limit * 1000:.0f} ms (sway {sway * 100:.0f} cm/s)",
                      lambda v, limit=limit: -v <= limit)  # fmt: skip
            if isinstance(r.value, float):
                r.value = f"{-r.value * 1000:.0f} ms old at worst"
            out.jobs.append(r)
        elif job == "commands":
            out.jobs.append(_commands(board.key))
    return out


def _commands(board: str) -> JobResult:
    """The largest language model that answers within LLM_MAX_S; else the quickest."""
    need = f"<= {LLM_MAX_S:g} s"
    timed = []
    for m in cat.MODELS.values():
        lt = cat.llm_timing(board, m.key) if m.task == "llm" else None
        if lt is not None:
            pre = LLM_PROMPT / lt.prefill_tps if lt.prefill_tps else 0.0
            timed.append((pre + LLM_ANSWER / lt.decode_tps, m, lt))
    if not timed:
        return JobResult("commands", None, value="no published model", need=need)
    fit = [x for x in timed if x[0] <= LLM_MAX_S]
    s, m, lt = max(fit, key=lambda x: x[1].params_m or 0) if fit else min(timed, key=lambda x: x[0])
    note = "" if lt.prefill_tps else " + prompt (not published)"
    if lt.engine == "cpu":  # all cores busy for seconds: vision stalls meanwhile
        note += "; on the CPU: ask while hovering"
    return JobResult("commands", s <= LLM_MAX_S, m.name, f"{s:.1f} s{note}", need)


@lru_cache(maxsize=16)
def hover_sway(profile: str, wind_mps: float = 2.0, seconds: float = 20.0) -> float:
    """RMS horizontal speed of the drone holding position in a gusty ``wind_mps`` with its
    real sensors: how fast a grasp point slides away from where the camera last saw it."""
    from drone_sim.fc.controller import FlightMode, Sticks
    from drone_sim.missions.matrix import _airframe
    from drone_sim.physics.wind import WindConfig
    from drone_sim.vehicle import Vehicle

    cfg = _airframe(profile)
    wind = WindConfig(speed_mps=wind_mps, direction_deg=30.0, gust_mps=0.25 * wind_mps)
    v = Vehicle(cfg, wind=wind, sensors="realistic", seed=5)
    v.set_sticks(Sticks(throttle=0.5))
    v.takeoff(2.0)
    while v.state.time < 6.0:
        v.step()
    v.set_mode(FlightMode.LOITER)
    sq, n = 0.0, 0
    while v.state.time < 6.0 + seconds:
        v.step()
        vx, vy = v.state.velocity[:2]
        sq += vx * vx + vy * vy
        n += 1
    return math.sqrt(sq / max(n, 1))


def minimum(
    cls: DroneClass, results: list[BoardResult], onboard: bool = True
) -> BoardResult | None:
    """The cheapest board that does every job and still flies well. On board by default:
    a drone whose eyes are a ground PC is not autonomous, it is blind once the link drops
    (``onboard=False`` lets the ground PC in, at no cost)."""
    ok = [r for r in results if r.does_all and (not onboard or r.board.key != "ground")]
    return min(ok, key=lambda r: r.board.price_usd or 0.0) if ok else None


def report(keys=None, lang: str = "en") -> str:
    lines = []
    for key in keys or CLASSES:
        cls = CLASSES[key]
        lines += ["", f"== {cls.name} ==", f"   for: {cls.uses}",
                  "   must: " + "; ".join(JOBS[j] for j in cls.jobs)]  # fmt: skip
        if cls.payload_g:
            lines.append(f"   payload: {cls.payload_g / 1000:g} kg")
        results = [evaluate(cls, b) for b in cls.boards]
        for r in results:
            price = f"${r.board.price_usd:.0f}" if r.board.price_usd else "-"
            mo = f", on 4 motors {r.motor_out_tw:.2f}" if r.motor_out_tw is not None else ""
            fly = "" if r.flies else "  ** too heavy **"
            lines.append(f"   {r.board.name} ({price}, {r.board.mass_g:.0f} g, "
                         f"{r.board.power_w:g} W): T/W {r.tw:.2f}{mo}, "
                         f"{r.flight_min:.1f} min{fly}")  # fmt: skip
            for j in r.jobs:
                mark = {True: "ok ", False: "NO ", None: " ? "}[j.ok]
                lines.append(f"      {mark} {j.job:8s} {j.value:32s} need {j.need:24s} {j.model}")
        best = minimum(cls, results)
        lines.append("   minimum on board: " + (f"{best.board.name}" if best else "none of these"))
        linked = minimum(cls, results, onboard=False)
        if linked is not None and linked.board.key == "ground":
            lines.append(f"   or, while the Wi-Fi link holds: {linked.board.name} "
                         "(not autonomous: blind once the link drops)")  # fmt: skip
    return "\n".join(lines)
