"""Command line: ``drone-sim fly | land | info | build | profiles | joystick``."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

from drone_sim.config import ConfigError, list_profiles, load_profile
from drone_sim.fc.controller import FlightMode

DEFAULT_PROFILE = "quad5_pi5_hailo"
FLY_MODES = {
    "auto": None,
    "loiter": FlightMode.LOITER,
    "althold": FlightMode.ALT_HOLD,
    "angle": FlightMode.ANGLE,
    "acro": FlightMode.ACRO,
}


def _size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1280x720") from None
    return w, h


def _wind(args: argparse.Namespace):
    from drone_sim.physics.wind import WindConfig

    gust = args.gust if args.gust is not None else 0.25 * args.wind
    return WindConfig(speed_mps=args.wind, direction_deg=args.wind_dir, gust_mps=gust)


def _describe(cfg) -> None:
    from drone_sim.calc import analyze

    perf = analyze(cfg)
    print(
        f"{cfg.name}: {cfg.mass_kg * 1000:.0f} g, thrust/weight {perf.thrust_to_weight:.1f}, "
        f"hover {perf.hover_throttle * 100:.0f} %, ~{perf.flight_time_min:.1f} min"
    )
    for w in perf.warnings:
        print(f"  ! {w}")


def _quality_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--quality",
        choices=["auto", "low", "medium", "high"],
        default="auto",
        help="window graphics; never changes the simulation or what the CV camera sees",
    )


def cmd_fly(args: argparse.Namespace) -> int:
    from drone_sim.app.app import AppOptions, FlightApp

    try:
        rc_link = _rc_link(args)
    except ValueError as e:
        print(f"radio: {e}")
        return 2
    model_error = None
    if args.fc_model_error:
        if not 0 < args.fc_model_error < 0.9:
            print("--fc-model-error: a fraction between 0 and 0.9, e.g. 0.15")
            return 2
        from drone_sim.fc.controller import ModelError

        model_error = ModelError.random(args.fc_model_error, args.seed)
        e = model_error
        print(f"FC model off: mass {e.mass:+.0%}, inertia {e.inertia:+.0%}, thrust {e.thrust:+.0%}")
    _describe(load_profile(args.profile))
    opts = AppOptions(
        profile=args.profile,
        input=args.input,
        rc_map=args.rc_map,
        mode=FLY_MODES[args.mode],
        size=args.size,
        quality=args.quality,
        view=args.view,
        inset=args.inset,
        script=args.script,
        headless=args.headless,
        duration=args.duration,
        record=args.record,
        record_fps=args.record_fps,
        record_scale=args.record_scale,
        screenshot=args.screenshot,
        wind=_wind(args),
        sensors=args.sensors,
        seed=args.seed,
        ambient_c=args.temp,
        mission=args.app,
        world=args.world,
        light=args.light,
        dock=None if args.dock == "none" else (args.dock or "strips_aligned"),
        rc_link=rc_link,
        model_error=model_error,
    )
    if args.light and not args.world:
        print("--light is the light of a --world; add --world (drone-sim world list)")
        return 2
    if args.dock and not args.world:
        print("--dock goes in a --world (the field has its own pads); add --world")
        return 2
    if args.world:
        from drone_sim.worlds import catalog

        try:  # a typo or a world not downloaded yet: say so before opening a window
            catalog.place(args.world, args.light, args.seed)
        except (ValueError, FileNotFoundError) as e:
            print(e)
            return 2
    FlightApp(opts).run()
    return 0


def cmd_land(args: argparse.Namespace) -> int:
    """Precision landing: one run in the window, or many headless runs with statistics."""
    import numpy as np

    from drone_sim.companion.devices import with_cv_on
    from drone_sim.missions.precision_landing import run_landing
    from drone_sim.vehicle import Vehicle

    cfg = with_cv_on(load_profile(args.profile), args.cv_on)
    _describe(cfg)
    _check_detector(cfg, args.detector)
    where = cfg.compute.name if cfg.compute is not None else f"the ground PC over {cfg.link.type}"
    print(f"looking for: {'ArUco marker' if args.detector == 'aruco' else 'helipad'} "
          f"with {args.detector}, on {where}")  # fmt: skip
    wind = _wind(args)
    print(
        f"wind {wind.speed_mps:.1f} m/s from {wind.direction_deg:.0f} deg, "
        f"gusts {wind.gust_mps:.1f} m/s | {args.temp:.0f} C | sensors {args.sensors}"
    )
    if args.runs == 1 and (not args.headless or args.record):
        from drone_sim.app.app import AppOptions, FlightApp

        FlightApp(
            AppOptions(
                profile=cfg,
                input="keyboard",
                size=args.size,
                quality=args.quality,
                view=args.view,
                headless=args.headless,
                record=args.record,
                record_fps=args.record_fps,
                record_scale=args.record_scale,
                wind=wind,
                sensors=args.sensors,
                seed=args.seed,
                ambient_c=args.temp,
                mission="precision-landing",
                detector=args.detector,
                mode=FlightMode.ALT_HOLD,  # as the headless runs, so the window shows them
                exit_when_done=True,
                duration=args.max_time,
            )
        ).run()
        return 0

    reports = []
    for i in range(args.runs):
        seed = args.seed + i
        vehicle = Vehicle(cfg, wind=wind, sensors=args.sensors, seed=seed, ambient_c=args.temp)
        r = run_landing(vehicle, seed=seed, max_time=args.max_time, detector=args.detector)
        reports.append(r)
        print(f"run {i + 1:3d} (seed {seed}): {r.summary()}")
        if args.verbose:
            for t, msg in r.log:
                print(f"        {t:6.1f} s  {msg}")
    if args.runs > 1:
        errs = np.array([r.error_m for r in reports if r.landed])
        ok = sum(r.success for r in reports)
        print(f"\n{cfg.name}: {ok}/{len(reports)} landed within 25 cm", end="")
        crashed = sum(r.phase.value == "CRASHED" for r in reports)
        print(f", {crashed} crashed" if crashed else "")
        if errs.size:
            print(
                f"  error  median {np.median(errs) * 100:.0f} cm, "
                f"90 % within {np.percentile(errs, 90) * 100:.0f} cm, "
                f"worst {errs.max() * 100:.0f} cm"
            )
        t = np.array([r.flight_time_s for r in reports])
        print(
            f"  time   mean {t.mean():.1f} s, energy mean "
            f"{np.mean([r.energy_mah for r in reports]):.0f} mAh"
        )
    if not any(r.landed for r in reports):  # so scripts/check.py's smoke landing can fail
        print("no run landed")
        return 3
    return 0


def cmd_matrix(args: argparse.Namespace) -> int:
    """Many landings over hardware combinations (missions/matrix.py)."""
    from pathlib import Path

    from drone_sim.missions import matrix

    out = Path(args.out)
    cells = [c for name in args.preset.split(",") for c in matrix.preset(name.strip())]
    if not args.summary:
        total = len(cells) * args.runs
        print(f"{len(cells)} combinations x {args.runs} landings = {total}, results -> {out}")
        n = [0]

        def progress(row):
            n[0] += 1
            if n[0] % 100 == 0:
                print(f"  {n[0]} landings done", flush=True)

        matrix.run(cells, runs=args.runs, seed0=args.seed, jobs=args.jobs, out=out, on_row=progress)
    import csv

    with out.open(newline="", encoding="utf-8") as fh:
        rows = matrix.select(csv.DictReader(fh), cells, args.runs, args.seed)
    order = {c: i for i, c in enumerate(cells)}
    stats = sorted(
        (s for s in matrix.summarize(rows) if s.cell in order), key=lambda s: order[s.cell]
    )
    print(matrix.format_table(stats))
    return 0


def cmd_dock(args: argparse.Namespace) -> int:
    """Fly back to a charging dock and land on it (missions/docking.py)."""
    import csv
    from pathlib import Path

    from drone_sim.missions import docking

    if args.sweep:
        args.runs = args.runs or 50
        cases = docking.SWEEP
        if args.cases:
            want = {c.strip() for c in args.cases.split(",")}
            unknown = want - {c.label for c in cases}
            if unknown:
                print(f"no such setup: {', '.join(sorted(unknown))}; the setups are: "
                      f"{', '.join(c.label for c in docking.SWEEP)}")  # fmt: skip
                return 2
            cases = tuple(c for c in cases if c.label in want)
        n = len(cases) * args.runs
        print(f"{len(cases)} setups x {args.runs} flights = {n}, results -> {args.out}")
        done = [0]

        def progress(_row):
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  {done[0]} flights done", flush=True)

        rows = docking.sweep(cases, args.runs, args.seed, args.jobs, progress)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "seed"), k))
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r["case"], r["seed"])))
        print(docking.format_sweep(rows, cases))
        errors = [r for r in rows if r.get("phase") == "ERROR"]
        if errors:  # a setup that could not fly is a bug, not a missed dock
            print(f"{len(errors)} flights could not start, e.g. {errors[0]['reason']}")
            return 1
        return 0
    if args.cases:
        print("--cases picks setups for --sweep; add --sweep")
        return 2
    if args.light and not args.world:
        print("--light is the light of a --world; add --world (drone-sim world list)")
        return 2
    args.runs = args.runs or 1
    case = docking.Case(
        "cli",
        args.airframe,
        args.dock,
        args.surface,
        args.draft,
        args.sun,
        args.friction,
        room_file=args.room or "",
        world=args.world or "",
        light=args.light or "",
    )
    try:  # a typo should say so, not fly and report "not charging"
        docking.check_case(case)
    except (ValueError, OSError) as e:
        print(e)
        return 2
    ok = errors = 0
    for i in range(args.runs):
        row = docking.fly_case(case, args.seed + i)
        if row.get("phase") == "ERROR":  # a bug, not a missed dock
            print(f"seed {row['seed']}: could not fly: {row['reason']}")
            errors += 1
            continue
        ok += bool(row["charging"])
        state = "CHARGING" if row["charging"] else "not charging"
        offset = row.get("offset_cm", "")
        print(f"seed {row['seed']}: {state} ({row['reason'] or row['phase']}), "
              f"{offset} cm from the landing point")  # fmt: skip
    if args.runs > 1:
        print(f"{ok}/{args.runs} charging")
    return 1 if errors else 0


def cmd_world(args: argparse.Namespace) -> int:
    """Textured worlds for testing computer vision (worlds/)."""
    import csv
    from pathlib import Path

    from drone_sim.worlds import catalog

    if args.action == "list":
        for w in catalog.WORLDS.values():
            ready = "ready" if catalog.is_ready(w) else f"not downloaded (~{w.download_mb} MB)"
            lights = ", ".join(catalog.lights_for(w.outdoor))
            print(f"{w.name:14} {w.title}; {ready}")
            print(f"{'':14} light: {lights}; {w.license}")
        return 0
    names = list(catalog.WORLDS) if not args.names or args.names == ["all"] else args.names
    unknown = [n for n in names if n not in catalog.WORLDS]
    if unknown:
        print(f"no such world: {', '.join(unknown)}; the worlds are: {', '.join(catalog.WORLDS)}")
        return 2
    if args.action == "fetch":
        needs_meshes = [n for n in names if catalog.world(n).kind == "mesh"]
        if needs_meshes:
            try:
                import collada  # noqa: F401  (the AWS house is COLLADA)
                import trimesh  # noqa: F401
            except ImportError:
                print(f"{', '.join(needs_meshes)}: the mesh loaders are not installed: "
                      'pip install -e ".[worlds]" (trimesh, pycollada)')  # fmt: skip
                return 2
        for n in names:
            print(f"{n}: {catalog.fetch(n, convert_again=args.convert_again)}")
        return 0
    from drone_sim.worlds import cvcheck

    missing = [n for n in names if not catalog.is_ready(catalog.world(n))]
    if missing:
        print(f"not downloaded: {', '.join(missing)}: drone-sim world fetch {' '.join(missing)}")
        return 2
    if args.patches < 1 or args.frames < 1:
        print("--patches and --frames must be at least 1")
        return 2
    wanted = [s.strip() for s in args.lights.split(",")] if args.lights else None
    scores = []
    for n in names:
        w = catalog.world(n)
        own = list(catalog.lights_for(w.outdoor))
        lights = own if wanted is None else [x for x in wanted if x in own]
        if not lights:
            print(f"{n}: skipped, its lights are {', '.join(own)}")
        for light in lights:
            for k in range(args.patches):
                s = cvcheck.check(n, light, args.airframe, frames=args.frames, seed=args.seed + k)
                scores.append(s)
    if not scores:
        print("nothing to check: no world has those lights")
        return 2
    rows = cvcheck.table(scores)
    print(cvcheck.format_table(rows))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    import cv2

    _, png = cv2.imencode(".png", cvcheck.contact_sheet(scores[:: args.patches]))
    sheet = Path(args.sheet)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.write_bytes(png.tobytes())
    print(f"results -> {out}, sample frames -> {args.sheet}")
    return 0


def cmd_floor_photo(args: argparse.Namespace) -> int:
    """A phone photo of the floor around a printed marker -> a top-down floor tile."""
    from pathlib import Path

    import cv2
    import numpy as np

    from drone_sim.realworld import marker_sheet, rectify_floor

    def save(img) -> None:
        ok, buf = cv2.imencode(Path(args.out).suffix or ".png", img)
        if not ok:
            raise SystemExit(f"{args.out}: cannot write that image type (use .png)")
        Path(args.out).write_bytes(buf.tobytes())

    if args.print_marker:
        save(marker_sheet(args.marker_size))
        print(f"{args.out}: print it at 100 % (300 dpi); its black square should be "
              f"{args.marker_size * 100:.1f} cm: measure it, that is --marker-size")  # fmt: skip
        return 0
    if not args.photo:
        print("give a photo, or --print-marker")
        return 2
    try:
        img = cv2.imdecode(np.frombuffer(Path(args.photo).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):  # missing, unreadable or empty
        img = None
    if img is None:
        heic = Path(args.photo).suffix.lower() in (".heic", ".heif")
        print(f"{args.photo}: " + ("HEIC, which OpenCV cannot read: export it as JPEG (or set "
              "the iPhone's Camera > Formats to Most Compatible)" if heic else
              "not found, or not an image"))  # fmt: skip
        return 2
    tile, covered = rectify_floor(img, args.marker_size, args.size, args.px)
    save(tile)
    print(f"{args.out}: {args.size:g} x {args.size:g} m, {args.px} px "
          f"({args.size / args.px * 1000:.1f} mm per pixel)")  # fmt: skip
    if covered < 0.9:
        print(f"  the photo covered only {covered:.0%} of it; the rest is filled in: "
              "photograph from higher or make --size smaller")  # fmt: skip
    print(f"  in the room's YAML: floor_photo: {args.out}  floor_tile_m: {args.size:g}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from drone_sim.calc import format_report

    names = args.profiles or list_profiles()
    for i, name in enumerate(names):
        if i:
            print("\n" + "-" * 72 + "\n")
        print(format_report(load_profile(name), ambient_c=args.temp))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from pathlib import Path

    from drone_sim.build import evaluate, load_build, profile_is_untouched, write_profile
    from drone_sim.build.report import format_build_report
    from drone_sim.config import PROFILES_DIR

    spec = load_build(args.spec)
    if args.out is not None:
        out_path = Path(args.out)
        if not args.out.strip() or args.out.endswith(("/", "\\")) or out_path.is_dir():
            raise ConfigError(f"--out {args.out!r} is a folder: give a file, e.g. my_drone.yaml")
        if out_path.suffix.lower() not in (".yaml", ".yml"):
            raise ConfigError(f"--out {args.out!r}: give a .yaml file, e.g. my_drone.yaml")
    result = evaluate(
        spec,
        samples=args.samples,
        fly=not args.no_fly,
        ambient_c=args.temp,
        seed=args.seed,
        workers=min(8, os.cpu_count() or 1),
    )
    out = args.out
    if out is None and result.verdict != "fail":
        out = str(PROFILES_DIR / f"{spec.name}.yaml")
    note = None
    if out:
        target = Path(out)
        if target.exists() and not profile_is_untouched(target) and not args.force:
            note = (
                f"not written: {target} exists and was not made by `drone-sim build`, or was "
                "edited since (use --out another.yaml, or --force to replace it)"
            )
            out = None
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            write_profile(result, target)
    print(
        format_build_report(
            result.assembly,
            result.profile,
            result.nominal,
            result.spreads,
            result.checks,
            result.flight,
            lang=args.lang,
            profile_path=out,
        )
    )
    if note:
        print(note)
    return 0 if result.verdict != "fail" else 2


def cmd_dataset(args: argparse.Namespace) -> int:
    """Labelled helipad frames in the YOLO / ultralytics format, for training a detector."""
    from pathlib import Path

    import yaml

    from drone_sim.perception.dataset import generate, write_yolo

    out = Path(args.out)
    profiles = [load_profile(n) for n in args.profiles.split(",")]
    for split, n, seed, holdout in (
        ("train", args.frames, args.seed, False),
        ("val", args.val, args.seed + 1, False),
        ("test_unseen", args.val if args.holdout else 0, args.seed + 2, True),
    ):
        if n <= 0:
            continue
        made = write_yolo(generate(profiles, n, seed, holdout=holdout), out, split)
        print(f"{split}: {made} frames -> {out / 'images' / split}")
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
            "names": {0: "helipad"}}  # fmt: skip
    if args.holdout:
        data["test"] = "images/test_unseen"
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"dataset description: {out / 'data.yaml'}")
    return 0


def _check_detector(cfg, detector: str) -> None:
    """A missing or broken model, or one too big for the board: an error now, not a window
    that waits for a mission that cannot start."""
    from drone_sim.companion.devices import device_from_compute
    from drone_sim.perception.target import ARUCO, HELIPAD, Seeker

    seeker = Seeker(detector, ARUCO if detector == "aruco" else HELIPAD, 0.0)
    why = seeker.check_fits(device_from_compute(cfg.cv_compute, cfg.cv_onboard))
    if why:
        raise ConfigError(why)


def cmd_cv_bench(args: argparse.Namespace) -> int:
    """Helipad detectors side by side: accuracy on fresh frames, speed on each board."""
    from pathlib import Path

    from drone_sim.perception.bench import format_results, run, to_json

    if args.detectors and "aruco" in args.detectors:
        print("cv-bench compares helipad detectors; aruco looks for a different target")
        return 2
    kw = {"detectors": args.detectors} if args.detectors else {}
    results = run(frames=args.frames, seed=args.seed, **kw)
    print(format_results(results))
    if args.json:
        Path(args.json).write_text(to_json(results) + "\n", encoding="utf-8")
        print(f"\nwritten: {args.json}")
    return 0


def cmd_classes(args: argparse.Namespace) -> int:
    """Drone classes for autonomous work and the least computer each one needs."""
    from drone_sim.autonomy.classes import CLASSES, report

    bad = [k for k in args.classes if k not in CLASSES]
    if bad:
        print(f"unknown class {', '.join(bad)}: choose from {', '.join(CLASSES)}")
        return 2
    print(report(args.classes or None))
    return 0


def cmd_pick(args: argparse.Namespace) -> int:
    """Pick up a box with the arm: headless flights, one line each."""
    from drone_sim.missions.pickup import Cargo, fly_pickup

    cargo = Cargo(mass_g=args.cargo_g)
    picked = 0
    for i in range(args.runs):
        seed = args.seed + i
        r = fly_pickup(args.profile, seed=seed, wind_mps=args.wind, cargo=cargo,
                       sensors=args.sensors, detector=args.detector)  # fmt: skip
        picked += r.picked
        print(f"seed {seed}: {r.summary()}")
        if args.runs == 1:
            for t, msg in r.log:
                print(f"  {t:6.1f} s  {msg}")
    if args.runs > 1:
        print(f"picked {picked} of {args.runs}")
    if not picked:
        print("no run picked the box up")
        return 3
    return 0


def cmd_ai(args: argparse.Namespace) -> int:
    """Which AI models run on which drone computer, from published benchmarks."""
    from drone_sim.autonomy.catalog import BOARDS, TASKS, format_table

    for name, known in (("board", BOARDS), ("task", TASKS)):
        bad = [k for k in getattr(args, name + "s") or () if k not in known]
        if bad:
            print(f"unknown {name} {', '.join(bad)}: choose from {', '.join(known)}")
            return 2
    print(format_table(args.boards, args.tasks))
    return 0


def cmd_profiles(_: argparse.Namespace) -> int:
    for name in list_profiles():
        cfg = load_profile(name)
        print(f"{name:<20} {cfg.mass_kg * 1000:6.0f} g   {cfg.description}")
    return 0


def cmd_joystick(args: argparse.Namespace) -> int:
    """Print live axes/buttons of every connected joystick: use it to map an RC transmitter."""
    import os

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    pygame.init()
    pygame.joystick.init()
    count = pygame.joystick.get_count()
    if not count:
        print(
            "no joystick / gamepad / transmitter found (is it plugged in and in USB joystick mode?)"
        )
        return 1
    sticks = [pygame.joystick.Joystick(i) for i in range(count)]
    for j in sticks:
        j.init()
        print(
            f"[{j.get_instance_id()}] {j.get_name()}: {j.get_numaxes()} axes, "
            f"{j.get_numbuttons()} buttons"
        )
    print("move each stick / switch and watch which axis changes (Ctrl+C to stop)\n")
    end = time.time() + args.seconds
    try:
        while time.time() < end:
            pygame.event.pump()
            parts = []
            for j in sticks:
                axes = " ".join(f"a{i}:{j.get_axis(i):+.2f}" for i in range(j.get_numaxes()))
                buttons = "".join(str(j.get_button(i)) for i in range(j.get_numbuttons()))
                parts.append(f"{axes}  btn:{buttons}")
            print("\r" + " | ".join(parts), end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    print()
    return 0


def _radio_args(p: argparse.ArgumentParser) -> None:
    from drone_sim.rc_link import RECEIVER_MODES, RcLinkConfig

    d = RcLinkConfig()
    g = p.add_argument_group("radio (pilot's transmitter -> flight controller)")
    g.add_argument(
        "--rc-latency",
        type=float,
        default=d.latency_ms,
        help=f"stick to FC delay, ms (default {d.latency_ms:g}: a FlySky FS-i6)",
    )
    g.add_argument(
        "--rc-loss",
        type=float,
        default=d.loss,
        help="fraction of packets lost, e.g. 0.05 at the edge of range",
    )
    g.add_argument(
        "--rc-receiver",
        choices=RECEIVER_MODES,
        default=d.receiver,
        help="on signal loss: preset = failsafe set in the transmitter (throttle "
        "-100 %%); hold = not set, it repeats the last sticks (fly-away); "
        "no_pulses = it stops sending (ExpressLRS)",
    )
    g.add_argument("--no-rc-link", action="store_true",
                   help="sticks reach the FC instantly and never fail")  # fmt: skip
    p.add_argument("--fc-model-error", type=float, default=0.0, metavar="F",
                   help="the FC's idea of the mass, inertia and thrust is off by up to F "
                        "(0.15 = 15 %%, drawn from --seed); it learns its hover thrust "
                        "in flight, as ArduPilot does")  # fmt: skip


def _rc_link(args: argparse.Namespace):
    from drone_sim.rc_link import RcLinkConfig

    if args.no_rc_link:
        return None
    return RcLinkConfig(latency_ms=args.rc_latency, loss=args.rc_loss, receiver=args.rc_receiver)


def _world_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("world")
    g.add_argument("--wind", type=float, default=0.0, help="mean wind at 10 m height, m/s")
    g.add_argument(
        "--wind-dir", type=float, default=0.0, help="wind FROM, deg (0 = from +x, clockwise)"
    )
    g.add_argument("--gust", type=float, help="gust strength (std), m/s (default 25 %% of wind)")
    g.add_argument(
        "--sensors",
        choices=["realistic", "ideal"],
        default="realistic",
        help="realistic: GPS/baro/flow errors; ideal: the FC knows the truth",
    )
    g.add_argument("--seed", type=int, default=0, help="random seed (wind, noise, link)")
    _temp_arg(g)


def _temp_arg(g) -> None:
    g.add_argument(
        "--temp",
        type=float,
        default=25.0,
        help="air temperature, C (cold packs sag more; hot air cools motors worse)",
    )


DETECTOR_CHOICES = ("aruco", "classic-threshold", "classic-edges", "yolo-pico", "yolo-yolo11n")
CV_ON_CHOICES = ("profile", "ground", "esp32", "esp32s3", "esp32p4", "pizero2w")


def _detector(s: str) -> str:
    """A built-in detector, or your own YOLO model: a path to an .onnx file."""
    if s in DETECTOR_CHOICES:
        return s
    if s.lower().endswith(".onnx"):
        return "yolo-" + s
    raise argparse.ArgumentTypeError(
        f"{s!r}: choose from {', '.join(DETECTOR_CHOICES)}, or give a path to an .onnx model"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="drone-sim", description="Hardware-agnostic quadcopter simulator."
    )
    sub = p.add_subparsers(dest="command")

    fly = sub.add_parser("fly", help="open the simulator and fly")
    fly.add_argument(
        "profile",
        nargs="?",
        default=DEFAULT_PROFILE,
        help=f"profile name or path to a YAML file (default {DEFAULT_PROFILE})",
    )
    fly.add_argument("--input", choices=["auto", "keyboard", "gamepad", "rc"], default="auto")
    fly.add_argument("--rc-map", help="YAML file with the RC transmitter axis map")
    fly.add_argument(
        "--mode",
        choices=list(FLY_MODES),
        default="auto",
        help="auto: LOITER if the drone has GPS or optical flow, else ALT_HOLD, else ANGLE",
    )
    fly.add_argument("--view", choices=["chase", "fpv", "pilot"], default="chase")
    fly.add_argument(
        "--inset",
        choices=["auto", "fpv", "chase", "pilot", "down", "off"],
        default="auto",
        help="the small picture (V in flight): auto = the other view, the CV input in a mission",
    )
    fly.add_argument(
        "--size", type=_size, help="window size, e.g. 1600x900 (default: 85 %% of screen)"
    )
    _quality_arg(fly)
    fly.add_argument("--script", help="fly a pre-recorded route instead of live input (demo)")
    fly.add_argument("--headless", action="store_true", help="no window, as fast as possible")
    fly.add_argument("--duration", type=float, help="stop after N simulated seconds")
    fly.add_argument("--record", help="save a GIF (path.gif) or PNG frames (folder)")
    fly.add_argument("--record-fps", type=int, default=15)
    fly.add_argument("--record-scale", type=float, default=0.5, help="frame scale for --record")
    fly.add_argument("--screenshot", help="save the final frame as PNG")
    fly.add_argument(
        "--app", choices=["precision-landing"], help="start an autonomous mission (or press G)"
    )
    _world_args(fly)
    _radio_args(fly)
    fly.add_argument(
        "--world",
        default=None,
        help="fly in a textured world (drone-sim world list): house, apartment...",
    )
    fly.add_argument("--light", default=None, help="with --world: its light (day, night...)")
    fly.add_argument(
        "--dock",
        choices=["strips_aligned", "strips", "plates", "funnel", "none"],
        default=None,
        help="with --world: the charging dock with its ArUco markers (G lands on it); "
        "default strips_aligned",
    )
    fly.set_defaults(func=cmd_fly)

    land = sub.add_parser(
        "land",
        help="autonomous precision landing on the ArUco marker or the helipad (CV + real timing)",
    )
    land.add_argument("profile", nargs="?", default=DEFAULT_PROFILE)
    land.add_argument(
        "--detector",
        type=_detector,
        default="aruco",
        metavar="DETECTOR",
        help=f"aruco (the ArUco marker), or one that finds the plain helipad: "
        f"{', '.join(DETECTOR_CHOICES[1:])}, or your own model (path/to/model.onnx)",
    )
    land.add_argument(
        "--cv-on",
        choices=CV_ON_CHOICES,
        default="profile",
        help="run vision on: the profile's computer, the ground PC, or an added board",
    )
    land.add_argument("--runs", type=int, default=1, help="N headless runs with statistics")
    land.add_argument("--headless", action="store_true", help="no window")
    land.add_argument("--max-time", type=float, default=150.0, help="give up after N seconds")
    land.add_argument("--view", choices=["chase", "fpv", "pilot"], default="chase")
    land.add_argument("--size", type=_size, help="window size (default: 85 %% of the screen)")
    _quality_arg(land)
    land.add_argument("--record", help="save a GIF of the (single) run")
    land.add_argument("--record-fps", type=int, default=15)
    land.add_argument("--record-scale", type=float, default=0.5)
    land.add_argument("-v", "--verbose", action="store_true", help="print each run's phase log")
    _world_args(land)
    land.set_defaults(func=cmd_land)

    mx = sub.add_parser(
        "matrix",
        help="many headless landings over hardware combinations: which is the least that lands?",
    )
    mx.add_argument(
        "--preset", default="micro", help="micro, local, sensors, smoke (or several: micro,local)"
    )
    mx.add_argument("--runs", type=int, default=50, help="landings per combination")
    mx.add_argument("--seed", type=int, default=1000, help="first seed (the same in every cell)")
    mx.add_argument("--jobs", type=int, default=None, help="parallel processes")
    mx.add_argument(
        "--out", default="results/matrix.csv", help="CSV of every landing (resumed if it exists)"
    )
    mx.add_argument("--summary", action="store_true", help="only summarize the CSV")
    mx.set_defaults(func=cmd_matrix)

    dk = sub.add_parser(
        "dock",
        help="fly back to a charging dock in a room or a yard; does it charge?",
    )
    dk.add_argument("--dock", default="strips_aligned",
                    help="strips_aligned, strips, plates, funnel (dock.py)")  # fmt: skip
    dk.add_argument("--airframe", default="esp32_mini",
                    help="a profile, or build:<name> (as in the matrix)")  # fmt: skip
    dk.add_argument("--surface", default="laminate",
                    help="carpet, laminate, plain; grass, paving, concrete (a yard)")  # fmt: skip
    dk.add_argument("--draft", type=float, default=0.0,
                    help="m/s: a fan indoors, the wind at 10 m in a yard")  # fmt: skip
    dk.add_argument("--sun", default="none", help="none, daylight, strong (a yard's rangefinder)")
    dk.add_argument("--friction", type=float, default=None, help="feet on the dock (0.4)")
    dk.add_argument("--room", default=None,
                    help="a real room YAML (docs/real-world.md), not --surface")  # fmt: skip
    dk.add_argument(
        "--world",
        default=None,
        help="a world instead (drone-sim world list): house, apartment, yard_grass...",
    )
    dk.add_argument("--light", default=None,
                    help="with --world: day, evening, night (indoors); noon, overcast, "
                    "low_sun, dusk (yards)")  # fmt: skip
    dk.add_argument("--runs", type=int, default=None,
                    help="flights, each its own room layout (default 1; 50 per setup with "
                    "--sweep)")  # fmt: skip
    dk.add_argument("--seed", type=int, default=0, help="first seed")
    dk.add_argument("--sweep", action="store_true",
                    help="fly the set of setups in missions/docking.py SWEEP")  # fmt: skip
    dk.add_argument("--cases", default="", help="with --sweep: only these labels (a,b,...)")
    dk.add_argument("--jobs", type=int, default=None, help="with --sweep: parallel processes")
    dk.add_argument("--out", default="results/docking.csv", help="with --sweep: CSV of flights")
    dk.set_defaults(func=cmd_dock)

    wd = sub.add_parser("world", help="textured worlds for testing CV: list, fetch, check")
    wd.add_argument("action", choices=["list", "fetch", "check"])
    wd.add_argument("names", nargs="*", help="worlds (default: all)")
    wd.add_argument("--lights", default="", help="check: only these lights (a,b,...)")
    wd.add_argument("--frames", type=int, default=60, help="check: frames per world, light, patch")
    wd.add_argument("--patches", type=int, default=2, help="check: open patches of floor")
    wd.add_argument("--airframe", default="esp32_mini", help="check: whose camera")
    wd.add_argument("--seed", type=int, default=0)
    wd.add_argument("--out", default="results/cv_worlds.csv")
    wd.add_argument("--sheet", default="results/cv_worlds.png", help="check: sample frames")
    wd.add_argument("--convert-again", action="store_true", help="fetch: redo the conversion")
    wd.set_defaults(func=cmd_world)

    fp = sub.add_parser(
        "floor-photo", help="a phone photo of your floor (with a printed marker) -> floor tile"
    )
    fp.add_argument("photo", nargs="?", help="the photo (jpg/png)")
    fp.add_argument("--marker-size", type=float, default=0.15,
                    help="the printed marker's black square, m (measure it)")  # fmt: skip
    fp.add_argument("--size", type=float, default=1.0, help="tile side, m")
    fp.add_argument("--px", type=int, default=1024, help="tile side, pixels")
    fp.add_argument("--out", default="floor.png", help="the tile (or the marker to print)")
    fp.add_argument("--print-marker", action="store_true", help="write the marker to print")
    fp.set_defaults(func=cmd_floor_photo)

    info = sub.add_parser("info", help="thrust, hover throttle, flight time of a profile")
    info.add_argument("profiles", nargs="*", help="profile names or YAML paths (default: all)")
    _temp_arg(info)
    info.set_defaults(func=cmd_info)

    build = sub.add_parser(
        "build",
        help="drone constructor: will these parts fly? (spec of characteristics, builds/*.yaml)",
    )
    build.add_argument("spec", help="build name in builds/ or path to a YAML file")
    build.add_argument(
        "--out",
        help="write the simulator profile here (default drones/NAME.yaml, only if it will work)",
    )
    build.add_argument(
        "--force", action="store_true", help="replace an existing profile not made by build"
    )
    build.add_argument("--lang", choices=["en", "ru"], default="en")
    build.add_argument("--samples", type=int, default=40, help="Monte Carlo draws (0 = none)")
    build.add_argument("--no-fly", action="store_true", help="skip the simulated test flight")
    build.add_argument("--seed", type=int, default=0)
    _temp_arg(build)
    build.set_defaults(func=cmd_build)

    ds = sub.add_parser(
        "dataset", help="render labelled helipad frames (YOLO format) to train a detector"
    )
    ds.add_argument("--out", required=True, help="output folder")
    ds.add_argument("--frames", type=int, default=6000, help="training frames")
    ds.add_argument("--val", type=int, default=800, help="validation (and unseen-ground) frames")
    ds.add_argument("--seed", type=int, default=100)
    ds.add_argument(
        "--holdout", action="store_true", help="also a test set on grounds never seen in training"
    )
    ds.add_argument(
        "--profiles",
        default="esp32_mini,quad5_pi5_hailo,quad450_jetson",
        help="whose landing cameras to render with (comma-separated)",
    )
    ds.set_defaults(func=cmd_dataset)

    bench = sub.add_parser(
        "cv-bench", help="helipad detectors compared: accuracy, speed per board, memory fit"
    )
    bench.add_argument("--frames", type=int, default=600, help="test frames per ground set")
    bench.add_argument("--seed", type=int, default=7000)
    bench.add_argument("--json", help="also write the numbers to this file")
    bench.add_argument(
        "--detectors",
        nargs="+",
        type=_detector,
        help="which ones (default: the four helipad detectors); your own: path/to/model.onnx",
    )
    bench.set_defaults(func=cmd_cv_bench)

    cl = sub.add_parser(
        "classes",
        help="drone classes for autonomous work (micro to heavy-lift): what each must see, "
        "which computers can, the minimum",
    )
    cl.add_argument("classes", nargs="*", help="micro, small, mid, arm, heavy (default: all)")
    cl.set_defaults(func=cmd_classes)

    pk = sub.add_parser(
        "pick", help="pick up a box with the drone's arm (servos and grip simulated)"
    )
    pk.add_argument("--profile", default="quad450_arm", help="a profile with an 'arm' section")
    pk.add_argument("--seed", type=int, default=0)
    pk.add_argument("--runs", type=int, default=1)
    pk.add_argument("--wind", type=float, default=0.0, help="m/s at 10 m, gusty")
    pk.add_argument("--cargo-g", type=float, default=250.0, help="the box's mass")
    pk.add_argument("--sensors", default="realistic", choices=("realistic", "ideal"))
    pk.add_argument("--detector", default="aruco", choices=("aruco",))
    pk.set_defaults(func=cmd_pick)

    ai = sub.add_parser(
        "ai", help="published AI model timings on drone computers (vision, depth, LLMs)"
    )
    ai.add_argument("--boards", nargs="+", help="e.g. pi5_hailo8l orin_nano (default: all)")
    ai.add_argument("--tasks", nargs="+", help="e.g. detect depth llm (default: all)")
    ai.set_defaults(func=cmd_ai)

    prof = sub.add_parser("profiles", help="list shipped drone profiles")
    prof.set_defaults(func=cmd_profiles)

    js = sub.add_parser("joystick", help="show live axes of a gamepad / RC transmitter")
    js.add_argument("--seconds", type=float, default=60.0)
    js.set_defaults(func=cmd_joystick)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Russian reports on a Windows console with a legacy code page.
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        args = parser.parse_args(["fly", *(argv or [])])
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
