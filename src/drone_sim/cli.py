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

    _describe(load_profile(args.profile))
    opts = AppOptions(
        profile=args.profile,
        input=args.input,
        rc_map=args.rc_map,
        mode=FlightMode.ANGLE if args.mode == "angle" else FlightMode.ALT_HOLD,
        size=args.size,
        quality=args.quality,
        view=args.view,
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
    )
    FlightApp(opts).run()
    return 0


def cmd_land(args: argparse.Namespace) -> int:
    """Precision landing: one run in the window, or many headless runs with statistics."""
    import numpy as np

    from drone_sim.missions.precision_landing import run_landing
    from drone_sim.vehicle import Vehicle

    cfg = load_profile(args.profile)
    _describe(cfg)
    wind = _wind(args)
    print(
        f"wind {wind.speed_mps:.1f} m/s from {wind.direction_deg:.0f} deg, "
        f"gusts {wind.gust_mps:.1f} m/s | {args.temp:.0f} C | sensors {args.sensors}"
    )
    if args.runs == 1 and (not args.headless or args.record):
        from drone_sim.app.app import AppOptions, FlightApp

        FlightApp(
            AppOptions(
                profile=args.profile,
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
                exit_when_done=True,
                duration=args.max_time,
            )
        ).run()
        return 0

    reports = []
    for i in range(args.runs):
        seed = args.seed + i
        vehicle = Vehicle(cfg, wind=wind, sensors=args.sensors, seed=seed, ambient_c=args.temp)
        r = run_landing(vehicle, seed=seed, max_time=args.max_time)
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
    fly.add_argument("--mode", choices=["althold", "angle"], default="althold")
    fly.add_argument("--view", choices=["chase", "fpv", "pilot"], default="chase")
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
    fly.set_defaults(func=cmd_fly)

    land = sub.add_parser(
        "land", help="autonomous precision landing on the ArUco marker (CV + real timing)"
    )
    land.add_argument("profile", nargs="?", default=DEFAULT_PROFILE)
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
