"""Command line: ``drone-sim fly | info | profiles | joystick``."""

from __future__ import annotations

import argparse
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


def cmd_fly(args: argparse.Namespace) -> int:
    from drone_sim.app.app import AppOptions, FlightApp
    from drone_sim.calc import analyze

    cfg = load_profile(args.profile)
    perf = analyze(cfg)
    print(
        f"{cfg.name}: {cfg.mass_kg * 1000:.0f} g, thrust/weight {perf.thrust_to_weight:.1f}, "
        f"hover {perf.hover_throttle * 100:.0f} %, ~{perf.flight_time_min:.1f} min"
    )
    for w in perf.warnings:
        print(f"  ! {w}")
    opts = AppOptions(
        profile=args.profile,
        input=args.input,
        rc_map=args.rc_map,
        mode=FlightMode.ANGLE if args.mode == "angle" else FlightMode.ALT_HOLD,
        size=args.size,
        view=args.view,
        script=args.script,
        headless=args.headless,
        duration=args.duration,
        record=args.record,
        record_fps=args.record_fps,
        record_scale=args.record_scale,
        screenshot=args.screenshot,
    )
    FlightApp(opts).run()
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from drone_sim.calc import format_report

    names = args.profiles or list_profiles()
    for i, name in enumerate(names):
        if i:
            print("\n" + "-" * 72 + "\n")
        print(format_report(load_profile(name)))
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
    fly.add_argument("--size", type=_size, default=(1280, 720), help="window size, e.g. 1600x900")
    fly.add_argument("--script", help="fly a pre-recorded route instead of live input (demo)")
    fly.add_argument("--headless", action="store_true", help="no window, as fast as possible")
    fly.add_argument("--duration", type=float, help="stop after N simulated seconds")
    fly.add_argument("--record", help="save a GIF (path.gif) or PNG frames (folder)")
    fly.add_argument("--record-fps", type=int, default=15)
    fly.add_argument("--record-scale", type=float, default=0.5, help="frame scale for --record")
    fly.add_argument("--screenshot", help="save the final frame as PNG")
    fly.set_defaults(func=cmd_fly)

    info = sub.add_parser("info", help="thrust, hover throttle, flight time of a profile")
    info.add_argument("profiles", nargs="*", help="profile names or YAML paths (default: all)")
    info.set_defaults(func=cmd_info)

    prof = sub.add_parser("profiles", help="list shipped drone profiles")
    prof.set_defaults(func=cmd_profiles)

    js = sub.add_parser("joystick", help="show live axes of a gamepad / RC transmitter")
    js.add_argument("--seconds", type=float, default=60.0)
    js.set_defaults(func=cmd_joystick)
    return p


def main(argv: list[str] | None = None) -> int:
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
