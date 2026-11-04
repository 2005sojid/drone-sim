"""The interactive flight window."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.input.base import Command, FlightContext, InputSource
from drone_sim.vehicle import Vehicle


@dataclass
class AppOptions:
    profile: str = "quad5_pi5_hailo"
    input: str = "auto"  # auto | keyboard | gamepad | rc
    rc_map: str | None = None
    mode: FlightMode = FlightMode.ALT_HOLD
    size: tuple[int, int] = (1280, 720)
    view: str = "chase"
    script: str | None = None  # "demo": fly a pre-recorded route
    headless: bool = False  # no window; run as fast as possible (recording, CI)
    duration: float | None = None  # stop after this many simulated seconds
    record: str | None = None  # write a GIF (or a folder of PNGs) here
    record_fps: int = 20
    record_scale: float = 0.5
    screenshot: str | None = None  # save the last frame as PNG
    fps: int = 60


class FlightApp:
    def __init__(self, opts: AppOptions) -> None:
        if opts.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame  # imported late so SDL_VIDEODRIVER takes effect

        from drone_sim.app.hud import Hud
        from drone_sim.app.views import VIEWS, ViewRenderer
        from drone_sim.input import KeyboardInput, RcMap, demo_flight, detect_devices

        self.pg = pygame
        self.opts = opts
        pygame.init()
        flags = 0 if opts.headless else pygame.RESIZABLE
        self.screen = pygame.display.set_mode(opts.size, flags)
        pygame.display.set_caption(f"drone-sim - {opts.profile}")
        self.clock = pygame.time.Clock()

        self.vehicle = Vehicle(opts.profile)
        self.vehicle.fc.mode = opts.mode
        self.keyboard = KeyboardInput()
        self.sticks_source: InputSource = self._pick_input(opts, detect_devices, RcMap)
        if opts.script == "demo":
            self.sticks_source = demo_flight(self.vehicle.cfg.fc.max_yaw_rate_dps)
        elif opts.script:
            raise ValueError(f"unknown script '{opts.script}' (available: demo)")

        self.views = VIEWS
        self.view = opts.view
        self._view_renderer_cls = ViewRenderer
        self._renderers: dict[tuple[int, int], ViewRenderer] = {}
        self.hud = Hud()

        self.paused = False
        self.show_help = False
        self.flight_time = 0.0
        self.frames: list = []
        self._record_accum = 0.0
        self._sim_accum = 0.0
        self.sticks = Sticks(throttle=0.5)
        self.running = True

    # ---- setup -------------------------------------------------------------------------
    def _pick_input(self, opts, detect_devices, RcMap) -> InputSource:  # noqa: N803
        if opts.input == "keyboard" or opts.script:
            return self.keyboard
        devices = detect_devices()
        if opts.rc_map:
            for d in devices:
                if hasattr(d, "map"):
                    d.map = RcMap.load(opts.rc_map)
        wanted = {"gamepad": "gamepad", "rc": "rc"}.get(opts.input)
        for d in devices:
            if wanted is None or d.name == wanted:
                print(f"input: {d.describe()}")
                return d
        if wanted:
            print(f"input: no {wanted} found, falling back to keyboard")
        return self.keyboard

    def _renderer(self, w: int, h: int):
        key = (w, h)
        if key not in self._renderers:
            self._renderers[key] = self._view_renderer_cls(
                self.vehicle.sim.model, w, h, self.vehicle.sim.airframe.arm_length
            )
        return self._renderers[key]

    # ---- commands ----------------------------------------------------------------------
    def _apply(self, cmd: Command) -> None:
        v = self.vehicle
        if cmd is Command.QUIT:
            self.running = False
        elif cmd is Command.ARM_TOGGLE:
            v.toggle_arm()
        elif cmd is Command.ARM:
            v.arm()
        elif cmd is Command.DISARM:
            v.disarm()
        elif cmd is Command.TAKEOFF:
            v.takeoff()
        elif cmd is Command.LAND:
            v.land()
        elif cmd is Command.MODE_NEXT:
            v.cycle_mode()
        elif cmd is Command.MODE_ANGLE:
            v.set_mode(FlightMode.ANGLE)
        elif cmd is Command.MODE_ALT_HOLD:
            v.set_mode(FlightMode.ALT_HOLD)
        elif cmd is Command.RESET:
            v.reset()
            self.flight_time = 0.0
            for r in self._renderers.values():
                r.reset_smoothing()
        elif cmd is Command.CAMERA:
            self.view = self.views[(self.views.index(self.view) + 1) % len(self.views)]
        elif cmd is Command.PAUSE:
            self.paused = not self.paused
        elif cmd is Command.HELP:
            self.show_help = not self.show_help

    # ---- frame -------------------------------------------------------------------------
    def _context(self) -> FlightContext:
        fc = self.vehicle.fc
        return FlightContext(mode=fc.mode, armed=fc.armed, airborne=fc.armed and not fc.landed)

    def _handle_events(self) -> None:
        pg = self.pg
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.running = False
            elif event.type == pg.VIDEORESIZE and not self.opts.headless:
                self.screen = pg.display.set_mode(event.size, pg.RESIZABLE)
            for cmd in self.keyboard.handle_event(event):
                self._apply(cmd)

    def _render(self, dt: float) -> None:
        pg = self.pg
        v = self.vehicle
        w, h = self.screen.get_size()
        state = v.state
        self.screen.fill((0, 0, 0))

        if self.view == "fpv":
            cw, ch = v.cfg.camera.resolution
            scale = min(w / cw, h / ch)
            fw, fh = int(cw * scale) // 2 * 2, int(ch * scale) // 2 * 2
            img = self._renderer(fw, fh).render(v.sim.data, "fpv", state, dt)
            self.screen.blit(
                pg.image.frombuffer(img.tobytes(), (fw, fh), "RGB"), ((w - fw) // 2, (h - fh) // 2)
            )
            inset_view = "chase"
        else:
            img = self._renderer(w, h).render(v.sim.data, self.view, state, dt)
            self.screen.blit(pg.image.frombuffer(img.tobytes(), (w, h), "RGB"), (0, 0))
            inset_view = "fpv"

        # Picture-in-picture of the other view, bottom right.
        iw = max(160, w // 4)
        if inset_view == "fpv":
            cw, ch = v.cfg.camera.resolution
            ih = int(iw * ch / cw) // 2 * 2
        else:
            ih = int(iw * 9 / 16) // 2 * 2
        inset = self._renderer(iw, ih).render(v.sim.data, inset_view, state, dt)
        x, y = w - iw - 12, h - ih - 12
        self.screen.blit(pg.image.frombuffer(inset.tobytes(), (iw, ih), "RGB"), (x, y))
        pg.draw.rect(self.screen, (220, 220, 230), (x - 1, y - 1, iw + 2, ih + 2), 1)
        label = "FPV camera" if inset_view == "fpv" else "chase"
        self.hud._text(self.screen, label, (x + 6, y + 4), (240, 240, 240), self.hud.f_small)

        self.hud.draw(
            self.screen,
            v,
            self.sticks,
            view=self.view,
            input_name=self.sticks_source.describe(),
            flight_time=self.flight_time,
            fps=self.clock.get_fps() if not self.opts.headless else self.opts.fps,
            show_help=self.show_help,
            paused=self.paused,
            hint=state.time < 30.0 and self.opts.script is None,
        )

    def _record(self, dt: float) -> None:
        if not self.opts.record:
            return
        self._record_accum += dt
        if self._record_accum + 1e-9 < 1.0 / self.opts.record_fps:
            return
        self._record_accum = 0.0
        surf = self.screen
        if self.opts.record_scale != 1.0:
            w, h = surf.get_size()
            s = self.opts.record_scale
            surf = self.pg.transform.smoothscale(surf, (int(w * s), int(h * s)))
        self.frames.append(self.pg.surfarray.array3d(surf).swapaxes(0, 1).copy())

    def run(self) -> None:
        opts = self.opts
        v = self.vehicle
        frame_dt = 1.0 / opts.fps
        try:
            while self.running:
                real_dt = frame_dt if opts.headless else min(self.clock.tick(opts.fps) / 1000, 0.1)
                self._handle_events()
                sticks, commands = self.sticks_source.read(real_dt, self._context())
                for cmd in commands:
                    self._apply(cmd)
                self.sticks = sticks
                v.set_sticks(sticks)

                if not self.paused:
                    self._sim_accum += real_dt
                    n = int(self._sim_accum / v.dt)
                    if n:
                        self._sim_accum -= n * v.dt
                        v.step(n)
                        if v.armed and not v.fc.landed:
                            self.flight_time += n * v.dt

                self._render(real_dt)
                if not opts.headless:
                    self.pg.display.flip()
                self._record(real_dt)

                if opts.duration is not None and v.state.time >= opts.duration:
                    self.running = False
                script = self.sticks_source
                if getattr(script, "finished", False) and opts.duration is None:
                    self.running = False
        finally:
            self._finish()

    def _finish(self) -> None:
        if self.opts.screenshot:
            Path(self.opts.screenshot).parent.mkdir(parents=True, exist_ok=True)
            self.pg.image.save(self.screen, self.opts.screenshot)
            print(f"screenshot: {self.opts.screenshot}")
        if self.opts.record and self.frames:
            save_frames(self.frames, self.opts.record, self.opts.record_fps)
        for r in self._renderers.values():
            r.close()
        self.pg.quit()


def save_frames(frames: list[np.ndarray], path: str, fps: int) -> None:
    from PIL import Image

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".gif":
        images = [
            Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=192) for f in frames
        ]
        images[0].save(
            out,
            save_all=True,
            append_images=images[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )
    else:
        out.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            Image.fromarray(f).save(out / f"frame_{i:05d}.png")
    print(f"recorded {len(frames)} frames -> {out}")
