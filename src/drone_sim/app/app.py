"""The interactive flight window."""

from __future__ import annotations

import dataclasses
import os
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from drone_sim.fc.controller import FlightMode, ModelError, Sticks
from drone_sim.input.base import Command, FlightContext, InputSource
from drone_sim.physics.wind import WindConfig
from drone_sim.rc_link import RcLinkConfig
from drone_sim.vehicle import Vehicle

MISSIONS = ("precision-landing",)
TAKEOVER = 0.3  # stick deflection that hands control back to the pilot
RC_OUTAGE_S = 2.0  # the F key: the radio goes quiet this long (failsafe practice)
CV_INSET_HOLD_S = 3.0  # the CV picture stays up this long after a mission ends
# What the small picture shows (V cycles): "auto" is the other view, or the CV input while a
# mission flies; "down" is the landing camera (drones that have one).
INSETS = ("auto", "fpv", "chase", "pilot", "down", "off")
INSET_TITLES = {"fpv": "FPV camera", "chase": "Chase view", "pilot": "Pilot view",
                "down": "Down camera"}  # fmt: skip


def best_pilot_mode(fc) -> FlightMode:
    """The easiest mode to fly that the sensors allow: LOITER (stick = speed, let go =
    hold the spot), else ALT_HOLD, else ANGLE."""
    for mode in (FlightMode.LOITER, FlightMode.ALT_HOLD):
        if mode in fc.available_modes:
            return mode
    return FlightMode.ANGLE


def shows_cv(mission, now: float) -> bool:
    """The small picture shows what the CV code sees while a mission runs and for a few
    seconds after it ends; then the other camera again, not a frozen frame."""
    if mission is None:
        return False
    return not mission.done or now - mission.phase_t < CV_INSET_HOLD_S


@dataclass
class AppOptions:
    profile: str = "quad5_pi5_hailo"
    input: str = "auto"  # auto | keyboard | gamepad | rc
    rc_map: str | None = None
    mode: FlightMode | None = None  # None: the easiest the sensors allow (best_pilot_mode)
    size: tuple[int, int] | None = None  # None: 85 % of the screen (1280x720 headless)
    quality: str = "auto"  # auto | low | medium | high (window graphics only)
    view: str = "chase"
    inset: str = "auto"  # the small picture: one of INSETS
    script: str | None = None  # "demo": fly a pre-recorded route
    headless: bool = False  # no window; run as fast as possible (recording, CI)
    duration: float | None = None  # stop after this many simulated seconds
    record: str | None = None  # write a GIF (or a folder of PNGs) here
    record_fps: int = 20
    record_scale: float = 0.5
    screenshot: str | None = None  # save the last frame as PNG
    fps: int = 60
    wind: WindConfig | None = None
    sensors: str = "realistic"  # realistic | ideal
    seed: int = 0
    ambient_c: float = 25.0  # air temperature: battery sag, motor / ESC cooling
    mission: str | None = None  # start this autonomous mission right away
    detector: str = "aruco"  # what the precision-landing mission looks for, and with what
    exit_when_done: bool = False  # close the window once the mission has finished
    world: str | None = None  # fly in a world (worlds/catalog.py) instead of the field
    light: str | None = None  # its light
    # In a world: the charging dock (dock.py) with its ArUco markers, placed on the open
    # floor; G lands on it as `drone-sim dock` does. None: an empty world, nothing to find.
    dock: str | None = "strips_aligned"
    # The pilot's radio between the sticks and the flight controller: delay, losses,
    # failsafe. None: sticks arrive instantly and never fail.
    rc_link: RcLinkConfig | None = field(default_factory=RcLinkConfig)
    model_error: ModelError | None = None  # the flight controller's idea of the drone is off


class FlightApp:
    def __init__(self, opts: AppOptions) -> None:
        if opts.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        if sys.platform == "win32":
            # Without this Windows stretches the window on laptops with 125-150 % display
            # scaling, and everything (text included) comes out blurry.
            os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
        import pygame  # imported late so the SDL hints above take effect

        from drone_sim.app.hud import HUD_MODES, Hud
        from drone_sim.app.quality import QUALITY_CHOICES
        from drone_sim.app.views import VIEWS, ViewRenderer
        from drone_sim.input import KeyboardInput, RcMap, demo_flight, detect_devices

        if opts.quality not in QUALITY_CHOICES:
            raise ValueError(f"unknown quality '{opts.quality}' (available: {QUALITY_CHOICES})")
        self.pg = pygame
        self.opts = opts
        pygame.init()
        size = opts.size or ((1280, 720) if opts.headless else default_window_size(pygame))
        self._windowed_size = size
        self.fullscreen = False
        flags = 0 if opts.headless else pygame.RESIZABLE
        self.screen = pygame.display.set_mode(size, flags)
        self._limit_window_size()
        name = opts.profile if isinstance(opts.profile, str) else opts.profile.name
        pygame.display.set_caption(f"drone-sim - {name}")
        self.clock = pygame.time.Clock()

        profile, scene = opts.profile, None
        self.dock = None  # missions.docking.DockSetup when a world has a dock
        if opts.world:
            from drone_sim.config import load_profile
            from drone_sim.missions.docking import dock_setup
            from drone_sim.physics.room import with_surface_sensors
            from drone_sim.worlds import catalog

            place = catalog.place(opts.world, opts.light, opts.seed)
            cfg = load_profile(profile) if isinstance(profile, str) else profile
            if opts.dock:
                # Start clear of the walls and furniture by the drone's own size (props
                # included): a 450 started at the edge of the open floor sits on a chair.
                from drone_sim.physics.airframe import Airframe

                af = Airframe.from_config(cfg)
                margin = af.arm_length + cfg.propeller.diameter / 2
                self.dock = dock_setup(cfg, opts.dock, place, opts.seed, start_margin_m=margin)
                profile, scene = self.dock.cfg, self.dock.scene
            else:  # the floor's flow error and the sun's on the rangefinder, as with a dock
                profile = with_surface_sensors(place.with_camera(cfg), place, place.rangefinder_sun)
                x0, x1, y0, y1 = place.bounds
                scene = dataclasses.replace(place.scene_parts(),
                                            spawn_xy=((x0 + x1) / 2, (y0 + y1) / 2))  # fmt: skip
        self.vehicle = Vehicle(
            profile,
            wind=opts.wind,
            sensors=opts.sensors,
            seed=opts.seed,
            ambient_c=opts.ambient_c,
            scene=scene,
            rc_link=opts.rc_link,
            model_error=opts.model_error,
        )
        self.vehicle.fc.mode = self._start_mode(opts)
        self.keyboard = KeyboardInput()
        self.sticks_source: InputSource = self._pick_input(opts, detect_devices, RcMap)
        if opts.script == "demo":
            self.sticks_source = demo_flight(self.vehicle.cfg.fc.max_yaw_rate_dps)
        elif opts.script:
            raise ValueError(f"unknown script '{opts.script}' (available: demo)")

        self.views = VIEWS
        self.view = opts.view
        self.insets = tuple(i for i in INSETS if i != "down" or self.vehicle.cfg.down_camera)
        if opts.inset not in self.insets:
            raise ValueError(f"unknown small picture '{opts.inset}' (available: {self.insets})")
        self.inset = opts.inset
        self._view_renderer_cls = ViewRenderer
        self._renderers: dict[str, ViewRenderer] = {}  # "main", "inset"
        self.hud = Hud()
        self.hud_modes = HUD_MODES
        self.hud_mode = HUD_MODES[0]
        self.quality = self._pick_quality(opts)
        self._inset_img = None
        self._inset_key = None
        self._frame_no = 0
        self._rtf_samples: deque = deque()
        self.rtf = 1.0

        self.paused = False
        self.show_help = False
        self.flight_time = 0.0
        self.frames: list = []
        self._record_accum = 0.0
        self._sim_accum = 0.0
        self.sticks = Sticks(throttle=0.5)
        self.running = True
        self.mission = None  # PrecisionLanding, while running and after it finished
        self._dock_monitor = None  # dock.DockMonitor while a landing on the dock is judged
        self._judge_at: float | None = None
        self.dock_result = None  # dock.DockResult of the last landing on the dock
        self._mission_runs = 0
        self._linger = 0.0
        if opts.mission:
            if opts.mission not in MISSIONS:
                raise ValueError(f"unknown mission '{opts.mission}' (available: {MISSIONS})")
            self._start_mission()

    # ---- setup -------------------------------------------------------------------------
    def _start_mode(self, opts) -> FlightMode:
        fc = self.vehicle.fc
        if opts.mode is None:
            # The demo route was flown with ALT_HOLD's sticks: keep it reproducible.
            demo = opts.script == "demo" and FlightMode.ALT_HOLD in fc.available_modes
            return FlightMode.ALT_HOLD if demo else best_pilot_mode(fc)
        if opts.mode not in fc.available_modes:
            fallback = best_pilot_mode(fc)
            print(f"{opts.mode.value} needs sensors this drone lacks: {fallback.value}")
            return fallback
        return opts.mode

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

    def _pick_quality(self, opts):
        from drone_sim.app.quality import AdaptiveQuality, gl_renderer_name, preset_for_gpu
        from drone_sim.sensors.camera import close_renderer, open_renderer

        if opts.quality != "auto":
            return AdaptiveQuality(opts.quality, enabled=False)
        probe = open_renderer(self.vehicle.sim.model, 64, 64, 0, 256)
        gpu = gl_renderer_name(probe)
        close_renderer(probe)
        start = preset_for_gpu(gpu)
        print(f"graphics: {gpu or 'unknown GPU'} -> quality {start} (auto)")
        return AdaptiveQuality(start, enabled=not opts.headless)

    def _renderer(self, role: str, w: int, h: int):
        """The renderer for ``role`` ("main" / "inset"), resized or re-created as needed."""
        q = self.quality.preset
        w, h = max(16, int(w)), max(16, int(h))
        r = self._renderers.get(role)
        if r is None:
            r = self._view_renderer_cls(
                self.vehicle.sim.model,
                w,
                h,
                self.vehicle.sim.airframe.arm_length,
                q.samples,
                q.shadow,
                q.shadow_range_m,
            )
            self._renderers[role] = r
            self.quality.hold()
        elif r.configure(w, h, q.samples, q.shadow, q.shadow_range_m):
            self.quality.hold()  # re-creating a renderer is slow: not a sign of a slow GPU
        return r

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
        elif cmd is Command.MODE_ACRO:
            v.set_mode(FlightMode.ACRO)
        elif cmd is Command.MODE_LOITER:
            # No GPS or flow: the switch position falls back to ALT_HOLD, not to whatever
            # mode the drone was in (a beginner flipping "up" expects a hold).
            loiter = FlightMode.LOITER in v.fc.available_modes
            v.set_mode(FlightMode.LOITER if loiter else best_pilot_mode(v.fc))
        elif cmd is Command.RC_OUTAGE:
            if v.rc is None:
                v.fc.say("no radio modelled (--no-rc-link)")
            else:
                v.rc.outage(v.state.time, RC_OUTAGE_S)
                v.fc.say(f"radio test: no signal for {RC_OUTAGE_S:.0f} s")
        elif cmd is Command.MISSION:
            if self.mission is not None and not self.mission.done:
                self._stop_mission("stopped by pilot")
            else:
                self._start_mission()
        elif cmd is Command.RESET:
            self._close_mission()
            was_guided = v.mode is FlightMode.GUIDED
            v.reset()
            if was_guided:  # a reset after a mission: the pilot's mode, not ALT_HOLD
                v.fc.mode = best_pilot_mode(v.fc)
            self.flight_time = 0.0
            self._rtf_samples.clear()  # sim time restarts at 0
            self.rtf = 1.0
            for r in self._renderers.values():
                r.reset_smoothing()
        elif cmd is Command.CAMERA:
            self.view = self.views[(self.views.index(self.view) + 1) % len(self.views)]
        elif cmd is Command.INSET:
            self.inset = self.insets[(self.insets.index(self.inset) + 1) % len(self.insets)]
            what = {"auto": "auto (the other view; the CV input in a mission)", "off": "off"}
            v.fc.say(f"small picture: {what.get(self.inset, INSET_TITLES.get(self.inset))}")
        elif cmd is Command.PAUSE:
            self.paused = not self.paused
        elif cmd is Command.HUD_MODE:
            i = self.hud_modes.index(self.hud_mode)
            self.hud_mode = self.hud_modes[(i + 1) % len(self.hud_modes)]
        elif cmd is Command.FULLSCREEN:
            self._toggle_fullscreen()
        elif cmd is Command.HELP:
            self.show_help = not self.show_help

    def _toggle_fullscreen(self) -> None:
        pg = self.pg
        if self.opts.headless:
            return
        if self.fullscreen:
            self.screen = pg.display.set_mode(self._windowed_size, pg.RESIZABLE)
            self._limit_window_size()
        else:
            self._windowed_size = self.screen.get_size()
            self.screen = pg.display.set_mode((0, 0), pg.FULLSCREEN)
        self.fullscreen = not self.fullscreen

    def _limit_window_size(self) -> None:
        """Below 640x360 the HUD's two columns no longer fit side by side."""
        if self.opts.headless:
            return
        try:
            with warnings.catch_warnings():  # pygame-ce marks the bridge as deprecated
                warnings.simplefilter("ignore", DeprecationWarning)
                self.pg.Window.from_display_module().minimum_size = MIN_WINDOW
        except Exception:  # older pygame / unusual drivers: only a convenience
            pass

    # ---- autonomous mission ------------------------------------------------------------
    def _start_mission(self) -> None:
        from drone_sim.companion.runtime import CommandChannel, VisionPipeline
        from drone_sim.missions.precision_landing import PrecisionLanding

        v = self.vehicle
        if v.state.crashed:
            v.fc.say("cannot start: crashed (press R)")
            return
        self._close_mission()
        seed = self.opts.seed + 100 * self._mission_runs
        dock = self.dock
        target = dock.target if dock is not None else None
        params = dock.params if dock is not None else None
        if self.opts.world and dock is None:
            v.fc.say("nothing to land on: this world has no dock (--dock)")
            return
        try:
            pipeline = VisionPipeline(v, seed=seed, detector=self.opts.detector, target=target)
        except ValueError as exc:
            v.fc.say(str(exc))
            return
        try:
            channel = CommandChannel(v, pipeline.onboard, seed=seed)
            self.mission = PrecisionLanding(v, pipeline, channel, params, seed=seed)
        except Exception:
            pipeline.close()
            raise
        self._mission_runs += 1
        if dock is not None:
            from drone_sim.dock import FOOT_TRAVEL_M, DockMonitor

            self._dock_monitor = DockMonitor(v.sim.model, v.sim.data, dock.dock, FOOT_TRAVEL_M)
            self._judge_at = None
            self.dock_result = None
        v.fc.say(f"precision landing: CV {pipeline.where}")

    def _stop_mission(self, why: str) -> None:
        m = self.mission
        if m is None or m.done:
            return
        m.cancel(why)
        v = self.vehicle
        mode = best_pilot_mode(v.fc)  # LOITER brakes and holds the spot
        if v.armed:
            v.set_mode(mode)
        v.fc.say(f"mission {why}: {mode.value}")

    def _close_mission(self) -> None:
        if self.mission is not None:
            self.mission.vision.close()
            self.mission = None
        self._dock_monitor = None

    def _mission_step(self) -> None:
        """One physics step with the mission, in run_landing's order (update, step, then
        the result is taken the step it ends), and the dock watched every step."""
        m, v = self.mission, self.vehicle
        running = m is not None and not m.done
        if running:
            m.update()
        v.step()
        if running and m.done:
            m.report()  # taken now: the window flies on, the result must not
            if v.mode is FlightMode.GUIDED:  # back to the pilot's mode for T, R, sticks
                v.set_mode(best_pilot_mode(v.fc))
        self._watch_dock()

    def _watch_dock(self) -> None:
        """After a landing on the dock: does it charge? Judged as `drone-sim dock` judges
        it, from MuJoCo's contacts once the drone has settled (SETTLE_S)."""
        from drone_sim.missions.docking import SETTLE_S

        mon, m, v = self._dock_monitor, self.mission, self.vehicle
        if mon is None or m is None or self.dock_result is not None:
            return
        mon.watch()
        if not m.done:
            return
        if self._judge_at is None:
            if m.report().error_m is None:  # never touched down
                self._dock_monitor = None
                return
            self._judge_at = v.state.time + SETTLE_S
        if v.state.time >= self._judge_at:
            r = mon.result(v.sim.body_id)
            if v.state.crashed:
                r = dataclasses.replace(r, charging=False, reason="crashed while settling")
            self.dock_result = r
            v.fc.say(("CHARGING: " if r.charging else "not charging: ") + r.reason)

    def _pilot_takes_over(self, sticks: Sticks) -> bool:
        return (
            max(abs(sticks.roll), abs(sticks.pitch), abs(sticks.yaw)) > TAKEOVER
            or abs(sticks.throttle - 0.5) > TAKEOVER
        )

    # ---- frame -------------------------------------------------------------------------
    def _context(self) -> FlightContext:
        fc = self.vehicle.fc
        hover = 0.5
        if fc.mode is FlightMode.ACRO:
            hover = fc.hover_stick(self.vehicle.state.battery_voltage)
        return FlightContext(
            mode=fc.mode, armed=fc.armed, airborne=fc.armed and not fc.landed, hover_throttle=hover
        )

    def _handle_events(self) -> None:
        pg = self.pg
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.running = False
            elif event.type == pg.VIDEORESIZE and not self.opts.headless and not self.fullscreen:
                self.screen = pg.display.set_mode(event.size, pg.RESIZABLE)
            for cmd in self.keyboard.handle_event(event):
                self._apply(cmd)

    def _render(self, dt: float) -> None:
        from drone_sim.app.hud import HudFrame

        v = self.vehicle
        w, h = self.screen.get_size()
        self.screen.fill((0, 0, 0))
        if self.view == "fpv":
            cw, ch = v.cfg.camera.resolution
            k = min(w / cw, h / ch)
            fw, fh = int(cw * k), int(ch * k)
            self._draw_view("fpv", ((w - fw) // 2, (h - fh) // 2, fw, fh), dt)
        else:
            self._draw_view(self.view, (0, 0, w, h), dt)

        m = self.mission
        inset = None
        if self.hud_mode != "off" and self.inset != "off":
            if self.inset == "auto":
                inset = self._cv_inset(m) if shows_cv(m, v.state.time) else None
                if inset is None:
                    inset = self._view_inset("chase" if self.view == "fpv" else "fpv", w, h, dt)
            else:
                inset = self._view_inset(self.inset, w, h, dt)
        self.hud.draw(
            self.screen,
            HudFrame(
                vehicle=v,
                sticks=self.sticks,
                view=self.view,
                input_name=self.sticks_source.describe(),
                flight_time=self.flight_time,
                fps=self.clock.get_fps() if not self.opts.headless else self.opts.fps,
                rtf=self.rtf,
                paused=self.paused,
                show_help=self.show_help,
                hint=v.state.time < 30.0 and self.opts.script is None and m is None,
                mode=self.hud_mode,
                mission=m,
                inset=inset,
            ),
        )
        self._frame_no += 1

    def _draw_view(self, view: str, rect: tuple[int, int, int, int], dt: float) -> None:
        """Render a 3D view into ``rect`` (x, y, w, h), at the preset's render scale."""
        pg, v = self.pg, self.vehicle
        x, y, w, h = rect
        k = self.quality.preset.render_scale
        rw, rh = max(16, round(w * k)), max(16, round(h * k))
        img = self._renderer("main", rw, rh).render(v.sim.data, view, v.state, dt)
        surf = pg.image.frombuffer(img, (rw, rh), "RGB")
        if (rw, rh) != (w, h):
            surf = pg.transform.smoothscale(surf, (w, h))
        self.screen.blit(surf, (x, y))

    def _cv_inset(self, m):
        """The frame exactly as the CV code received it, with its detection."""
        from drone_sim.app.hud import Inset

        res = m.vision.last_result
        if res is None:
            return None
        obs = res.observation
        age = (self.vehicle.state.time - res.frame.t_capture) * 1000
        polygon = point = None
        det = obs.detection if obs is not None else None
        if det is not None and hasattr(det, "corners"):
            corners = np.asarray(det.corners, dtype=float)
            polygon = [tuple(c) for c in corners]
            point = tuple(corners.mean(axis=0))
        elif det is not None:  # a helipad: its box
            x0, y0, x1, y1 = det.box
            polygon = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            point = (det.cx, det.cy)
        return Inset(
            image=res.frame.image,
            title="CV input" if obs is not None else "CV input · no target",
            note=f"{age:.0f} ms old",
            polygon=polygon,
            point=point,
            crosshair=True,
        )

    def _view_inset(self, view: str, w: int, h: int, dt: float):
        """Picture-in-picture of the other view (rendered every ``inset_every`` frames)."""
        from drone_sim.app.hud import Inset

        v = self.vehicle
        cam = {"fpv": v.cfg.camera, "down": v.cfg.down_camera}.get(view)
        if cam is not None:
            cw, ch = cam.resolution
            aspect = cw / ch
        else:
            aspect = 16 / 9
        iw, ih = self.hud.inset_size(w, h, aspect)
        key = (view, iw, ih)
        every = self.quality.preset.inset_every
        if self._inset_img is None or key != self._inset_key or self._frame_no % every == 0:
            self._inset_img = self._renderer("inset", iw, ih).render(v.sim.data, view, v.state, dt)
            self._inset_key = key
        return Inset(image=self._inset_img, title=INSET_TITLES[view])

    def _update_rtf(self, sim_time: float) -> None:
        """Simulated seconds per wall-clock second over the last ~2 s."""
        now = time.perf_counter()
        q = self._rtf_samples
        q.append((now, sim_time))
        while len(q) > 2 and now - q[0][0] > 2.0:
            q.popleft()
        wall = now - q[0][0]
        if wall > 0.5:
            self.rtf = (sim_time - q[0][1]) / wall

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
                if opts.headless:
                    real_dt = frame_dt
                else:
                    wall_dt = self.clock.tick(min(opts.fps, self.quality.preset.fps)) / 1000
                    real_dt = min(wall_dt, 0.1)  # a stalled frame must not jump the sim
                    changed = self.quality.update(wall_dt)
                    if changed:
                        fps = self.quality.measured_fps
                        v.fc.say(f"graphics: {fps:.0f} fps, lowering quality to {changed}")
                self._handle_events()
                sticks, commands = self.sticks_source.read(real_dt, self._context())
                for cmd in commands:
                    self._apply(cmd)
                self.sticks = sticks
                m = self.mission
                flying_mission = m is not None and not m.done
                if flying_mission and self._pilot_takes_over(sticks):
                    self._stop_mission("cancelled: pilot took over")
                    flying_mission = False
                if not flying_mission:
                    v.set_sticks(sticks)

                if self.paused or opts.headless:
                    self._rtf_samples.clear()
                    self.rtf = 1.0
                else:
                    self._update_rtf(v.state.time)
                if not self.paused:
                    self._sim_accum += real_dt
                    n = int(self._sim_accum / v.dt)
                    if n:
                        self._sim_accum -= n * v.dt
                        if flying_mission or self._dock_monitor is not None:
                            for _ in range(n):
                                self._mission_step()
                        else:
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
                judging = self._dock_monitor is not None and self.dock_result is None
                if opts.exit_when_done and m is not None and m.done and not judging:
                    self._linger += real_dt
                    if self._linger > 2.5:  # show the result for a moment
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
        if self.mission is not None:
            print(self.mission.report().summary())
        if self.dock_result is not None:
            r = self.dock_result
            print(("CHARGING: " if r.charging else "not charging: ") + r.reason)
        self._close_mission()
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


MIN_WINDOW = (640, 360)


def default_window_size(pygame) -> tuple[int, int]:
    """16:9 window filling 85 % of the screen, so the HUD is drawn large and sharp."""
    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
    except (pygame.error, IndexError, AttributeError):
        return 1280, 720
    # 85 % leaves room for the taskbar and title bar even on a 1024x600 netbook screen.
    w = max(MIN_WINDOW[0], int(min(dw * 0.85, dh * 0.85 * 16 / 9)))
    return w // 2 * 2, int(w * 9 / 16) // 2 * 2
