"""Heads-up display: cards around the edges, the 3D view stays free in the middle.

Layout (design pixels at 1280x720, scaled with the window)::

    ┌ status ┐                 ( attitude )                 ┌ battery ┐
    ├ flight ┤                 [ heading  ]                 ├ mission ┤
    │        │                   messages                   │         │
    │        │                                              │         │
    └ sticks · thrust · motors ┘      hint      └ camera / CV input ┘

``Tab`` cycles full -> minimal -> off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pygame

from drone_sim.app.ui import T, Ui
from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.input.keyboard import HELP_LINES
from drone_sim.physics.battery import EMPTY_V
from drone_sim.vehicle import Vehicle

HUD_MODES = ("full", "minimal", "off")
MODE_COLORS = {  # manual = plain, a hold = cyan (selected), the autopilot = magenta
    FlightMode.ANGLE: T.text,
    FlightMode.ALT_HOLD: T.cyan,
    FlightMode.LOITER: T.cyan,
    FlightMode.GUIDED: T.magenta,
    FlightMode.ACRO: T.amber,  # nothing levels the drone: a warning colour
}
HOLD_MODES = (FlightMode.ALT_HOLD, FlightMode.LOITER)  # they show the height they hold
MISSION_STEPS = ("TAKEOFF", "GOTO", "SEARCH", "ALIGN", "FINAL", "LANDED")
M = 14  # outer margin
COL = 292  # side column width
PAD = 14  # card padding
INSET_W = COL - 16  # picture-in-picture image width (card = column width)
DIVIDER = T.divider
INACTIVE = T.inactive
ADI_R = 42  # attitude ball radius
ADI_Y = M + 54  # its centre
TAPE_Y = ADI_Y + ADI_R + 16  # top of the heading tape under it
MSG_Y = TAPE_Y + 32  # first message below both


@dataclass
class Inset:
    """Picture-in-picture: a camera image with optional detection overlay (image pixels)."""

    image: np.ndarray
    title: str
    note: str = ""
    polygon: list | None = None
    point: tuple | None = None
    crosshair: bool = False


@dataclass
class HudFrame:
    vehicle: Vehicle
    sticks: Sticks
    view: str = "chase"
    input_name: str = ""
    flight_time: float = 0.0
    fps: float = 60.0
    rtf: float = 1.0  # simulated seconds per wall-clock second
    paused: bool = False
    show_help: bool = False
    hint: bool = False
    mode: str = "full"
    mission: object | None = None
    inset: Inset | None = None


def wind_text(air: np.ndarray) -> str:
    """Wind speed and where it comes FROM, compass-style (0 = +x, clockwise)."""
    speed = float(np.hypot(air[0], air[1]))
    if speed < 0.2:
        return "calm"
    from_deg = (-math.degrees(math.atan2(-air[1], -air[0]))) % 360
    return f"{speed:.1f} m/s · from {from_deg:03.0f}°"


def wind_screen_angle(air: np.ndarray, yaw: float) -> float:
    """Direction the air moves, on screen, with screen-up = the drone's nose (radians,
    0 = right, positive = clockwise, i.e. pygame's y-down convention)."""
    fwd = math.cos(yaw) * air[0] + math.sin(yaw) * air[1]
    left = -math.sin(yaw) * air[0] + math.cos(yaw) * air[1]
    return math.atan2(-fwd, -left)


class Hud:
    def __init__(self) -> None:
        self.ui = Ui()
        self._inset_cache: tuple = (None, None, None)  # (source array, size, surface)

    def inset_size(self, w: int, h: int, aspect: float) -> tuple[int, int]:
        """Size of the picture-in-picture image for a window ``w`` x ``h`` (aspect = w/h)."""
        self.ui.set_size(w, h)
        iw = self.ui.px(INSET_W)
        return iw, max(1, round(iw / aspect))

    # ---- entry point ------------------------------------------------------------------
    def draw(self, surf: pygame.Surface, f: HudFrame) -> None:
        w, h = surf.get_size()
        ui = self.ui
        ui.set_size(w, h)
        v = f.vehicle
        if f.mode != "off":
            y = self._status(surf, f)
            free_top = ui.px(M)  # where the right column has room for the inset
            if f.mode == "full":
                self._flight(surf, f, y + ui.px(10))
                self._attitude(surf, (w // 2, ui.px(ADI_Y)), ui.px(ADI_R), v.state.euler)
                self._heading_tape(surf, (w // 2, ui.px(TAPE_Y)), v.state.euler[2])
                free_top = self._battery(surf, f)
                if f.mission is not None:
                    free_top = self._mission(surf, f.mission, free_top + ui.px(10))
                self._controls(surf, f)
            else:
                self._compact(surf, f, y + ui.px(10))
            if f.inset is not None:
                self._inset(surf, f.inset, free_top + ui.px(10))
            self._messages(surf, f)
        self._overlays(surf, f)

    # ---- left column --------------------------------------------------------------------
    def _status(self, surf, f: HudFrame) -> int:
        ui, v = self.ui, f.vehicle
        fc = v.fc
        rect = pygame.Rect(ui.px(M), ui.px(M), ui.px(COL), ui.px(84))
        ui.card(surf, rect)
        x, y = rect.x + ui.px(PAD), rect.y + ui.px(11)
        right = rect.right - ui.px(PAD)
        t = f.flight_time
        timer = ui.text(
            surf,
            f"{int(t // 60):02d}:{int(t % 60):02d}",
            (right, y + ui.px(1)),
            13,
            T.text2,
            "mono",
            500,
            "topright",
        )
        name_w = timer.left - x - ui.px(10)
        ui.text(
            surf, self._fit(f.vehicle.cfg.name, 16.5, name_w, 600), (x, y), 16.5, T.text, "ui", 600
        )
        sub = ui.text(
            surf,
            f"{f.view} · {f.fps:.0f} fps",
            (right, y + ui.px(21)),
            10.5,
            T.text3,
            anchor="topright",
        )
        if f.input_name:
            name = self._fit(f.input_name, 10.5, sub.left - x - ui.px(10))
            ui.text(surf, name, (x, y + ui.px(21)), 10.5, T.text3)

        cy = rect.y + ui.px(48)
        r = ui.chip(surf, fc.mode.value.replace("_", " "), (x, cy), MODE_COLORS[fc.mode])
        status, color = self._status_text(v)
        r = ui.chip(surf, status, (r.right + ui.px(6), cy), color)
        if f.rtf < 0.95 and not f.paused:
            ui.chip(surf, f"sim ×{f.rtf:.2f}", (r.right + ui.px(6), cy), T.orange)
        return rect.bottom

    @staticmethod
    def _status_text(v: Vehicle) -> tuple[str, tuple]:
        st, fc = v.state, v.fc
        if st.crashed:
            return "CRASHED", T.red
        if not fc.armed:
            return "DISARMED", T.text2
        if fc.auto == "takeoff":
            return "TAKING OFF", T.amber
        if fc.auto == "land":
            return "LANDING", T.amber
        if fc.landed:
            return "ON GROUND", T.green
        return "FLYING", T.green

    def _flight(self, surf, f: HudFrame, top: int) -> None:
        ui, v = self.ui, f.vehicle
        st, fc = v.state, v.fc
        holding = fc.mode in HOLD_MODES and fc.armed and not fc.landed
        rows = 3 if holding else 2
        rect = pygame.Rect(ui.px(M), top, ui.px(COL), ui.px(2 * 54 + 26 + rows * 25))
        ui.card(surf, rect)
        x0, y0 = rect.x + ui.px(PAD), rect.y + ui.px(12)
        right = rect.right - ui.px(PAD)
        col = (right - x0) // 2
        tiles = [
            ("Altitude", f"{st.altitude:.2f}", "m"),
            ("Climb", f"{st.velocity[2]:+.2f}", "m/s"),
            ("Speed", f"{st.ground_speed:.2f}", "m/s"),
            ("Heading", f"{st.heading_deg:03.0f}", "°"),
        ]
        for i, (label, num, unit) in enumerate(tiles):
            tx = x0 + (i % 2) * col
            ty = y0 + (i // 2) * ui.px(54)
            ui.label(surf, label, (tx, ty))
            ui.value(surf, num, unit, (tx, ty + ui.px(15)), 21)

        y = y0 + 2 * ui.px(54) + ui.px(2)
        pygame.draw.line(surf, DIVIDER, (x0, y), (right, y))
        y += ui.px(9)
        roll, pitch = math.degrees(st.euler[0]), -math.degrees(st.euler[1])
        self._row(surf, "Attitude", f"R {roll:+5.1f}°  P {pitch:+5.1f}°", x0, right, y)
        y += ui.px(25)
        wt = wind_text(st.wind)
        r = self._row(surf, "Wind", wt, x0, right, y)
        if wt != "calm":
            ang = wind_screen_angle(st.wind, float(st.euler[2]))
            ui.arrow(surf, (r.left - ui.px(14), r.centery), ui.px(14), ang, T.cyan)
        if holding:
            y += ui.px(25)
            hold = fc.z_target - v.sim.airframe.rest_height
            self._row(surf, "Holding", f"{hold:.2f} m", x0, right, y)

    def _row(self, surf, label, value, x0, right, y) -> pygame.Rect:
        ui = self.ui
        ui.text(surf, label, (x0, y), 12.5, T.text2)
        return ui.text(surf, value, (right, y), 12.5, T.text, "mono", 500, "topright")

    def _compact(self, surf, f: HudFrame, top: int) -> None:
        ui, st = self.ui, f.vehicle.state
        rect = pygame.Rect(ui.px(M), top, ui.px(COL), ui.px(50))
        ui.card(surf, rect)
        x, y = rect.x + ui.px(PAD), rect.y + ui.px(13)
        col = (rect.width - 2 * ui.px(PAD)) // 3
        ui.value(surf, f"{st.altitude:.1f}", "m", (x, y), 18)
        ui.value(surf, f"{st.ground_speed:.1f}", "m/s", (x + col, y), 18)
        ui.value(
            surf,
            f"{st.battery_soc * 100:.0f}",
            "%",
            (x + 2 * col, y),
            18,
            self._battery_color(f.vehicle),
        )

    # ---- attitude indicator --------------------------------------------------------------
    def _attitude(self, surf, center, radius: int, euler) -> None:
        """Artificial horizon with a bank scale, drawn 3x supersampled for smooth edges.

        The scale is fixed; the white "sky pointer" turns with the horizon and points at
        the bank angle on it (as on an airliner's display). The amber symbol is the drone.
        """
        roll, pitch = float(euler[0]), float(euler[1])
        ss = 3
        k = self.ui.s * ss  # design pixels -> supersampled pixels
        R = radius * ss
        rim = round(12 * k)
        size = 2 * (R + rim)
        c = size / 2
        ball = pygame.Surface((size, size), pygame.SRCALPHA)
        ball.fill((*T.sky, 255))
        # FLU: +pitch = nose down -> the horizon moves up. +roll = right side down -> the
        # horizon tilts the other way (counter-clockwise on screen).
        off = max(-R, min(R, pitch / math.radians(40) * R))
        ang = -roll
        ux, uy = math.cos(ang), math.sin(ang)  # along the horizon line
        nx, ny = uy, -ux  # normal pointing to the sky (screen y is down)
        hx, hy = c + nx * off, c + ny * off  # horizon centre, `off` towards the sky
        far = size * 3
        pts = [
            (hx - ux * far, hy - uy * far),
            (hx + ux * far, hy + uy * far),
            (hx + ux * far - nx * far, hy + uy * far - ny * far),
            (hx - ux * far - nx * far, hy - uy * far - ny * far),
        ]
        pygame.draw.polygon(ball, (*T.ground, 255), pts)
        pygame.draw.line(ball, (238, 240, 244), pts[0], pts[1], 2 * ss)
        for deg in (-20, -15, -10, -5, 5, 10, 15, 20):  # pitch ladder
            o = deg / 40 * R
            lx, ly = hx + nx * o, hy + ny * o
            hw = R * (0.32 if deg % 10 == 0 else 0.14)
            pygame.draw.line(
                ball,
                (222, 226, 234),
                (lx - ux * hw, ly - uy * hw),
                (lx + ux * hw, ly + uy * hw),
                ss,
            )
        mask = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(mask, (255, 255, 255, 255), (c, c), R)
        ball.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)

        big = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(big, T.card, (c, c), R + rim)  # the bezel the scale sits on
        pygame.draw.circle(big, T.card_border, (c, c), R + rim, ss)
        big.blit(ball, (0, 0))
        for deg in (-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60):  # bank scale
            th = math.radians(deg)
            if deg == 0:  # the index: a small fixed triangle
                tip, base = R + 2 * k, R + 9 * k
                self.ui.triangle(
                    big, [(c, c - tip), (c - 4.5 * k, c - base), (c + 4.5 * k, c - base)], T.text
                )
                continue
            r1 = R + (8 if abs(deg) in (30, 60) else 5) * k
            st, ct = math.sin(th), math.cos(th)
            p0, p1 = (c + st * (R + 2 * k), c - ct * (R + 2 * k)), (c + st * r1, c - ct * r1)
            pygame.draw.line(big, T.text2, p0, p1, ss)
        # sky pointer: inside the ball, on the sky side, pointing out at the scale
        tip, base, half = R - 1.5 * k, R - 9 * k, 4.5 * k
        self.ui.triangle(
            big,
            [
                (c + nx * tip, c + ny * tip),
                (c + nx * base - ux * half, c + ny * base - uy * half),
                (c + nx * base + ux * half, c + ny * base + uy * half),
            ],
            (245, 246, 248),
        )
        # the drone: two wings and a dot, fixed
        wing = max(ss, round(3 * k))
        for sgn in (-1, 1):
            a, b = c + sgn * R * 0.18, c + sgn * R * 0.58
            pygame.draw.line(big, (8, 10, 14), (a, c), (b, c), wing + 2 * ss)
            pygame.draw.line(big, T.amber, (a, c), (b, c), wing)
        pygame.draw.circle(big, (8, 10, 14), (c, c), 3.5 * k + ss)
        pygame.draw.circle(big, T.amber, (c, c), 3.5 * k)
        small = pygame.transform.smoothscale(big, (size // ss, size // ss))
        surf.blit(small, small.get_rect(center=center))

    def _heading_tape(self, surf, midtop, yaw: float) -> None:
        """Compass tape under the horizon: 0 = +x, clockwise (as the heading readout)."""
        ui = self.ui
        heading = -math.degrees(float(yaw)) % 360
        rect = pygame.Rect(0, 0, ui.px(220), ui.px(24))
        rect.midtop = midtop
        ui.card(surf, rect, 6)
        cx, top = rect.centerx, rect.top
        per_deg = rect.width / 100  # +-50 deg in view
        clip = surf.get_clip()
        inner = rect.inflate(-ui.px(8), 0)
        surf.set_clip(inner)
        first = math.floor((heading - 55) / 5) * 5
        for d in range(first, first + 115, 5):
            x = cx + (d - heading) * per_deg
            dd = d % 360
            tick = 6 if dd % 30 == 0 else (4 if dd % 10 == 0 else 2.5)
            color = T.text2 if dd % 10 == 0 else T.text3
            pygame.draw.line(surf, color, (x, top + ui.px(3)), (x, top + ui.px(3 + tick)))
            if dd % 30 == 0:  # numbers only where they fit whole (no "00" cut at the edge)
                img = ui.render(f"{dd:03d}", 9, T.text2, "mono", 500)
                r = img.get_rect(midtop=(x, top + ui.px(10)))
                if inner.contains(r):
                    surf.blit(img, r)
        surf.set_clip(clip)
        # the readout box over the middle
        box = pygame.Rect(0, 0, ui.px(40), rect.height)
        box.center = rect.center
        ui.card(surf, box, 5, (12, 16, 22, 255), border=(*T.cyan, 150))
        ui.text(surf, f"{round(heading) % 360:03d}", box.center, 12, T.text, "mono", 600, "center")

    # ---- right column -------------------------------------------------------------------
    @staticmethod
    def _battery_color(v: Vehicle):
        cell = v.state.battery_voltage / v.cfg.battery.cells
        empty = EMPTY_V[v.cfg.battery.chemistry]
        return T.green if cell > empty + 0.2 else (T.amber if cell > empty else T.red)

    def _battery(self, surf, f: HudFrame) -> int:
        ui, v = self.ui, f.vehicle
        st, cfg = v.state, v.cfg
        w = surf.get_width()
        rect = pygame.Rect(w - ui.px(M + COL), ui.px(M), ui.px(COL), ui.px(151))
        ui.card(surf, rect)
        x, right = rect.x + ui.px(PAD), rect.right - ui.px(PAD)
        y = rect.y + ui.px(12)
        ui.label(surf, "Battery", (x, y))
        ui.text(
            surf,
            f"{cfg.battery.cells}S · {cfg.battery.capacity_mah:.0f} mAh",
            (right, y),
            11,
            T.text3,
            anchor="topright",
        )
        color = self._battery_color(v)
        cell = st.battery_voltage / cfg.battery.cells
        vr = ui.value(surf, f"{st.battery_voltage:.2f}", "V", (x, y + ui.px(16)), 23, color)
        ui.text(
            surf,
            f"{cell:.2f} V/cell",
            (right, vr.bottom - ui.px(3)),
            12,
            T.text2,
            "mono",
            500,
            "bottomright",
        )
        by = vr.bottom + ui.px(9)
        ui.bar(surf, pygame.Rect(x, by, right - x, ui.px(6)), st.battery_soc, color)
        y = by + ui.px(13)
        ui.text(surf, f"{st.battery_soc * 100:.0f} %", (x, y), 12.5, T.text, "mono")
        ui.text(
            surf, f"used {st.battery_used_mah:.0f} mAh", (right, y), 12, T.text2, anchor="topright"
        )
        y += ui.px(21)
        ui.text(
            surf, f"{st.battery_current:.1f} A · {st.power_w:.0f} W", (x, y), 12.5, T.text, "mono"
        )
        # Same reserve as the calculator: plan to land with 20 % left.
        remaining_ah = (st.battery_soc - 0.2) * cfg.battery.capacity_ah
        if st.battery_current > 0.5 and v.fc.armed:
            mins = max(remaining_ah, 0) / st.battery_current * 60
            ui.text(surf, f"≈ {mins:.1f} min left", (right, y), 12, T.text2, anchor="topright")
        y += ui.px(21)
        self._temperatures(surf, st, (x, y), right)
        return rect.bottom

    def _temperatures(self, surf, st, pos, right: int) -> None:
        """Pack / hottest motor / hottest ESC, coloured by how close they are to damage."""
        ui = self.ui
        if not st.motor_ok.all():
            out = np.flatnonzero(~st.motor_ok)
            dead = " ".join(f"M{i + 1}" for i in out) if len(out) <= 2 else f"{len(out)} MOTORS"
            ui.text(surf, f"{dead} OUT", (right, pos[1]), 12, T.red, "mono", 600, "topright")
        x, y = pos
        for name, temp, warm, hot in (
            ("pack", st.battery_temp_c, 45.0, 60.0),
            ("mot", float(np.max(st.motor_temp_c)), 90.0, 110.0),
            ("esc", float(np.max(st.esc_temp_c)), 80.0, 100.0),
        ):
            color = T.text if temp < warm else (T.amber if temp < hot else T.red)
            r = ui.text(surf, f"{name} ", (x, y), 11, T.text3)
            r = ui.text(surf, f"{temp:.0f}°", (r.right, y), 12, color, "mono")
            x = r.right + ui.px(9)

    def _mission(self, surf, m, top: int) -> int:
        from drone_sim.missions.precision_landing import Phase

        ui = self.ui
        vis, st, v = m.vision, m.vision.stats, m.v
        now = v.state.time
        w = surf.get_width()
        rect = pygame.Rect(w - ui.px(M + COL), top, ui.px(COL), ui.px(296))
        ui.card(surf, rect)
        x, right = rect.x + ui.px(PAD), rect.right - ui.px(PAD)
        y = rect.y + ui.px(12)
        ui.label(surf, "Precision landing", (x, y))
        color = {
            Phase.LANDED: T.green,
            Phase.CRASHED: T.red,
            Phase.ABORT: T.red,
            Phase.OFF_PAD: T.orange,
            Phase.LOST: T.amber,
            Phase.CANCELLED: T.text2,
        }.get(m.phase, T.cyan)
        ui.chip(surf, m.phase.value, (right, y - ui.px(4)), color, "topright", 10.5)

        # step tracker
        y += ui.px(30)
        steps = MISSION_STEPS
        cur = m.phase.value
        idx = steps.index(cur) if cur in steps else (3 if cur == "LOST" else -1)
        edge = ui.px(18)  # room for the first and last labels
        span = (right - x - 2 * edge) / (len(steps) - 1)
        for i in range(len(steps) - 1):
            pygame.draw.line(
                surf,
                T.green if i < idx else INACTIVE,
                (x + edge + i * span, y),
                (x + edge + (i + 1) * span, y),
                ui.px(2),
            )
        for i, name in enumerate(steps):
            cx = x + edge + i * span
            if i < idx or (i == idx and cur == "LANDED"):
                col = T.green
            elif i == idx:
                col = color
            else:
                col = INACTIVE
            ui.aa_circle(surf, (cx, y), ui.px(5 if i == idx else 4), col)
            ui.text(
                surf,
                name.title(),
                (cx, y + ui.px(9)),
                9.5,
                T.text if i == idx else T.text3,
                "ui",
                500,
                "midtop",
            )
        y += ui.px(30)
        if m.log:
            reason = m.log[-1][1].split(": ", 1)[-1]
            ui.text(surf, self._fit(reason, 11.5, right - x), (x, y), 11.5, T.text2)
        y += ui.px(26)

        # compute
        comp = vis.compute.cfg
        title = "Onboard compute" if vis.onboard else f"Ground station · via {v.cfg.link.type}"
        ui.label(surf, title, (x, y))
        y += ui.px(16)
        ui.text(surf, self._fit(comp.name, 12, right - x), (x, y), 12, T.text)
        y += ui.px(21)
        if vis.onboard:
            load = v.compute_load
            lc = T.green if load < 0.6 else (T.amber if load < 0.9 else T.red)
            txt = ui.text(
                surf,
                f"{load * 100:3.0f} % · {v.compute_power_w:.1f} W",
                (right, y),
                12,
                T.text,
                "mono",
                500,
                "topright",
            )
            ui.bar(surf, pygame.Rect(x, y + ui.px(5), txt.left - x - ui.px(12), ui.px(6)), load, lc)
        else:
            kbps = st.link_bytes * 8 / 1000 / max(now, 1e-3)
            ui.text(surf, f"video {kbps:.0f} kbit/s", (x, y), 12, T.text, "mono")
            ui.text(
                surf,
                f"loss {v.cfg.link.loss * 100:.0f} %",
                (right, y),
                12,
                T.text2,
                "mono",
                500,
                "topright",
            )
        y += ui.px(28)

        # vision pipeline
        ui.label(surf, "Vision", (x, y))
        y += ui.px(17)
        cam = vis.cam_cfg
        kv = [
            ("Latency", f"{st.last_latency * 1000:.0f} ms"),
            ("Results", f"{st.result_fps(now):.1f}/s"),
            ("Camera", f"{cam.resolution[0]}×{cam.resolution[1]}"),
            ("Blur", f"{st.last_blur_px:.1f} px"),
            ("Skipped", str(st.dropped_busy)),
            ("Lost", str(st.lost_link)),
        ]
        gap = ui.px(16)
        half = (right - x - gap) // 2
        for i, (k, val) in enumerate(kv):
            cx = x + (i % 2) * (half + gap)
            cy = y + (i // 2) * ui.px(20)
            ui.text(surf, k, (cx, cy), 11.5, T.text2)
            ui.text(surf, val, (cx + half, cy), 11.5, T.text, "mono", 500, "topright")
        y += 3 * ui.px(20) + ui.px(6)
        off = m.target_offset()
        if off is not None and not m.done:
            ui.text(surf, "Target", (x, y), 11.5, T.text2)
            ui.text(
                surf,
                f"{off[0]:+.2f} {off[1]:+.2f} m · h {m.height_above_pad():.1f} m",
                (right, y),
                11.5,
                T.magenta,
                "mono",
                500,
                "topright",
            )
        return rect.bottom

    def _fit(self, text: str, size: float, width: int, weight: int = 500) -> str:
        font = self.ui.font(size, "ui", weight)
        if font.size(text)[0] <= width:
            return text
        while text and font.size(text + "…")[0] > width:
            text = text[:-1]
        return text + "…"

    # ---- bottom -------------------------------------------------------------------------
    def _controls(self, surf, f: HudFrame) -> None:
        ui, v, sticks = self.ui, f.vehicle, f.sticks
        h = surf.get_height()
        box = ui.px(78)
        rect = pygame.Rect(ui.px(M), h - ui.px(M + 122), ui.px(330), ui.px(122))
        ui.card(surf, rect)
        x, y = rect.x + ui.px(PAD), rect.y + ui.px(PAD)
        self._stick(
            surf, pygame.Rect(x, y, box, box), sticks.yaw, sticks.throttle * 2 - 1, "Yaw · throttle"
        )
        self._stick(
            surf,
            pygame.Rect(x + box + ui.px(14), y, box, box),
            sticks.roll,
            sticks.pitch,
            "Roll · pitch",
        )
        bx = x + 2 * box + ui.px(34)
        fc = v.fc
        coll = fc.telemetry.get("collective", 0.0) if fc.armed else 0.0
        bw = ui.px(9)
        ui.bar(surf, pygame.Rect(bx, y, bw, box), coll, T.cyan, vertical=True)
        ui.text(surf, "Thrust", (bx + bw // 2, y + box + ui.px(6)), 10, T.text3, anchor="midtop")
        mx = bx + ui.px(28)
        for i, u in enumerate(v.state.throttle):
            cx = mx + i * ui.px(20)
            ui.bar(surf, pygame.Rect(cx, y, bw, box), float(u), T.text2, vertical=True)
            ui.text(
                surf, str(i + 1), (cx + bw // 2, y + box + ui.px(6)), 10, T.text3, anchor="midtop"
            )

    def _stick(self, surf, rect: pygame.Rect, x: float, y: float, label: str) -> None:
        ui = self.ui
        ui.card(surf, rect, 7, T.well)
        inset = ui.px(6)
        pygame.draw.line(
            surf, INACTIVE, (rect.centerx, rect.top + inset), (rect.centerx, rect.bottom - inset)
        )
        pygame.draw.line(
            surf, INACTIVE, (rect.left + inset, rect.centery), (rect.right - inset, rect.centery)
        )
        r = ui.px(6)
        px_ = rect.centerx + x * (rect.width / 2 - r - ui.px(3))
        py_ = rect.centery - y * (rect.height / 2 - r - ui.px(3))
        ui.aa_circle(surf, (px_, py_), r, T.cyan)
        ui.text(surf, label, (rect.centerx, rect.bottom + ui.px(6)), 10, T.text3, anchor="midtop")

    def _inset(self, surf, inset: Inset, top: int) -> None:
        """Bottom-right picture-in-picture, shrunk to the room left below ``top`` (in a
        short window the mission card leaves less); skipped if not even a small one fits."""
        ui = self.ui
        w, h = surf.get_size()
        img = inset.image
        ih0, iw0 = img.shape[:2]
        pad, cap = ui.px(8), ui.px(26)
        iw = ui.px(INSET_W)
        ih = max(1, round(iw * ih0 / iw0))
        room = h - ui.px(M) - top - pad - cap
        if room < ih:
            if room < ui.px(90):
                return
            ih, iw = room, max(1, round(room * iw0 / ih0))
        rect = pygame.Rect(0, 0, iw + 2 * pad, ih + pad + cap)
        rect.bottomright = (w - ui.px(M), h - ui.px(M))
        ui.card(surf, rect)
        ui.text(
            surf, inset.title, (rect.x + pad + ui.px(2), rect.y + ui.px(7)), 11.5, T.text, "ui", 600
        )
        if inset.note:
            ui.text(
                surf,
                inset.note,
                (rect.right - pad - ui.px(2), rect.y + ui.px(8)),
                11,
                T.text2,
                "mono",
                500,
                "topright",
            )
        # The CV frame changes at 15-30 Hz, the HUD redraws at 60: scale each image once.
        # Renderers return a new array per image, and holding it keeps the identity valid.
        src, size, frame = self._inset_cache
        if src is not img or size != (iw, ih):
            frame = pygame.image.frombuffer(np.ascontiguousarray(img), (iw0, ih0), "RGB")
            if (iw0, ih0) != (iw, ih):
                frame = pygame.transform.smoothscale(frame, (iw, ih))
            self._inset_cache = (img, (iw, ih), frame)
        ox, oy = rect.x + pad, rect.y + cap
        surf.blit(frame, (ox, oy))
        pygame.draw.rect(surf, DIVIDER, pygame.Rect(ox - 1, oy - 1, iw + 2, ih + 2), 1)
        k = iw / iw0
        if inset.crosshair:  # the camera's boresight
            cx, cy, a, gap = ox + iw // 2, oy + ih // 2, ui.px(8), ui.px(3)
            for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                pygame.draw.line(
                    surf, T.text, (cx + sx * gap, cy + sy * gap), (cx + sx * a, cy + sy * a)
                )
        if inset.polygon is not None:
            pts = [(ox + float(px_) * k, oy + float(py_) * k) for px_, py_ in inset.polygon]
            pygame.draw.polygon(surf, T.green, pts, max(2, ui.px(2)))
        if inset.point is not None:
            pt = (ox + float(inset.point[0]) * k, oy + float(inset.point[1]) * k)
            ui.aa_circle(surf, pt, ui.px(4), T.magenta)

    # ---- messages and overlays ---------------------------------------------------------
    def _messages(self, surf, f: HudFrame) -> None:
        ui, st, fc = self.ui, f.vehicle.state, f.vehicle.fc
        w = surf.get_width()
        recent = [(t, m) for t, m in fc.messages if st.time - t < 4.0][-3:]
        y = ui.px(MSG_Y) if f.mode == "full" else ui.px(M)
        for t, msg in recent:
            age = st.time - t
            alpha = 255 if age < 3.2 else max(0, int(255 * (4.0 - age) / 0.8))
            img = ui.render(msg, 13, T.text, "ui", 500).copy()
            img.set_alpha(alpha)
            pr = pygame.Rect(0, 0, img.get_width() + ui.px(28), img.get_height() + ui.px(12))
            pr.midtop = (w // 2, y)
            ui.pill(surf, pr, T.card, alpha)
            surf.blit(img, img.get_rect(center=pr.center))
            y = pr.bottom + ui.px(6)

    def _center_card(self, surf, title: str, sub: str, color, y_off: float = 0) -> None:
        ui = self.ui
        w, h = surf.get_size()
        t = ui.render(title, 28, color, "ui", 600)
        s = ui.render(sub, 14, T.text2, "ui", 500) if sub else None
        cw = max(t.get_width(), s.get_width() if s else 0) + ui.px(56)
        ch = t.get_height() + (s.get_height() + ui.px(8) if s else 0) + ui.px(36)
        rect = pygame.Rect(0, 0, cw, ch)
        rect.center = (w // 2, h // 2 + ui.px(y_off))
        ui.card(surf, rect, 14, (10, 13, 18, 236))
        surf.blit(t, t.get_rect(midtop=(rect.centerx, rect.y + ui.px(18))))
        if s:
            sy = rect.y + ui.px(18) + t.get_height() + ui.px(8)
            surf.blit(s, s.get_rect(midtop=(rect.centerx, sy)))

    def _overlays(self, surf, f: HudFrame) -> None:
        ui, v = self.ui, f.vehicle
        st, fc = v.state, v.fc
        w, h = surf.get_size()
        m = f.mission
        if st.crashed:
            self._center_card(surf, "Crashed", f"{st.crash_reason} · press R to reset", T.red)
        elif m is not None and m.phase.value == "LANDED":
            r = m.report()
            col = T.green if r.success else T.amber
            self._center_card(
                surf,
                f"Landed {r.error_m * 100:.0f} cm from the target",
                f"{r.flight_time_s:.1f} s · {r.energy_mah:.0f} mAh · target lost {r.losses}×",
                col,
                -120,
            )
        elif f.hint and not fc.armed and f.mode != "off" and not f.show_help:
            txt = "T  take off      Enter  arm      G  auto-land on the target      H  help"
            img = ui.render(txt, 12.5, T.text, "ui", 500)
            pr = pygame.Rect(0, 0, img.get_width() + ui.px(32), img.get_height() + ui.px(14))
            pr.midbottom = (w // 2, h - ui.px(M + 146))
            ui.pill(surf, pr, T.card)
            surf.blit(img, img.get_rect(center=pr.center))
        if f.paused:
            self._center_card(surf, "Paused", "P to continue", T.amber)
        if f.show_help:
            self._help(surf)

    def _help(self, surf) -> None:
        ui = self.ui
        w, h = surf.get_size()
        row = ui.px(27)
        rect = pygame.Rect(0, 0, ui.px(580), ui.px(72) + row * len(HELP_LINES))
        rect.center = (w // 2, h // 2)
        ui.card(surf, rect, 14, (10, 13, 18, 244))
        ui.text(
            surf,
            "Controls · Mode 2",
            (rect.centerx, rect.y + ui.px(18)),
            17,
            T.text,
            "ui",
            600,
            "midtop",
        )
        for i, (key, desc) in enumerate(HELP_LINES):
            y = rect.y + ui.px(58) + i * row
            ui.chip(surf, key, (rect.x + ui.px(28), y), T.cyan, size=10.5)
            ui.text(surf, desc, (rect.x + ui.px(176), y + ui.px(3)), 13, T.text)
