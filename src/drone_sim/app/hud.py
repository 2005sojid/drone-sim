"""Heads-up display drawn with pygame on top of the rendered view."""

from __future__ import annotations

import math

import pygame

from drone_sim.fc.controller import FlightMode, Sticks
from drone_sim.input.keyboard import HELP_LINES
from drone_sim.physics.battery import CELL_EMPTY_V
from drone_sim.vehicle import Vehicle

WHITE = (240, 240, 240)
DIM = (170, 175, 185)
GREEN = (90, 220, 120)
YELLOW = (250, 210, 80)
RED = (240, 80, 70)
CYAN = (90, 200, 240)
PANEL = (12, 14, 20, 170)


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    try:
        return pygame.font.SysFont("consolas,dejavusansmono,menlo,monospace", size, bold=bold)
    except Exception:
        return pygame.font.Font(None, size + 4)


class Hud:
    def __init__(self) -> None:
        self.f_small = _font(14)
        self.f = _font(16)
        self.f_big = _font(22, bold=True)
        self.f_huge = _font(40, bold=True)

    # ---- primitives --------------------------------------------------------------------
    def _panel(self, surf: pygame.Surface, rect: pygame.Rect) -> None:
        overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
        overlay.fill(PANEL)
        surf.blit(overlay, rect.topleft)

    def _text(self, surf, text, pos, color=WHITE, font=None, anchor="topleft"):
        img = (font or self.f).render(text, True, color)
        rect = img.get_rect(**{anchor: pos})
        surf.blit(img, rect)
        return rect

    def _bar(self, surf, rect: pygame.Rect, frac: float, color, vertical=False):
        pygame.draw.rect(surf, (50, 54, 62), rect, border_radius=3)
        frac = max(0.0, min(1.0, frac))
        if vertical:
            h = int(rect.height * frac)
            fill = pygame.Rect(rect.x, rect.bottom - h, rect.width, h)
        else:
            fill = pygame.Rect(rect.x, rect.y, int(rect.width * frac), rect.height)
        if fill.width > 0 and fill.height > 0:
            pygame.draw.rect(surf, color, fill, border_radius=3)

    def _stick_box(self, surf, center, size, x, y, label):
        rect = pygame.Rect(0, 0, size, size)
        rect.center = center
        pygame.draw.rect(surf, (40, 44, 52), rect, border_radius=6)
        pygame.draw.rect(surf, (90, 95, 105), rect, 1, border_radius=6)
        pygame.draw.line(surf, (70, 74, 82), (rect.centerx, rect.top), (rect.centerx, rect.bottom))
        pygame.draw.line(surf, (70, 74, 82), (rect.left, rect.centery), (rect.right, rect.centery))
        px = rect.centerx + int(x * (size / 2 - 6))
        py = rect.centery - int(y * (size / 2 - 6))
        pygame.draw.circle(surf, CYAN, (px, py), 6)
        self._text(surf, label, (rect.centerx, rect.bottom + 3), DIM, self.f_small, "midtop")

    # ---- widgets -----------------------------------------------------------------------
    def _status(self, v: Vehicle) -> tuple[str, tuple]:
        st, fc = v.state, v.fc
        if st.crashed:
            return "CRASHED", RED
        if not fc.armed:
            return "DISARMED", DIM
        if fc.auto == "takeoff":
            return "TAKING OFF", YELLOW
        if fc.auto == "land":
            return "LANDING", YELLOW
        if fc.landed:
            return "ARMED (on ground)", GREEN
        return "FLYING", GREEN

    def _attitude(self, surf, center, radius, roll, pitch):
        cx, cy = center
        pygame.draw.circle(surf, (35, 60, 95), center, radius)
        # Horizon line: rotate with -roll, shift with pitch (nose down => horizon moves up).
        off = max(-radius, min(radius, pitch / math.radians(45) * radius))
        ang = -roll
        dx, dy = math.cos(ang) * radius, math.sin(ang) * radius
        ox, oy = -math.sin(ang) * off, math.cos(ang) * off
        p1 = (cx - dx + ox, cy - dy - oy)
        p2 = (cx + dx + ox, cy + dy - oy)
        ground = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
        poly_offset = (cx - radius, cy - radius)
        far = 3 * radius
        nx, ny = math.sin(ang), -math.cos(ang)  # normal pointing to the sky side
        pts = [
            p1,
            p2,
            (p2[0] - nx * far, p2[1] - ny * far),
            (p1[0] - nx * far, p1[1] - ny * far),
        ]
        pygame.draw.polygon(
            ground, (120, 85, 50, 255), [(x - poly_offset[0], y - poly_offset[1]) for x, y in pts]
        )
        mask = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
        pygame.draw.circle(mask, (255, 255, 255, 255), (radius, radius), radius)
        ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surf.blit(ground, poly_offset)
        pygame.draw.line(surf, WHITE, p1, p2, 2)
        pygame.draw.line(surf, YELLOW, (cx - radius * 0.45, cy), (cx - radius * 0.12, cy), 3)
        pygame.draw.line(surf, YELLOW, (cx + radius * 0.12, cy), (cx + radius * 0.45, cy), 3)
        pygame.draw.circle(surf, YELLOW, center, 3)
        pygame.draw.circle(surf, (200, 200, 210), center, radius, 2)

    # ---- main entry --------------------------------------------------------------------
    def draw(
        self,
        surf: pygame.Surface,
        v: Vehicle,
        sticks: Sticks,
        *,
        view: str,
        input_name: str,
        flight_time: float,
        fps: float,
        show_help: bool,
        paused: bool,
        hint: bool,
    ) -> None:
        w, h = surf.get_size()
        st, fc, cfg = v.state, v.fc, v.cfg

        # Top-left: identity, mode, status.
        self._panel(surf, pygame.Rect(10, 10, 330, 96))
        self._text(surf, cfg.name, (20, 16), WHITE, self.f_big)
        mode_color = CYAN if fc.mode is FlightMode.ALT_HOLD else YELLOW
        self._text(surf, f"MODE  {fc.mode.value}", (20, 46), mode_color)
        status, color = self._status(v)
        self._text(surf, status, (20, 68), color, self.f_big)
        self._text(surf, f"view: {view}", (330, 16), DIM, self.f_small, "topright")
        self._text(surf, f"{fps:4.0f} fps", (330, 32), DIM, self.f_small, "topright")

        # Left: flight data.
        y0 = 116
        self._panel(surf, pygame.Rect(10, y0, 330, 168))
        rows = [
            ("ALT", f"{st.altitude:6.2f} m"),
            ("V/S", f"{st.velocity[2]:+6.2f} m/s"),
            ("SPEED", f"{st.ground_speed:6.2f} m/s  ({st.ground_speed * 3.6:4.0f} km/h)"),
            ("HDG", f"{st.heading_deg:6.0f} deg"),
            (
                "ATT",
                f"roll {math.degrees(st.euler[0]):+5.1f}  pitch {-math.degrees(st.euler[1]):+5.1f}",
            ),
        ]
        if fc.mode is FlightMode.ALT_HOLD and fc.armed and not fc.landed:
            rows.append(("HOLD", f"{fc.z_target - v.sim.airframe.rest_height:6.2f} m"))
        for i, (k, val) in enumerate(rows):
            self._text(surf, k, (20, y0 + 10 + i * 25), DIM)
            self._text(surf, val, (90, y0 + 10 + i * 25))

        # Right: battery and power.
        bx = w - 290
        self._panel(surf, pygame.Rect(bx, 10, 280, 170))
        cell = st.battery_voltage / cfg.battery.cells
        bcolor = GREEN if cell > 3.7 else (YELLOW if cell > CELL_EMPTY_V else RED)
        self._text(
            surf,
            f"BATTERY {cfg.battery.cells}S {cfg.battery.capacity_mah:.0f}mAh",
            (bx + 10, 16),
            DIM,
        )
        self._text(
            surf,
            f"{st.battery_voltage:5.2f} V   {cell:4.2f} V/cell",
            (bx + 10, 40),
            bcolor,
            self.f_big,
        )
        self._bar(surf, pygame.Rect(bx + 10, 72, 260, 12), st.battery_soc, bcolor)
        self._text(
            surf,
            f"{st.battery_soc * 100:3.0f} %   used {st.battery_used_mah:5.0f} mAh",
            (bx + 10, 90),
        )
        self._text(surf, f"{st.battery_current:5.1f} A   {st.power_w:6.0f} W", (bx + 10, 112))
        remaining_ah = st.battery_soc * cfg.battery.capacity_ah - 0.2 * cfg.battery.capacity_ah
        if st.battery_current > 0.5 and fc.armed:
            mins = max(remaining_ah, 0) / st.battery_current * 60
            self._text(surf, f"~{mins:4.1f} min left at this draw", (bx + 10, 134), DIM)
        self._text(
            surf,
            f"flight time {int(flight_time // 60):02d}:{int(flight_time % 60):02d}",
            (bx + 10, 154),
            DIM,
        )

        # Attitude indicator, top centre.
        self._attitude(surf, (w // 2, 70), 52, st.euler[0], st.euler[1])

        # Bottom: sticks + throttle + motors.
        by = h - 150
        self._panel(surf, pygame.Rect(10, by, 470, 140))
        self._stick_box(
            surf, (75, by + 60), 96, sticks.yaw, sticks.throttle * 2 - 1, "yaw / throttle"
        )
        self._stick_box(surf, (190, by + 60), 96, sticks.roll, sticks.pitch, "roll / pitch")
        coll = fc.telemetry.get("collective", 0.0) if fc.armed else 0.0
        self._text(surf, "THRUST", (248, by + 8), DIM, self.f_small)
        self._bar(surf, pygame.Rect(262, by + 26, 16, 90), coll, YELLOW, vertical=True)
        self._text(surf, "MOTORS", (300, by + 8), DIM, self.f_small)
        for i, u in enumerate(st.throttle):
            self._bar(surf, pygame.Rect(304 + i * 26, by + 26, 16, 90), u, CYAN, vertical=True)
            self._text(surf, str(i + 1), (312 + i * 26, by + 120), DIM, self.f_small, "midtop")
        self._text(surf, input_name, (470, by + 120), DIM, self.f_small, "topright")

        # Messages.
        recent = [m for t, m in fc.messages if st.time - t < 3.0][-3:]
        for i, msg in enumerate(recent):
            self._text(surf, msg, (w // 2, 140 + i * 24), WHITE, self.f, "midtop")

        if st.crashed:
            self._text(surf, "CRASHED", (w // 2, h // 2 - 30), RED, self.f_huge, "center")
            self._text(
                surf,
                f"{st.crash_reason} - press R to reset",
                (w // 2, h // 2 + 12),
                WHITE,
                self.f_big,
                "center",
            )
        elif not fc.armed and hint:
            self._text(
                surf,
                "Press T to take off, or Enter to arm and fly manually  (H = help)",
                (w // 2, h - 180),
                WHITE,
                self.f_big,
                "center",
            )
        if paused:
            self._text(surf, "PAUSED", (w // 2, h // 2), YELLOW, self.f_huge, "center")
        if show_help:
            self._help(surf)

    def _help(self, surf: pygame.Surface) -> None:
        w, h = surf.get_size()
        rect = pygame.Rect(0, 0, 520, 60 + 26 * len(HELP_LINES))
        rect.center = (w // 2, h // 2)
        self._panel(surf, rect)
        self._text(
            surf, "CONTROLS (Mode 2)", (rect.centerx, rect.y + 14), WHITE, self.f_big, "midtop"
        )
        for i, (key, desc) in enumerate(HELP_LINES):
            y = rect.y + 50 + i * 26
            self._text(surf, key, (rect.x + 30, y), YELLOW)
            self._text(surf, desc, (rect.x + 150, y))
