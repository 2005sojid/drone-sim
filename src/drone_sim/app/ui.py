"""Drawing toolkit for the HUD: theme, scalable fonts, anti-aliased widgets.

Everything is sized in *design pixels* for a 1280x720 window and multiplied by ``Ui.s``,
so the HUD stays readable from a small laptop window to a maximised 4K one. pygame's
primitives are not anti-aliased, so round shapes are drawn supersampled and scaled down.

The look borrows from a glass cockpit: dark, quiet panels so the 3D view stays the main
thing, numbers in a monospace face, and colour only where it means something (below).
"""

from __future__ import annotations

import math
from pathlib import Path

import pygame
import pygame.gfxdraw

FONT_DIR = Path(__file__).parent / "fonts"
FONT_FILES = {
    ("ui", 400): "Inter-Regular.ttf",
    ("ui", 500): "Inter-Medium.ttf",
    ("ui", 600): "Inter-SemiBold.ttf",
    ("mono", 500): "JetBrainsMono-Medium.ttf",
    ("mono", 600): "JetBrainsMono-SemiBold.ttf",
}


class Theme:
    """Colours. The accents follow the avionics convention: cyan = selected / commanded,
    green = normal / engaged, amber = caution, red = warning, magenta = guidance (the
    target the autopilot flies to). Everything else is a shade of grey."""

    card = (12, 16, 22, 214)
    card_border = (255, 255, 255, 20)
    well = (255, 255, 255, 11)  # recessed areas: stick boxes
    track = (36, 42, 52)  # bar tracks (opaque: pygame does not blend on a plain surface)
    divider = (40, 46, 57)
    inactive = (62, 70, 84)
    text = (229, 234, 240)
    text2 = (146, 156, 170)
    text3 = (98, 108, 123)
    cyan = (84, 205, 235)
    green = (70, 212, 142)
    amber = (243, 180, 72)
    orange = (240, 136, 74)
    red = (240, 100, 100)
    magenta = (222, 125, 240)
    sky = (44, 98, 156)
    ground = (108, 78, 52)


T = Theme


def tint(color, alpha: int) -> tuple[int, int, int, int]:
    return (color[0], color[1], color[2], alpha)


class Ui:
    """Scaled fonts and widgets bound to one screen size."""

    def __init__(self) -> None:
        self.s = 1.0
        self._fonts: dict[tuple, pygame.font.Font] = {}
        self._text_cache: dict[tuple, pygame.Surface] = {}
        self._card_cache: dict[tuple, pygame.Surface] = {}

    # ---- scale -------------------------------------------------------------------------
    def set_size(self, w: int, h: int) -> None:
        s = max(0.8, min(3.0, min(w / 1280, h / 720)))
        if abs(s - self.s) > 1e-3:
            self.s = s
            self._fonts.clear()
            self._text_cache.clear()
            self._card_cache.clear()

    def px(self, v: float) -> int:
        return max(1, round(v * self.s))

    # ---- text --------------------------------------------------------------------------
    def font(self, size: float, family: str = "ui", weight: int = 500) -> pygame.font.Font:
        key = (family, weight, self.px(size))
        f = self._fonts.get(key)
        if f is None:
            path = FONT_DIR / FONT_FILES[(family, weight)]
            try:
                f = pygame.font.Font(path, key[2])
            except (OSError, FileNotFoundError):  # missing package data: never crash the HUD
                f = pygame.font.Font(None, round(key[2] * 1.3))
            self._fonts[key] = f
        return f

    def render(
        self, text: str, size: float, color, family="ui", weight=500, tracking: float = 0.0
    ) -> pygame.Surface:
        """Text as an image. ``tracking`` spaces the letters apart (design pixels)."""
        key = (text, size, color, family, weight, tracking)
        img = self._text_cache.get(key)
        if img is None:
            if len(self._text_cache) > 3000:
                self._text_cache.clear()
            font = self.font(size, family, weight)
            if tracking and len(text) > 1:
                img = self._tracked(font, text, color, tracking * self.s)
            else:
                img = font.render(text, True, color)
            self._text_cache[key] = img
        return img

    @staticmethod
    def _tracked(font, text: str, color, gap: float) -> pygame.Surface:
        glyphs = [font.render(ch, True, color) for ch in text]
        x, xs = 0.0, []
        for g in glyphs:
            xs.append(round(x))
            x += g.get_width() + gap
        img = pygame.Surface((max(1, round(x - gap)), font.get_height()), pygame.SRCALPHA)
        for g, gx in zip(glyphs, xs, strict=True):
            # MAX, not alpha blending: the glyphs do not overlap and the target is empty,
            # so this copies them exactly (blending would darken their soft edges).
            img.blit(g, (gx, 0), special_flags=pygame.BLEND_RGBA_MAX)
        return img

    def text(
        self, surf, text, pos, size=13, color=T.text, family="ui", weight=500, anchor="topleft"
    ) -> pygame.Rect:
        img = self.render(text, size, color, family, weight)
        rect = img.get_rect(**{anchor: pos})
        surf.blit(img, rect)
        return rect

    def label(self, surf, text, pos, color=T.text3, anchor="topleft") -> pygame.Rect:
        """Small upper-case section label, letter-spaced like an instrument legend."""
        img = self.render(text.upper(), 9.5, color, "ui", 600, tracking=1.1)
        rect = img.get_rect(**{anchor: pos})
        surf.blit(img, rect)
        return rect

    def value(
        self, surf, number: str, unit: str, pos, size=21, color=T.text, anchor="topleft"
    ) -> pygame.Rect:
        """A big monospace number followed by a small unit, baseline-aligned."""
        num = self.render(number, size, color, "mono", 600)
        rect = num.get_rect(**{anchor: pos})
        surf.blit(num, rect)
        if unit:
            u = self.render(unit, size * 0.52, T.text3, "ui", 500)
            ur = u.get_rect(left=rect.right + self.px(4), bottom=rect.bottom - self.px(size * 0.12))
            surf.blit(u, ur)
            rect = rect.union(ur)
        return rect

    # ---- shapes ------------------------------------------------------------------------
    def card(
        self,
        surf,
        rect: pygame.Rect,
        radius: float = 8,
        color=T.card,
        alpha: int = 255,
        border=T.card_border,
    ) -> None:
        """Rounded card. ``alpha`` fades the whole card (cached once, not per fade step)."""
        key = (rect.size, radius, color, border)
        img = self._card_cache.get(key)
        if img is None:
            if len(self._card_cache) > 200:  # varying sizes (messages): stay bounded
                self._card_cache.clear()
            ss = 2  # supersample the rounded corners
            w, h = rect.size
            big = pygame.Surface((w * ss, h * ss), pygame.SRCALPHA)
            r = self.px(radius) * ss
            pygame.draw.rect(big, color, big.get_rect(), border_radius=r)
            if border is not None:
                pygame.draw.rect(big, border, big.get_rect(), width=ss, border_radius=r)
            img = pygame.transform.smoothscale(big, (w, h))
            self._card_cache[key] = img
        if alpha < 255:
            img = img.copy()
            img.set_alpha(max(0, alpha))
        surf.blit(img, rect.topleft)

    def pill(self, surf, rect: pygame.Rect, color, alpha: int = 255, border=T.card_border) -> None:
        self.card(surf, rect, rect.height / 2 / self.s, color, alpha, border)

    def chip(self, surf, text: str, pos, color, anchor="topleft", size=10.5) -> pygame.Rect:
        """An annunciator: a letter-spaced word in a faintly lit, outlined box."""
        img = self.render(text, size, color, "ui", 600, tracking=0.8)
        padx, pady = self.px(8), self.px(4)
        rect = pygame.Rect(0, 0, img.get_width() + 2 * padx, img.get_height() + 2 * pady)
        setattr(rect, anchor, pos)
        self.card(surf, rect, 5, tint(color, 30), border=tint(color, 110))
        surf.blit(img, img.get_rect(center=rect.center))
        return rect

    def bar(self, surf, rect: pygame.Rect, frac: float, color, vertical=False) -> None:
        frac = max(0.0, min(1.0, frac))
        r = min(rect.width, rect.height) // 2
        pygame.draw.rect(surf, T.track, rect, border_radius=r)
        if vertical:
            hh = round(rect.height * frac)
            fill = pygame.Rect(rect.x, rect.bottom - hh, rect.width, hh)
        else:
            fill = pygame.Rect(rect.x, rect.y, round(rect.width * frac), rect.height)
        if fill.width > 0 and fill.height > 0:
            pygame.draw.rect(surf, color, fill, border_radius=r)

    def aa_circle(self, surf, center, radius: int, color, filled=True) -> None:
        x, y = round(center[0]), round(center[1])
        if filled:
            pygame.gfxdraw.filled_circle(surf, x, y, radius, color)
        pygame.gfxdraw.aacircle(surf, x, y, radius, color)

    def aa_line(self, surf, p1, p2, color, width: int = 1) -> None:
        if width <= 1:
            pygame.draw.aaline(surf, color, p1, p2)
            return
        # a thick anti-aliased line as a filled polygon with aa edges
        (x1, y1), (x2, y2) = p1, p2
        ang = math.atan2(y2 - y1, x2 - x1)
        dx, dy = math.sin(ang) * width / 2, -math.cos(ang) * width / 2
        pts = [(x1 + dx, y1 + dy), (x2 + dx, y2 + dy), (x2 - dx, y2 - dy), (x1 - dx, y1 - dy)]
        pygame.gfxdraw.aapolygon(surf, pts, color)
        pygame.gfxdraw.filled_polygon(surf, pts, color)

    def triangle(self, surf, pts, color) -> None:
        pygame.gfxdraw.aapolygon(surf, pts, color)
        pygame.gfxdraw.filled_polygon(surf, pts, color)

    def arrow(self, surf, center, length: float, angle: float, color) -> None:
        """Arrow pointing along ``angle`` (screen radians, 0 = right, positive = clockwise)."""
        cx, cy = center
        c, s = math.cos(angle), math.sin(angle)
        tip = (cx + c * length / 2, cy + s * length / 2)
        tail = (cx - c * length / 2, cy - s * length / 2)
        head = length * 0.45
        left = (tip[0] - c * head - s * head * 0.6, tip[1] - s * head + c * head * 0.6)
        right = (tip[0] - c * head + s * head * 0.6, tip[1] - s * head - c * head * 0.6)
        self.aa_line(
            surf,
            tail,
            (tip[0] - c * head * 0.5, tip[1] - s * head * 0.5),
            color,
            max(2, self.px(2)),
        )
        self.triangle(surf, [tip, left, right], color)
