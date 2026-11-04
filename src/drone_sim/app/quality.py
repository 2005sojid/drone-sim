"""Graphics presets for the window, from a laptop's integrated GPU to a desktop card.

They change only how the *window* is drawn. The simulation, and the CV camera the
autopilot sees, are identical in every preset: a slow PC gives the same flight results,
it just runs them slower than real time (shown as ``sim ×0.7`` in the HUD).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

QUALITY_CHOICES = ("auto", "low", "medium", "high")


@dataclass(frozen=True)
class Quality:
    name: str
    render_scale: float  # 3D view resolution relative to the window (HUD is always sharp)
    samples: int  # MSAA samples of the 3D view
    shadow: int  # shadow map size, px
    shadow_range_m: float  # shadows within this distance of the drone; smaller = sharper
    fps: int  # frame rate cap
    inset_every: int  # draw the picture-in-picture view every N frames


PRESETS = {
    "low": Quality("low", 0.75, 2, 2048, 4.0, 30, 3),
    "medium": Quality("medium", 1.0, 4, 4096, 5.0, 60, 2),
    "high": Quality("high", 1.0, 8, 8192, 7.0, 60, 1),
}
ORDER = ("low", "medium", "high")

_SOFTWARE = ("llvmpipe", "softpipe", "swrast", "basic render", "gdi generic", "mesa offscreen")
_DISCRETE = ("nvidia", "geforce", "quadro", "rtx", "radeon rx", "radeon pro", "arc(tm) a", "arc a")


def preset_for_gpu(renderer: str) -> str:
    """Starting preset for ``auto`` from the OpenGL renderer string."""
    r = renderer.lower()
    if any(k in r for k in _SOFTWARE):
        return "low"
    if any(k in r for k in _DISCRETE):
        return "high"
    return "medium"  # integrated graphics: Intel Iris Xe / UHD, AMD Radeon Graphics, ...


def gl_renderer_name(mj_renderer) -> str:
    """OpenGL renderer string of a MuJoCo renderer's context ("" if it cannot be read)."""
    try:
        from OpenGL.GL import GL_RENDERER, glGetString

        ctx = getattr(mj_renderer, "_gl_context", None)
        if ctx is not None:
            ctx.make_current()
        name = glGetString(GL_RENDERER)
        return name.decode(errors="replace") if isinstance(name, bytes) else str(name or "")
    except Exception:  # detection is best-effort; never block the window
        return ""


class AdaptiveQuality:
    """In ``auto`` mode, step down one preset when the window cannot hold its frame rate.

    It only steps down, never up, so it cannot oscillate. It judges the *median* frame
    time over a few seconds, so a single hitch (window drag, a resize, the OS) does not
    count, but a GPU that is slow on every frame does. It waits after start and after each
    change or renderer re-creation, because those first frames are slow.
    """

    WARMUP_S = 4.0
    WINDOW_S = 3.0
    MIN_FRAMES = 15  # so that a couple of long hitches never make up the median
    THRESHOLD = 0.8  # fraction of the target fps

    def __init__(self, start: str, enabled: bool) -> None:
        self.name = start
        self.enabled = enabled
        self._settle = self.WARMUP_S
        self._t = 0.0
        self._dts: list[float] = []
        self.measured_fps = 0.0  # median-based fps of the last full window

    @property
    def preset(self) -> Quality:
        return PRESETS[self.name]

    def hold(self) -> None:
        """Ignore the next few seconds (renderers were just re-created)."""
        self._settle = self.WARMUP_S
        self._t, self._dts = 0.0, []

    def update(self, wall_dt: float) -> str | None:
        """Feed the wall-clock frame time. Returns the new preset name when it changes."""
        if not self.enabled or self.name == ORDER[0]:
            return None
        if self._settle > 0:
            self._settle -= wall_dt
            return None
        self._t += wall_dt
        self._dts.append(wall_dt)
        if self._t < self.WINDOW_S or len(self._dts) < self.MIN_FRAMES:
            return None
        dts = sorted(self._dts)
        median = dts[len(dts) // 2]
        self._t, self._dts = 0.0, []
        self.measured_fps = 1.0 / median if median > 0 else math.inf
        if self.measured_fps >= self.THRESHOLD * self.preset.fps:
            return None
        self.name = ORDER[ORDER.index(self.name) - 1]
        self.hold()
        return self.name
