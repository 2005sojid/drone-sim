"""HUD layout and graphics presets. The HUD is drawn on a plain surface: no window, no GL."""

import math
import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

from drone_sim.app.hud import HUD_MODES, Hud, HudFrame, Inset, wind_screen_angle, wind_text  # noqa: E402
from drone_sim.app.quality import PRESETS, AdaptiveQuality, preset_for_gpu  # noqa: E402
from drone_sim.app.ui import FONT_DIR, FONT_FILES  # noqa: E402
from drone_sim.fc.controller import Sticks  # noqa: E402
from drone_sim.vehicle import Vehicle  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _pygame():
    pygame.init()
    yield
    pygame.quit()


def test_fonts_ship_with_the_package():
    for name in FONT_FILES.values():
        assert (FONT_DIR / name).is_file(), name


@pytest.mark.parametrize("size", [(1024, 600), (1280, 720), (1920, 1080), (2560, 1440)])
@pytest.mark.parametrize("mode", HUD_MODES)
def test_hud_draws_at_any_size_and_mode(size, mode):
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    surf = pygame.Surface(size)
    # A detection overlay given as numpy float32, as detectors produce (pygame rejects them).
    box = np.array([(40, 30), (120, 30), (120, 100), (40, 100)], np.float32)
    inset = Inset(
        image=np.zeros((240, 320, 3), np.uint8),
        title="CV input",
        note="12 ms",
        polygon=list(box),
        point=tuple(box.mean(axis=0)),
        crosshair=True,
    )
    Hud().draw(surf, HudFrame(v, Sticks(), mode=mode, inset=inset, show_help=True, rtf=0.5))


def test_hud_cards_scale_with_the_window():
    v = Vehicle("quad5_pi5_hailo", sensors="ideal")
    hud = Hud()
    sizes = []
    for w, h in ((1280, 720), (2560, 1440)):
        hud.draw(pygame.Surface((w, h)), HudFrame(v, Sticks()))
        sizes.append(hud.inset_size(w, h, 4 / 3)[0])
    assert sizes[1] == pytest.approx(2 * sizes[0], abs=2)


def test_wind_text_names_the_direction_it_comes_from():
    assert wind_text(np.array([0.0, 0.0, 0.0])) == "calm"
    assert wind_text(np.array([-5.0, 0.0, 0.0])).endswith("from 000°")  # from +x
    assert wind_text(np.array([0.0, 5.0, 0.0])).endswith("from 090°")  # from -y (clockwise)


def test_wind_arrow_is_relative_to_the_nose():
    # Air moving towards -x while the nose points +x: a headwind, the arrow points back
    # (screen down = +pi/2 in pygame's y-down convention).
    assert wind_screen_angle(np.array([-5.0, 0.0, 0.0]), 0.0) == pytest.approx(math.pi / 2)
    # Same air, nose turned to +y (yaw 90 deg left): it now comes from the right.
    assert wind_screen_angle(np.array([-5.0, 0.0, 0.0]), math.pi / 2) == pytest.approx(math.pi)


@pytest.mark.parametrize(
    ("gpu", "preset"),
    [
        ("NVIDIA GeForce RTX 5070 Ti/PCIe/SSE2", "high"),
        ("AMD Radeon RX 7800 XT", "high"),
        ("Intel(R) Iris(R) Xe Graphics", "medium"),
        ("Intel(R) UHD Graphics 620", "medium"),
        ("AMD Radeon(TM) Graphics", "medium"),
        ("llvmpipe (LLVM 15.0.7, 256 bits)", "low"),
        ("", "medium"),
    ],
)
def test_auto_quality_from_the_gpu_name(gpu, preset):
    assert preset_for_gpu(gpu) == preset


def test_adaptive_quality_steps_down_only_when_slow():
    q = AdaptiveQuality("high", enabled=True)
    for _ in range(600):  # 10 s at 60 fps: fine
        assert q.update(1 / 60) is None
    changes = [q.update(1 / 30) for _ in range(400)]  # 30 fps, target 60
    assert "medium" in changes and q.name in ("medium", "low")
    q = AdaptiveQuality("low", enabled=True)
    assert all(q.update(0.5) is None for _ in range(50))  # nothing below low
    assert AdaptiveQuality("high", enabled=False).update(1.0) is None


def test_adaptive_quality_ignores_a_single_hitch():
    """A window drag or a resize stalls one frame for a second or more: that must not
    lower the quality for the rest of the session (it only ever steps down)."""
    q = AdaptiveQuality("high", enabled=True)
    for _ in range(600):
        q.update(1 / 60)
    q.update(1.5)
    q.update(3.0)
    for _ in range(1200):
        assert q.update(1 / 60) is None
    assert q.name == "high"
    q.hold()  # renderers re-created: the next seconds do not count
    assert all(q.update(0.2) is None for _ in range(15))
    # A GPU that is slow on *every* frame (even 4 fps) still steps down.
    q = AdaptiveQuality("medium", enabled=True)
    assert "low" in [q.update(0.25) for _ in range(60)]


def test_presets_get_cheaper_down_the_list():
    lo, mid, hi = PRESETS["low"], PRESETS["medium"], PRESETS["high"]
    assert lo.samples <= mid.samples <= hi.samples
    assert lo.shadow <= mid.shadow <= hi.shadow
    assert lo.render_scale <= mid.render_scale <= hi.render_scale


def test_attitude_indicator_shows_pitch_and_bank_the_right_way():
    """Read the ball's pixels: sky is blue, ground brown. FLU, +pitch = nose down,
    +roll = right side down (the horizon then rises on the right, as seen from inside)."""
    hud = Hud()
    hud.ui.set_size(1280, 720)
    r = 42

    def looks_at(roll_deg, pitch_deg, dx, dy):
        surf = pygame.Surface((200, 200))
        euler = np.radians([roll_deg, pitch_deg, 0.0])
        hud._attitude(surf, (100, 100), r, euler)
        red, _, blue, _ = surf.get_at((round(100 + dx * r), round(100 + dy * r)))
        return "sky" if blue > red else "ground"

    # Points right of the pitch ladder and the wings, in ball radii (screen y down).
    assert looks_at(0, 0, 0.4, -0.3) == "sky"
    assert looks_at(0, 0, 0.4, 0.3) == "ground"
    assert looks_at(0, 20, 0.4, -0.3) == "ground"  # nose down: the horizon moves up
    assert looks_at(0, -20, 0.4, 0.3) == "sky"  # nose up: it moves down
    assert looks_at(30, 0, 0.5, -0.15) == "ground"  # right bank: higher on the right
    assert looks_at(-30, 0, 0.5, -0.15) == "sky"


def test_the_cv_picture_goes_away_after_a_mission():
    from types import SimpleNamespace

    from drone_sim.app.app import CV_INSET_HOLD_S, shows_cv

    assert not shows_cv(None, 5.0)
    assert shows_cv(SimpleNamespace(done=False, phase_t=0.0), 100.0)  # running
    ended = SimpleNamespace(done=True, phase_t=10.0)
    assert shows_cv(ended, 10.0 + CV_INSET_HOLD_S / 2)  # the last frame, briefly
    assert not shows_cv(ended, 10.0 + CV_INSET_HOLD_S + 0.1)  # then the other camera
