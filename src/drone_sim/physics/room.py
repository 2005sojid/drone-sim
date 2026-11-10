"""Rooms and yards: procedural places for indoor flying and docking.

A ``Room`` is a floor with a surface (carpet, laminate, plain tiles; grass, paving,
concrete in a yard), walls with furniture along them, and indoor light. Its textures are
drawn here from a seed (no image files), so the same seed gives the same room.

What the floor does to the drone: the optical-flow sensor needs texture. Each surface
carries the flow error it gives (``flow_noise_per_m``, sensors/estimator.py), measured
where a measurement exists (carpet and a plain table: BatDeck, arXiv 2412.10048) and an
estimate [E] otherwise. A yard also takes the ToF rangefinder's range down in sunlight
(VL53L1X: 1.66 m at moderate ambient light, 0.73 m in strong light, ST DS12385).

Limits: the flow and the rangefinder are taken over the floor plane, so the flight area
is kept clear of furniture (it stands along the walls); there is no ceiling geometry (the
mission keeps below ``height_m``).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Surface:
    name: str
    flow_noise_per_m: float  # optical-flow velocity error per metre of height (+0.02 m/s)
    source: str  # where that number comes from
    outdoor: bool = False


SURFACES: dict[str, Surface] = {
    s.name: s
    for s in (
        # BatDeck: fused flow, 0.001 (m/s)^2 MSE at 0.55 m over carpet -> ~0.032 m/s.
        Surface("carpet", 0.022, "measured (BatDeck, carpet)"),
        # Wood grain and plank seams: texture, but finer and lower in contrast than a
        # carpet's. No measurement found: between carpet and the profile's 0.04 [E].
        Surface("laminate", 0.04, "estimate"),
        # BatDeck: 0.082 (m/s)^2 over a plain table -> ~0.29 m/s.
        Surface("plain", 0.5, "measured (BatDeck, plain table)"),
        Surface("grass", 0.04, "estimate", outdoor=True),
        Surface("paving", 0.03, "estimate", outdoor=True),
        Surface("concrete", 0.05, "estimate", outdoor=True),
    )
}

TEXTURE_PX = 1024
TEXTURE_M = 2.0  # one texture tile covers 2 x 2 m: ~2 mm per pixel


@functools.lru_cache(maxsize=16)
def surface_png(name: str, seed: int = 0) -> bytes:
    """A 2 x 2 m tile of the surface, seamless enough for a floor."""
    rng = np.random.default_rng(seed)
    n = TEXTURE_PX

    def noise(scale_px: float, amp: float) -> np.ndarray:
        """Smooth noise with features ~scale_px across, wrapped so the tile repeats."""
        k = max(2, int(n / scale_px))
        small = rng.standard_normal((k, k)).astype(np.float32)
        big = cv2.resize(np.tile(small, (3, 3)), (3 * n, 3 * n), interpolation=cv2.INTER_CUBIC)
        return big[n : 2 * n, n : 2 * n] * amp

    if name == "carpet":
        base = np.array([0.55, 0.42, 0.36])
        lum = noise(2, 0.10) + noise(12, 0.05) + noise(120, 0.04)
        img = base[None, None, :] * (1 + lum[..., None])
    elif name == "laminate":
        img = np.zeros((n, n, 3), np.float32)
        plank_w = n // 10  # 20 cm planks
        plank_l = int(n * 0.6)  # 1.2 m long
        for row in range(10):
            offset = rng.integers(0, plank_l)
            for start in range(-plank_l, n, plank_l):
                x0, x1 = max(0, start + offset), min(n, start + offset + plank_l)
                if x1 <= x0:
                    continue
                tone = rng.uniform(0.85, 1.1)
                img[row * plank_w : (row + 1) * plank_w, x0:x1] = (
                    np.array([0.72, 0.55, 0.38]) * tone
                )
        # grain: stretched noise along the planks
        k = max(2, n // 6)
        grain = cv2.resize(rng.standard_normal((n // 2, k)).astype(np.float32), (n, n))
        img *= 1 + 0.08 * grain[..., None] + noise(3, 0.02)[..., None]
        img[::plank_w, :] *= 0.6  # seams between rows
    elif name == "plain":
        img = np.ones((n, n, 3), np.float32) * np.array([0.80, 0.79, 0.76])
        img *= 1 + noise(40, 0.01)[..., None]
    elif name == "grass":
        img = np.array([0.30, 0.45, 0.22]) * (1 + noise(2, 0.18) + noise(30, 0.08))[..., None]
    elif name == "paving":
        img = np.zeros((n, n, 3), np.float32)
        bw, bh = n // 10, n // 20  # 20 x 10 cm bricks
        for r in range(20):
            shift = (bw // 2) * (r % 2)
            for c in range(-1, 11):
                tone = rng.uniform(0.8, 1.1)
                x0 = max(0, c * bw + shift)
                img[r * bh : (r + 1) * bh, x0 : min(n, (c + 1) * bw + shift)] = (
                    np.array([0.62, 0.44, 0.38]) * tone
                )
        img[::bh, :] *= 0.5
        img *= 1 + noise(3, 0.06)[..., None]
    elif name == "concrete":
        img = np.array([0.58, 0.58, 0.56]) * (1 + noise(2, 0.05) + noise(60, 0.05))[..., None]
    else:
        raise ValueError(f"surface {name!r}: choose from {', '.join(SURFACES)}")
    rgb = np.clip(img * 255, 0, 255).astype(np.uint8)
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return png.tobytes()


@dataclass(frozen=True)
class Room:
    width_m: float = 4.0  # along x
    depth_m: float = 3.5  # along y
    height_m: float = 2.7
    surface: str = "laminate"
    furniture: int = 4  # pieces along the walls
    seed: int = 0
    window_light: float = 0.35  # directional (window) light; indoor lamps are the ambient
    ambient: float = 0.45
    # A real room (load_room): a photo of its floor instead of the drawn surface (the
    # surface still sets the flow error), its furniture as boxes (name, x, y, w, d, h:
    # centre, size along x and y, height; m) instead of random pieces, and its open floor.
    floor_photo: str | None = None  # a top-down tile, from realworld.rectify_floor
    floor_tile_m: float = TEXTURE_M  # the side of that tile
    furniture_boxes: tuple[tuple[str, float, float, float, float, float], ...] = ()
    open_area: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.surface not in SURFACES:
            raise ValueError(f"surface {self.surface!r}: choose from {', '.join(SURFACES)}")
        if self.open_area is not None:
            x0, x1, y0, y1 = self.open_area
            w, d = self.width_m / 2, self.depth_m / 2
            if not (-w <= x0 < x1 <= w and -d <= y0 < y1 <= d):
                raise ValueError(f"open_area {self.open_area} is not inside the room")

    @property
    def outdoor(self) -> bool:
        return SURFACES[self.surface].outdoor

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """The open floor (x0, x1, y0, y1), clear of walls and furniture."""
        if self.open_area is not None:
            return self.open_area
        m = 0.7  # furniture depth along the walls
        return (-self.width_m / 2 + m, self.width_m / 2 - m, -self.depth_m / 2 + m,
                self.depth_m / 2 - m)  # fmt: skip


def yard(surface: str = "grass", seed: int = 0, **kw) -> Room:
    """A yard: no walls to speak of, a fence far out, daylight."""
    return Room(
        width_m=kw.pop("width_m", 12.0),
        depth_m=kw.pop("depth_m", 10.0),
        height_m=kw.pop("height_m", 30.0),
        surface=surface,
        furniture=kw.pop("furniture", 0),
        seed=seed,
        window_light=kw.pop("window_light", 0.55),
        ambient=kw.pop("ambient", 0.35),
        **kw,
    )


@dataclass
class SceneParts:
    """What ``DroneSim`` needs to build a non-default scene."""

    scenery_xml: str
    assets: dict[str, bytes]
    assets_xml: str
    ground_texture: str
    ground_repeat: float
    sun_dir: tuple[float, float, float]
    sun_diffuse: float
    ambient: float
    spawn_xy: tuple[float, float] = (0.0, 0.0)
    spawn_z: float = 0.0
    spawn_yaw_deg: float = 0.0
    headlight: float = 0.35  # MuJoCo's light at the viewer; 0 for a dark scene
    sky: tuple[str, str] | None = None  # skybox gradient colours (rgb strings)
    fill: float = 0.25  # the sky's light from above (no shadows)


def room_scene(room: Room, extra_xml: str = "", extra_assets: dict | None = None,
               extra_assets_xml: str = "") -> SceneParts:  # fmt: skip
    """Walls and furniture of ``room`` (around the origin) plus ``extra_xml`` (a dock)."""
    rng = random.Random(room.seed)
    g: list[str] = []
    w, d, h = room.width_m / 2, room.depth_m / 2, room.height_m
    wall = "0.90 0.89 0.86 1"
    if not room.outdoor:
        for name, pos, size in (
            ("wall_n", (0, d + 0.05, h / 2), (w + 0.1, 0.05, h / 2)),
            ("wall_s", (0, -d - 0.05, h / 2), (w + 0.1, 0.05, h / 2)),
            ("wall_e", (w + 0.05, 0, h / 2), (0.05, d, h / 2)),
            ("wall_w", (-w - 0.05, 0, h / 2), (0.05, d, h / 2)),
        ):
            g.append(f'<geom name="{name}" type="box" pos="{_v(pos)}" size="{_v(size)}" '
                     f'rgba="{wall}"/>')  # fmt: skip
        g.append(  # skirting board: a strong line where the floor meets the wall
            f'<geom type="box" pos="0 {d - 0.005:.4g} 0.04" size="{w:.4g} 0.005 0.04" '
            'rgba="0.95 0.95 0.95 1" contype="0" conaffinity="0"/>'
        )
    else:  # a low fence far out
        for name, pos, size in (
            ("fence_n", (0, d, 0.9), (w, 0.03, 0.9)),
            ("fence_s", (0, -d, 0.9), (w, 0.03, 0.9)),
            ("fence_e", (w, 0, 0.9), (0.03, d, 0.9)),
            ("fence_w", (-w, 0, 0.9), (0.03, d, 0.9)),
        ):
            g.append(f'<geom name="{name}" type="box" pos="{_v(pos)}" size="{_v(size)}" '
                     'rgba="0.55 0.45 0.35 1"/>')  # fmt: skip
    for i, (name, x, y, fw, fd, fh) in enumerate(room.furniture_boxes):
        g.append(f'<geom name="furniture{i}" type="box" pos="{x:.4g} {y:.4g} {fh / 2:.4g}" '
                 f'size="{fw / 2:.4g} {fd / 2:.4g} {fh / 2:.4g}" rgba="0.6 0.55 0.5 1"/>'
                 f'<!-- {name} -->')  # fmt: skip
    # Furniture along the walls: boxes 0.4-0.6 m deep, in muted colours.
    for i in range(0 if room.furniture_boxes else room.furniture):
        side = i % 4
        length = rng.uniform(0.6, 1.6)
        depth = rng.uniform(0.35, 0.6)
        height = rng.choice((0.45, 0.75, 0.9, 1.8))
        along = rng.uniform(-1, 1) * (max(w, d) - length / 2 - 0.2)
        colour = rng.choice(("0.45 0.32 0.22 1", "0.85 0.84 0.8 1", "0.3 0.32 0.36 1",
                             "0.62 0.55 0.48 1"))  # fmt: skip
        if side in (0, 1):  # north / south wall
            y = (d - depth / 2) * (1 if side == 0 else -1)
            x = max(-w + length / 2, min(w - length / 2, along))
            size = (length / 2, depth / 2, height / 2)
        else:
            x = (w - depth / 2) * (1 if side == 2 else -1)
            y = max(-d + length / 2, min(d - length / 2, along))
            size = (depth / 2, length / 2, height / 2)
        g.append(f'<geom name="furniture{i}" type="box" pos="{x:.4g} {y:.4g} {height / 2:.4g}" '
                 f'size="{_v(size)}" rgba="{colour}"/>')  # fmt: skip
    g.append(extra_xml)
    if room.floor_photo:
        file, tile = "floor_photo.png", 2 * room.floor_tile_m  # mirrored 2 x 2: no seams
        floor = mirrored_tile(Path(room.floor_photo).read_bytes())
    else:
        file, tile = f"floor_{room.surface}_{room.seed}.png", TEXTURE_M
        floor = surface_png(room.surface, room.seed)
    assets = {file: floor} | (extra_assets or {})
    # Window light comes in low and from one side; outdoors the sun is higher.
    sun = (0.5, 0.3, -1.0) if room.outdoor else (0.8, 0.4, -0.6)
    return SceneParts(
        scenery_xml="\n    ".join(x for x in g if x),
        assets=assets,
        assets_xml=extra_assets_xml,
        ground_texture=f'file="{file}"',
        ground_repeat=1.0 / tile,
        sun_dir=sun,
        sun_diffuse=room.window_light,
        ambient=room.ambient,
    )


def mirrored_tile(png: bytes) -> bytes:
    """A photo tile mirrored into 2 x 2, so that repeating it leaves no seams."""
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("the floor photo is not an image")
    top = np.hstack([img, img[:, ::-1]])
    ok, out = cv2.imencode(".png", np.vstack([top, top[::-1]]))
    assert ok
    return out.tobytes()


def load_room(path: str | Path) -> Room:
    """A real room from a YAML file (docs/real-world.md):

    width_m, depth_m, height_m; surface (carpet / laminate / plain / grass / paving /
    concrete: it sets the flow error); optionally floor_photo (a tile from
    ``drone-sim floor-photo``, relative to the file) and floor_tile_m, furniture (a list of
    {name, x, y, w, d, h}), open_area ([x0, x1, y0, y1]: where the drone may fly low),
    window_light, ambient. The origin is the middle of the room, x along its width.
    """
    import yaml

    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected keys such as width_m, depth_m, furniture")
    numbers = ("width_m", "depth_m", "height_m", "floor_tile_m", "window_light", "ambient")
    unknown = set(raw) - set(numbers) - {"surface", "floor_photo", "furniture", "open_area"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")

    def number(v, what: str) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{path}: {what} should be a number, not {v!r}")
        return float(v)

    kw: dict = {k: number(raw[k], k) for k in numbers if k in raw}
    for k in ("width_m", "depth_m", "height_m", "floor_tile_m"):
        if k in kw and kw[k] <= 0:
            raise ValueError(f"{path}: {k} must be positive")
    if "surface" in raw:
        kw["surface"] = str(raw["surface"])
    furniture = raw.get("furniture") or []
    if not isinstance(furniture, list):
        raise ValueError(f"{path}: furniture should be a list of {{name, x, y, w, d, h}}")
    boxes = []
    for i, f in enumerate(furniture):
        if not isinstance(f, dict) or not {"x", "y", "w", "d", "h"} <= set(f):
            raise ValueError(f"{path}: furniture[{i}] needs x, y, w, d, h")
        name = str(f.get("name", f"piece {i}"))
        x, y, w, d, h = (number(f[k], f"{name}: {k}") for k in "xywdh")
        if min(w, d, h) <= 0:
            raise ValueError(f"{path}: {name}: w, d and h must be positive")
        boxes.append((name, x, y, w, d, h))
    if raw.get("floor_photo"):
        photo = (path.parent / str(raw["floor_photo"])).resolve()
        if not photo.is_file():
            raise ValueError(f"{path}: floor_photo {photo} not found")
        kw["floor_photo"] = str(photo)
    area = raw.get("open_area")
    if area is not None:
        if not isinstance(area, list) or len(area) != 4:
            raise ValueError(f"{path}: open_area should be [x0, x1, y0, y1]")
        kw["open_area"] = tuple(number(v, "open_area") for v in area)
        x0, x1, y0, y1 = kw["open_area"]
        if min(x1 - x0, y1 - y0) < 1.0:  # a 0.45 m dock, and 0.3 m kept in from each side
            raise ValueError(f"{path}: open_area must be at least 1 m across")
    room = Room(furniture_boxes=tuple(boxes), furniture=len(boxes), **kw)
    hw, hd = room.width_m / 2, room.depth_m / 2
    outside = [b[0] for b in boxes if _box_xy(b) != _clip(_box_xy(b), (-hw, hw, -hd, hd))]
    if outside:
        raise ValueError(f"{path}: outside the room: {', '.join(outside)}")
    # The dock and the start go anywhere on the open floor (open_area, or 0.7 m in from the
    # walls without it): none of it may be under the furniture.
    inside = [b[0] for b in boxes if _overlap(_box_xy(b), room.bounds)]
    if inside:
        what = "open_area" if room.open_area else "the open floor (give an open_area)"
        raise ValueError(f"{path}: {what} overlaps {', '.join(inside)}")
    return room


def _box_xy(box) -> tuple[float, float, float, float]:
    """A furniture box's footprint as (x0, x1, y0, y1)."""
    _, x, y, w, d, _ = box
    return (x - w / 2, x + w / 2, y - d / 2, y + d / 2)


def _clip(a, b) -> tuple[float, float, float, float]:
    """Rectangle ``a`` clipped to rectangle ``b`` (both x0, x1, y0, y1)."""
    return (max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3]))


def _overlap(a, b) -> bool:
    c = _clip(a, b)
    return c[0] < c[1] and c[2] < c[3]


def _v(xs) -> str:
    return " ".join(f"{x:.4g}" for x in xs)


# A ToF rangefinder's reach in sunlight (outdoors), m; "none": its rated reach.
SUN_REACH_M = {"daylight": 1.6, "strong": 0.7}
SUN = ("none", *SUN_REACH_M)


def with_surface_sensors(cfg, room: Room, sun: str = "none"):
    """The drone's sensors as this room's surface and light make them: the flow error of
    the floor, and in a sunny yard the rangefinder's shorter reach."""
    if sun not in SUN:
        raise ValueError(f"sun {sun!r}: choose from {', '.join(SUN)}")
    s = SURFACES[room.surface]
    sensors = dataclasses.replace(cfg.sensors, flow_noise_per_m=s.flow_noise_per_m)
    if room.outdoor and sensors.rangefinder_max_m > 0:
        reach = SUN_REACH_M.get(sun, sensors.rangefinder_max_m)
        sensors = dataclasses.replace(
            sensors, rangefinder_max_m=min(reach, sensors.rangefinder_max_m)
        )
    return dataclasses.replace(cfg, sensors=sensors)


def spread(n: int, seed: int) -> list[tuple[float, float]]:
    """``n`` directions round a circle, the same for a seed (start points round a dock)."""
    rng = random.Random(seed)
    a0 = rng.uniform(0, 2 * math.pi)
    return [(math.cos(a0 + 2 * math.pi * i / n), math.sin(a0 + 2 * math.pi * i / n))
            for i in range(n)]  # fmt: skip
