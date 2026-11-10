"""The worlds you can fly in, the light they are seen in, and how they are fetched.

Mesh worlds (a house, an apartment) are downloaded and converted once. Photo worlds (a
yard of grass, paving or concrete; a room with a wooden or carpeted floor) are the drawn
room or yard with an ambientCG photo texture at its true size for the floor.

A ``Place`` is one of them under one light, with an open patch of floor chosen by seed. It
has what the missions read from a ``Room`` (bounds, height, outdoor, surface), so a docking
flight or a CV check runs in it unchanged.
"""

from __future__ import annotations

import dataclasses
import io
import json
import math
import os
import random
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from drone_sim.physics.room import Room, SceneParts, room_scene, yard

DATA = Path(os.environ.get("DRONE_SIM_DATA", Path(__file__).resolve().parents[3] / "data"))


def _say(text: str) -> None:
    print(text, flush=True)


# ---- light ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Light:
    """How a scene is lit. ``sun``: the directional light (window light indoors), with its
    direction; ``ambient``: the even fill; ``lamps``: the indoor lamps switched on (0: none)
    and how bright each is; ``rangefinder_sun``: what the light does to a ToF rangefinder
    (physics.room.SUN_REACH_M)."""

    name: str
    sun: float
    sun_dir: tuple[float, float, float]
    ambient: float
    lamps: int = 0
    lamp_power: float = 0.0
    sky: tuple[str, str] = ("0.45 0.62 0.86", "0.88 0.93 0.98")
    fill: float = 0.0  # light from the sky, from above, no shadows (outdoors)
    rangefinder_sun: str = "none"
    note: str = ""


INDOOR_LIGHTS = {
    "day": Light("day", 0.45, (0.8, 0.4, -0.6), 0.42, note="daylight through the windows"),
    "evening": Light("evening", 0.0, (0.8, 0.4, -0.6), 0.10, lamps=4, lamp_power=0.45,
                     sky=("0.10 0.12 0.22", "0.30 0.25 0.30"),
                     note="curtains drawn, ceiling lamps on"),
    "night": Light("night", 0.0, (0.8, 0.4, -0.6), 0.03, lamps=1, lamp_power=0.30,
                   sky=("0.02 0.02 0.05", "0.05 0.05 0.08"),
                   note="one lamp on: the camera's gain is up, the image is noisy"),
}  # fmt: skip
OUTDOOR_LIGHTS = {
    "noon": Light("noon", 0.62, (0.25, 0.15, -1.0), 0.30, fill=0.15, rangefinder_sun="strong",
                  note="high sun, hard shadows"),
    "overcast": Light("overcast", 0.08, (0.3, 0.2, -1.0), 0.55, fill=0.2,
                      rangefinder_sun="daylight",
                      sky=("0.62 0.64 0.67", "0.80 0.81 0.83"), note="no shadows, flat light"),
    "low_sun": Light("low_sun", 0.60, (1.0, 0.35, -0.32), 0.22, fill=0.1,
                     rangefinder_sun="daylight",
                     sky=("0.50 0.55 0.75", "0.98 0.80 0.60"),
                     note="evening sun: long shadows, the drone's shadow across the dock"),
    "dusk": Light("dusk", 0.10, (1.0, 0.3, -0.15), 0.07, fill=0.02,
                  sky=("0.12 0.14 0.25", "0.55 0.40 0.35"),
                  note="after sunset: dark, noisy"),
}  # fmt: skip


def lights_for(outdoor: bool) -> dict[str, Light]:
    return OUTDOOR_LIGHTS if outdoor else INDOOR_LIGHTS


def _lamps_xml(lamps: list, at: tuple[float, float], light: Light) -> str:
    """The ``light.lamps`` lamps nearest to ``at`` (a scene renders at most 8 lights)."""
    if not light.lamps or not lamps:
        return ""
    near = sorted(lamps, key=lambda m: math.hypot(m["pos"][0] - at[0], m["pos"][1] - at[1]))
    out = []
    for i, m in enumerate(near[: light.lamps]):
        p = light.lamp_power
        x, y, z = m["pos"]
        out.append(
            f'<light name="lamp{i}" pos="{x:.3g} {y:.3g} {z - 0.05:.3g}" dir="0 0 -1" '
            f'diffuse="{p:.3g} {p * 0.88:.3g} {p * 0.7:.3g}" specular="0 0 0" '
            'attenuation="0.4 0.25 0.06" cutoff="80" exponent="1" castshadow="false"/>'
        )
    return "\n    ".join(out)


def _lit(parts: SceneParts, light: Light, lamps_xml: str) -> SceneParts:
    return dataclasses.replace(
        parts,
        scenery_xml=parts.scenery_xml + ("\n    " + lamps_xml if lamps_xml else ""),
        sun_dir=light.sun_dir,
        sun_diffuse=light.sun,
        ambient=light.ambient,
        headlight=0.0,  # no light at the camera: a real drone carries no flash
        sky=light.sky,
        fill=light.fill,
    )


# ---- the worlds ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Texture:
    """An ambientCG photo texture (CC0): its id and its real size."""

    asset: str
    width_m: float
    height_m: float


TEXTURES = {
    "grass": Texture("Grass004", 1.4, 1.4),
    "paving": Texture("PavingStones150", 0.9, 0.9),
    "concrete": Texture("Concrete034", 1.1, 0.55),
    "wood": Texture("WoodFloor043", 1.3, 0.65),
    "carpet": Texture("Carpet016", 1.7, 1.7),
}


@dataclass(frozen=True)
class World:
    name: str
    title: str
    kind: str  # "mesh" (downloaded scene) or "photo" (drawn room / yard, photo floor)
    outdoor: bool
    surface: str  # physics.room.SURFACES: sets the optical-flow error
    download_mb: int
    license: str
    texture: str | None = None  # photo worlds: TEXTURES key


WORLDS = {
    w.name: w
    for w in (
        World("house", "a furnished house (AWS RoboMaker small house)", "mesh", False,
              "laminate", 210, "MIT-0, Amazon 2019 (its package.xml says Apache 2.0)"),
        World("apartment", "a furnished apartment (ReplicaCAD)", "mesh", False, "laminate",
              150, "CC BY 4.0, Meta AI: credit ReplicaCAD when you share images"),
        World("room_wood", "a room with a photographed wooden floor", "photo", False,
              "laminate", 11, "CC0 (ambientCG)", "wood"),
        World("room_carpet", "a room with a photographed carpet", "photo", False, "carpet", 32,
              "CC0 (ambientCG)", "carpet"),
        World("yard_grass", "a yard: lawn", "photo", True, "grass", 40, "CC0 (ambientCG)",
              "grass"),
        World("yard_paving", "a yard: paving stones", "photo", True, "paving", 17,
              "CC0 (ambientCG)", "paving"),
        World("yard_concrete", "a yard: concrete", "photo", True, "concrete", 11,
              "CC0 (ambientCG)", "concrete"),
    )
}  # fmt: skip


def world(name: str) -> World:
    if name not in WORLDS:
        raise ValueError(f"world {name!r}: choose from {', '.join(WORLDS)}")
    return WORLDS[name]


def cache_dir(w: World) -> Path:
    return DATA / "worlds" / w.name / "mjcf" if w.kind == "mesh" else DATA / "textures"


def is_ready(w: World) -> bool:
    if w.kind == "mesh":
        return (cache_dir(w) / "world.json").is_file()
    return _texture_file(TEXTURES[w.texture]).is_file()


def _texture_file(t: Texture) -> Path:
    return DATA / "textures" / f"{t.asset}.png"


# ---- fetching ------------------------------------------------------------------------------------

AWS_ZIP = (
    "https://github.com/aws-robotics/aws-robomaker-small-house-world/archive/refs/heads/ros1.zip"
)
REPLICA = "https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset"
AMBIENTCG = "https://ambientcg.com/get?file={asset}_2K-JPG.zip"


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "drone-sim"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _safe_extract(z: zipfile.ZipFile, dest: Path, strip: int = 0) -> None:
    """Unpack, refusing paths that would land outside ``dest``."""
    dest = dest.resolve()
    for info in z.infolist():
        parts = Path(info.filename).parts[strip:]
        if not parts or info.is_dir():
            continue
        target = (dest / Path(*parts)).resolve()
        if dest not in target.parents:
            raise ValueError(f"unsafe path in archive: {info.filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(z.read(info))


def _fetch_texture(t: Texture) -> None:
    out = _texture_file(t)
    if out.is_file():
        return
    raw = DATA / "textures" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / f"{t.asset}_2K-JPG.zip"
    if not zpath.is_file():
        _say(f"downloading {t.asset} (ambientCG, CC0)...")
        zpath.write_bytes(_download(AMBIENTCG.format(asset=t.asset)))
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.endswith("_Color.jpg"))
        img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
    # A floor texture repeats as a square: tile a 2:1 photo (planks, slabs) into one.
    reps = round(t.width_m / t.height_m)
    if reps > 1:
        img = np.vstack([img] * reps)
    _, png = cv2.imencode(".png", img)
    out.write_bytes(png.tobytes())


def _fetch_replica(raw: Path) -> None:
    listing = json.loads(_download("https://huggingface.co/api/datasets/ai-habitat/"
                                   "ReplicaCAD_dataset/tree/main?recursive=1"))  # fmt: skip
    files = [f["path"] for f in listing if f["type"] == "file"
             and not f["path"].startswith("navmesh") and ".." not in f["path"]]  # fmt: skip
    for i, path in enumerate(files):
        target = raw / path
        if target.is_file():
            continue
        if i % 50 == 0:
            _say(f"  {i}/{len(files)} files")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_download(f"{REPLICA}/resolve/main/{path}"))


def fetch(name: str, convert_again: bool = False) -> Path:
    """Download (once) and convert (once) a world. Returns its cache folder."""
    w = world(name)
    if w.kind == "photo":
        _fetch_texture(TEXTURES[w.texture])
        return cache_dir(w)
    from drone_sim.worlds import meshes, sources

    raw = DATA / "worlds" / name / "raw"
    if name == "house" and not (raw / "worlds" / "small_house.world").is_file():
        _say(f"downloading the AWS small house (~{w.download_mb} MB)...")
        with zipfile.ZipFile(io.BytesIO(_download(AWS_ZIP))) as z:
            _safe_extract(z, raw, strip=1)
    if name == "apartment" and not (raw / "stages" / "frl_apartment_stage.glb").is_file():
        _say(f"downloading ReplicaCAD (~{w.download_mb} MB, ~420 files)...")
        _fetch_replica(raw)
    out = cache_dir(w)
    if (out / "world.json").is_file() and not convert_again:
        return out
    _say(f"converting {name} for MuJoCo...")
    placed, meta = sources.aws_house(raw) if name == "house" else sources.replicacad(raw)
    if out.exists():
        shutil.rmtree(out)
    meshes.convert(placed, out, meta, log=lambda s: None)
    _fetch_texture(TEXTURES["grass"])  # the garden round the house, seen through windows
    return out


# ---- a place to fly ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Place:
    """A world, under one light, on one open patch of floor (``bounds``)."""

    world: str
    light: str
    seed: int
    bounds: tuple[float, float, float, float]
    height_m: float
    outdoor: bool
    surface: str
    room: Room | None = None  # photo worlds

    @property
    def lighting(self) -> Light:
        return lights_for(self.outdoor)[self.light]

    @property
    def rangefinder_sun(self) -> str:
        return self.lighting.rangefinder_sun

    def scene_parts(self, extra_xml: str = "", extra_assets: dict | None = None,
                    extra_assets_xml: str = "") -> SceneParts:  # fmt: skip
        w = world(self.world)
        light = self.lighting
        centre = ((self.bounds[0] + self.bounds[1]) / 2, (self.bounds[2] + self.bounds[3]) / 2)
        if w.kind == "photo":
            parts = room_scene(self.room, extra_xml, extra_assets, extra_assets_xml)
            corners = ((0.6, 0.4), (-0.6, -0.4), (0.6, -0.4), (-0.6, 0.4))
            lamps = [{"pos": (centre[0] + dx, centre[1] + dy, self.room.height_m)}
                     for dx, dy in corners]  # fmt: skip
            return _lit(parts, light, "" if self.outdoor else _lamps_xml(lamps, centre, light))
        from drone_sim.worlds import meshes

        cache = cache_dir(w)
        data = meshes.load(cache)
        body, axml, assets = meshes.mjcf_parts(data, cache)
        grass = _texture_file(TEXTURES["grass"])
        parts = SceneParts(
            scenery_xml=body + "\n    " + extra_xml,
            assets=assets | {"ground_photo.png": grass.read_bytes()} | (extra_assets or {}),
            assets_xml=axml + "\n    " + extra_assets_xml,
            ground_texture='file="ground_photo.png"',
            ground_repeat=1.0 / TEXTURES["grass"].width_m,
            sun_dir=light.sun_dir,
            sun_diffuse=light.sun,
            ambient=light.ambient,
        )
        return _lit(parts, light, _lamps_xml(data.get("lights", []), centre, light))

    def with_camera(self, cfg):
        """The profile with its cameras' auto exposure on: the light changes here."""

        def ae(cam):
            return None if cam is None else dataclasses.replace(cam, auto_exposure=True)

        return dataclasses.replace(cfg, camera=ae(cfg.camera), down_camera=ae(cfg.down_camera))


def place(name: str, light: str | None = None, seed: int = 0) -> Place:
    """``name`` under ``light`` (default: the first for indoors / outdoors), on the open
    patch of floor the seed picks."""
    w = world(name)
    lights = lights_for(w.outdoor)
    light = light or next(iter(lights))
    if light not in lights:
        where = "outdoors" if w.outdoor else "indoors"
        raise ValueError(f"light {light!r} {where}: choose from {', '.join(lights)}")
    if not is_ready(w):
        raise FileNotFoundError(f"world {name!r} is not downloaded: drone-sim world fetch {name}")
    if w.kind == "photo":
        t = TEXTURES[w.texture]
        tile = max(t.width_m, t.height_m)
        kw = dict(floor_photo=str(_texture_file(t)), floor_tile_m=tile, seed=seed)
        room = yard(w.surface, **kw) if w.outdoor else Room(surface=w.surface, **kw)
        return Place(name, light, seed, room.bounds, room.height_m, w.outdoor, w.surface, room)
    from drone_sim.worlds import meshes

    data = meshes.load(cache_dir(w))
    areas = meshes.open_areas(data["boxes"], data["bounds"], indoor=not w.outdoor)
    if not areas:
        raise ValueError(f"world {name!r}: no open floor found")
    x0, x1, y0, y1, ceiling = random.Random(seed).choice(areas)
    return Place(name, light, seed, (x0, x1, y0, y1), ceiling, w.outdoor, w.surface)
