"""Builds the MuJoCo scene (MJCF XML): the training field and the drone body.

The drone geometry is generated from the profile, so a 90 mm micro and a 450 mm quad
look and collide like what they are. Props are visual only; legs, body, arms and motors
collide with the world.
"""

from __future__ import annotations

import functools
import math
import random

import cv2
import numpy as np

from drone_sim.config import DroneConfig
from drone_sim.physics.airframe import Airframe

DRONE_BODY = "drone"
FPV_CAMERA = "fpv"
DOWN_CAMERA = "down"

# Precision-landing target: an ArUco marker on the second pad.
ARUCO_DICT = cv2.aruco.DICT_4X4_50
LANDING_TARGET_XY = (12.0, 8.0)
LANDING_MARKER_ID = 0
LANDING_MARKER_SIZE_M = 0.5  # black square edge; a white quiet zone is added around it
_MARKER_CELLS = 6  # 4x4 bits + 1-cell black border on each side
_MARGIN_CELLS = 1


@functools.lru_cache(maxsize=1)
def scene_assets() -> dict[str, bytes]:
    """Textures generated at runtime (the ArUco marker), passed to MuJoCo as assets."""
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    cell_px = 40
    marker = cv2.aruco.generateImageMarker(dictionary, LANDING_MARKER_ID, _MARKER_CELLS * cell_px)
    marker = cv2.copyMakeBorder(
        marker, *(4 * [_MARGIN_CELLS * cell_px]), cv2.BORDER_CONSTANT, value=255
    )
    rgb = cv2.cvtColor(marker, cv2.COLOR_GRAY2RGB)
    ok, png = cv2.imencode(".png", rgb)
    assert ok
    return {"aruco_landing.png": png.tobytes()}


# A plain helipad (white disc, black "H"), no code on it: the target for classical CV and
# for a learned detector. Look-alikes around it (a plain disc, a white square, parking
# stripes, a car) make a naive "find the white blob" detector fail, as it would outdoors.
HELIPAD_XY = (-12.0, 8.0)
HELIPAD_RADIUS_M = 0.6
HELIPAD_TOP_M = 0.006  # height of the painted surface
HELIPAD_COLOR = "0.93 0.93 0.91 1"
H_COLOR = "0.08 0.08 0.09 1"
# (kind, x, y, yaw deg) around the helipad, 2-3 m away: inside the 1.5 m GPS hint error
# plus a camera footprint.
HELIPAD_DISTRACTORS = (
    ("disc", -9.8, 8.7, 0.0),
    ("square", -12.6, 10.7, 15.0),
    ("stripes", -14.4, 6.9, 0.0),
    ("car", -10.7, 5.6, 20.0),
)


def helipad_geoms(x: float, y: float, yaw_deg: float, radius: float, name: str = "") -> list[str]:
    """A helipad: white disc with a black H (0.55 of the diameter tall, 0.38 wide, strokes
    0.085: it covers ~14 % of the disc)."""
    tag = f' name="{name}"' if name else ""
    g = [
        f'<geom{tag} type="cylinder" pos="{x:.4g} {y:.4g} {HELIPAD_TOP_M / 2:.4g}" '
        f'size="{radius:.4g} {HELIPAD_TOP_M / 2:.4g}" rgba="{HELIPAD_COLOR}"/>'
    ]
    h, w, t = 0.55 * radius, 0.38 * radius, 0.085 * radius  # half height, half width, half stroke
    yaw = math.radians(yaw_deg)
    c, sn = math.cos(yaw), math.sin(yaw)
    for lx, ly, sx, sy in ((-w + t, 0.0, t, h), (w - t, 0.0, t, h), (0.0, 0.0, w - 2 * t, t)):
        gx, gy = x + c * lx - sn * ly, y + sn * lx + c * ly
        g.append(
            f'<geom type="box" pos="{gx:.4g} {gy:.4g} {HELIPAD_TOP_M + 0.0005:.4g}" '
            f'size="{sx:.4g} {sy:.4g} 0.0005" euler="0 0 {yaw_deg:.4g}" rgba="{H_COLOR}" '
            'contype="0" conaffinity="0"/>'
        )
    return g


def distractor_geoms(
    kind: str, x: float, y: float, yaw_deg: float, scale: float = 1.0
) -> list[str]:
    """Things a white-blob detector mistakes for a helipad."""
    white = HELIPAD_COLOR
    e = f'euler="0 0 {yaw_deg:.4g}"'
    if kind == "disc":  # a helipad without its H (a manhole cover painted white, a table)
        r = HELIPAD_RADIUS_M * scale
        return [
            f'<geom type="cylinder" pos="{x:.4g} {y:.4g} 0.003" size="{r:.4g} 0.003" '
            f'rgba="{white}" contype="0" conaffinity="0"/>'
        ]
    if kind == "square":
        a = 0.55 * scale
        return [
            f'<geom type="box" pos="{x:.4g} {y:.4g} 0.003" size="{a:.4g} {a:.4g} 0.003" {e} '
            f'rgba="{white}" contype="0" conaffinity="0"/>'
        ]
    if kind == "stripes":  # parking-bay lines
        out = []
        yaw = math.radians(yaw_deg)
        for k in (-1, 0, 1):
            dx, dy = -math.sin(yaw) * k * 0.9 * scale, math.cos(yaw) * k * 0.9 * scale
            out.append(
                f'<geom type="box" pos="{x + dx:.4g} {y + dy:.4g} 0.002" '
                f'size="{1.1 * scale:.4g} 0.06 0.002" {e} rgba="{white}" '
                'contype="0" conaffinity="0"/>'
            )
        return out
    if kind == "ring":  # a circle marking without the H
        out = []
        r = HELIPAD_RADIUS_M * scale
        for i in range(24):
            a = 2 * math.pi * i / 24
            out.append(
                f'<geom type="box" pos="{x + r * math.cos(a):.4g} {y + r * math.sin(a):.4g} 0.002" '
                f'size="0.09 0.05 0.002" euler="0 0 {math.degrees(a) + 90:.4g}" rgba="{white}" '
                'contype="0" conaffinity="0"/>'
            )
        return out
    if kind == "car":
        return [
            f'<geom type="box" pos="{x:.4g} {y:.4g} 0.45" size="{0.9 * scale:.4g} '
            f'{0.42 * scale:.4g} 0.3" {e} rgba="0.82 0.83 0.85 1"/>',
            f'<geom type="box" pos="{x:.4g} {y:.4g} 0.85" size="{0.5 * scale:.4g} '
            f'{0.38 * scale:.4g} 0.12" {e} rgba="0.2 0.22 0.25 1"/>',
        ]
    if kind == "letter":  # an H with no disc: a painted letter on the tarmac
        return helipad_geoms(x, y, yaw_deg, HELIPAD_RADIUS_M * scale)[1:]
    raise ValueError(f"unknown distractor {kind!r}")


DISTRACTOR_KINDS = ("disc", "square", "stripes", "ring", "car", "letter")


def landing_marker_half_extent() -> float:
    """Half the side of the textured square, white margin included (m)."""
    cells = _MARKER_CELLS + 2 * _MARGIN_CELLS
    return LANDING_MARKER_SIZE_M * cells / _MARKER_CELLS / 2


FRONT_RGBA = "0.90 0.25 0.20 1"
REAR_RGBA = "0.18 0.18 0.20 1"
BODY_RGBA = "0.12 0.12 0.14 1"


def _f(values) -> str:
    return " ".join(f"{v:.5g}" for v in values)


def leg_geometry(af: Airframe) -> tuple[list[tuple[float, float]], float, float, float]:
    """Landing legs in the body frame: (x, y) of each leg, its top and bottom z (capsule
    end centres) and its radius. The lowest point of a foot is ``bottom - radius``.

    Landing gear sits under the arms, 70 % of the way out (as on an F450 with legs), never
    inside the body. A stance as narrow as the body tips over at ~20 deg with tall legs."""
    hx, hy, hz = af.body_half
    leg_r = max(0.002, min(hx, hy) * 0.08)
    leg_r_xy = max(0.7 * af.arm_length, 0.7 * math.hypot(hx, hy)) / math.sqrt(2)
    xy = [(sx * leg_r_xy, sy * leg_r_xy) for sx in (1, -1) for sy in (1, -1)]
    return xy, 0.0, -hz - af.leg_height + leg_r, leg_r


def _camera_axes(tilt_deg: float) -> str:
    """xyaxes for a body-mounted camera looking forward, tilted up by ``tilt_deg``."""
    t = math.radians(tilt_deg)
    right = (0.0, -1.0, 0.0)
    up = (-math.sin(t), 0.0, math.cos(t))
    return _f(right + up)


def _drone_xml(
    cfg: DroneConfig,
    af: Airframe,
    spawn: tuple[float, float, float],
    sun_dir: tuple[float, float, float] = (0.15, 0.1, -1.0),
    sun_diffuse: float = 0.55,
    yaw_deg: float = 0.0,
    com: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    hx, hy, hz = af.body_half
    arm_r = max(0.0035, af.arm_length * 0.035)
    parts: list[str] = []

    parts.append(
        f'<geom name="body" type="box" size="{_f(af.body_half)}" rgba="{BODY_RGBA}" '
        'friction="0.8 0.01 0.001"/>'
    )
    # Top plate with a coloured nose so the heading is readable from the chase camera.
    parts.append(
        f'<geom type="box" size="{_f((hx * 0.35, hy * 0.9, hz * 0.06))}" '
        f'pos="{_f((hx * 0.6, 0, hz))}" rgba="{FRONT_RGBA}" contype="0" conaffinity="0"/>'
    )

    for i, (x, y) in enumerate(af.motor_xy):
        front = x > 0
        rgba = FRONT_RGBA if front else REAR_RGBA
        parts.append(
            f'<geom name="arm{i}" type="capsule" fromto="0 0 0 {x:.5g} {y:.5g} 0" '
            f'size="{arm_r:.5g}" rgba="{rgba}"/>'
        )
        mz = arm_r + af.motor_height / 2
        parts.append(
            f'<geom name="motor{i}" type="cylinder" pos="{x:.5g} {y:.5g} {mz:.5g}" '
            f'size="{af.motor_radius:.5g} {af.motor_height / 2:.5g}" rgba="0.55 0.55 0.6 1"/>'
        )
        pz = arm_r + af.motor_height + 0.002
        prop_rgba = "0.95 0.35 0.25 0.35" if front else "0.85 0.85 0.9 0.30"
        # The disc the blades sweep collides (a guard ring a little wider when fitted), so
        # a prop cannot pass through a wall or a ceiling; touching one is a prop strike.
        guard = 1.08 if cfg.frame.prop_guards else 1.0
        parts.append(
            f'<geom name="prop{i}" type="cylinder" pos="{x:.5g} {y:.5g} {pz:.5g}" '
            f'size="{guard * cfg.propeller.diameter / 2:.5g} 0.0008" rgba="{prop_rgba}" '
            'group="1"/>'
        )

    legs, top, bottom, leg_r = leg_geometry(af)
    for i, (lx, ly) in enumerate(legs):
        parts.append(
            f'<geom name="leg{i}" type="capsule" '
            f'fromto="{lx:.5g} {ly:.5g} {top:.5g} {lx:.5g} {ly:.5g} {bottom:.5g}" '
            f'size="{leg_r:.5g}" rgba="0.25 0.25 0.28 1" friction="1.0 0.01 0.001"/>'
        )

    cam = cfg.camera
    # A forward camera sits on the nose; one tilted steeply down is mounted under the
    # frame, otherwise half its picture would be the drone's own belly.
    cam_pos = (0.0, 0.0, -hz - 0.002) if cam.tilt_deg <= -60 else (hx + 0.002, 0.0, hz * 0.4)
    parts.append(
        f'<camera name="{FPV_CAMERA}" pos="{_f(cam_pos)}" '
        f'xyaxes="{_camera_axes(cam.tilt_deg)}" fovy="{cam.vertical_fov_deg:.4g}"/>'
    )
    arm = None
    if cfg.arm is not None:
        from drone_sim.physics.arm import arm_xml, geometry, moving_mass_kg

        arm = geometry(cfg.arm, af.body_half)
    claw_camera = ""
    if cfg.down_camera is not None:
        dc = cfg.down_camera
        cam = (f'name="{DOWN_CAMERA}" xyaxes="{_camera_axes(dc.tilt_deg)}" '
               f'fovy="{dc.vertical_fov_deg:.4g}"')  # fmt: skip
        if arm is None:
            parts.append(f'<camera {cam} pos="0 0 {-hz - 0.002:.5g}"/>')
        else:
            # On the claw, looking down between the fingers (eye in hand): from the body
            # the claw's own palm hides what it reaches for (flown: blind for the last
            # 0.3 m, and on GPS the drone wandered off the box in that time).
            claw_camera = cam
    parts.append('<site name="imu" pos="0 0 0" size="0.002"/>')
    # Light that follows the drone and casts its shadow straight down: the best height cue.
    parts.append(
        '<light name="drone_sun" mode="trackcom" directional="true" castshadow="true" '
        f'pos="0 0 12" dir="{_f(sun_dir)}" '
        f'diffuse="{sun_diffuse:.3g} {sun_diffuse:.3g} {sun_diffuse * 0.95:.3g}" '
        'specular="0.1 0.1 0.1"/>'
    )

    inertia = _f(af.inertia)
    body = "\n      ".join(parts)
    mass = af.mass
    if arm is not None:
        # The arm's own bodies carry its moving part (their swing moves the centre of mass);
        # the frame's inertia keeps it, a slight overestimate on the safe side.
        mass -= moving_mass_kg(cfg.arm)
        body += arm_xml(cfg.arm, arm, claw_camera)
    return f"""
    <body name="{DRONE_BODY}" pos="{_f(spawn)}" euler="0 0 {yaw_deg:.6g}">
      <freejoint name="root"/>
      <inertial pos="{_f(com)}" mass="{mass:.6g}" diaginertia="{inertia}"/>
      {body}
    </body>"""


def _scenery_xml(seed: int = 7) -> str:
    rng = random.Random(seed)
    g: list[str] = []

    # Home pad with an "H"; the second pad carries the ArUco landing marker.
    tx, ty = LANDING_TARGET_XY
    g.append(
        f'<geom name="pad_b" type="box" pos="{tx} {ty} 0.005" size="0.75 0.75 0.005" '
        'rgba="0.95 0.55 0.10 1"/>'
    )
    m = landing_marker_half_extent()
    g.append(
        f'<geom name="aruco_marker" type="box" pos="{tx} {ty} 0.0105" '
        f'size="{m:.4f} {m:.4f} 0.0005" material="aruco" contype="0" conaffinity="0"/>'
    )
    for name, (px, py) in {"pad_home": (0.0, 0.0)}.items():
        g.append(
            f'<geom name="{name}" type="box" pos="{px} {py} 0.005" size="0.75 0.75 0.005" '
            'rgba="0.95 0.55 0.10 1"/>'
        )
        # Strokes run along +x so the H reads upright from behind the pad.
        for dy in (-0.25, 0.25):
            g.append(
                f'<geom type="box" pos="{px} {py + dy} 0.011" size="0.4 0.05 0.001" '
                'rgba="1 1 1 1" contype="0" conaffinity="0"/>'
            )
        g.append(
            f'<geom type="box" pos="{px} {py} 0.011" size="0.05 0.2 0.001" '
            'rgba="1 1 1 1" contype="0" conaffinity="0"/>'
        )

    # The helipad and its look-alikes.
    hx, hy = HELIPAD_XY
    g += helipad_geoms(hx, hy, 0.0, HELIPAD_RADIUS_M, "helipad")
    for kind, dx, dy, yaw in HELIPAD_DISTRACTORS:
        g += distractor_geoms(kind, dx, dy, yaw)

    # Distance posts along +x every 5 m: a ruler for speed and distance.
    for i, x in enumerate(range(5, 45, 5)):
        g.append(
            f'<geom name="post{i}" type="cylinder" pos="{x} -3 0.5" size="0.05 0.5" '
            'rgba="1 1 1 1"/>'
        )
        g.append(
            f'<geom type="box" pos="{x} -3 1.05" size="0.12 0.02 0.05" '
            'rgba="0.9 0.2 0.2 1" contype="0" conaffinity="0"/>'
        )

    # FPV gates: 2 m wide, 1.6 m tall opening.
    gates = [(10.0, 0.0, 0.0), (18.0, -8.0, 45.0), (10.0, -16.0, 90.0), (0.0, -10.0, 135.0)]
    for i, (gx, gy, yaw) in enumerate(gates):
        g.append(f'<body name="gate{i}" pos="{gx} {gy} 0" euler="0 0 {yaw}">')
        g.append('<geom type="box" pos="0 1.05 1.0" size="0.05 0.05 1.0" rgba="0.1 0.6 0.95 1"/>')
        g.append('<geom type="box" pos="0 -1.05 1.0" size="0.05 0.05 1.0" rgba="0.1 0.6 0.95 1"/>')
        g.append('<geom type="box" pos="0 0 1.95" size="0.05 1.1 0.05" rgba="0.1 0.6 0.95 1"/>')
        g.append("</body>")

    # Trees on a ring, leaving the centre open.
    for i in range(36):
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(22, 60)
        x, y = r * math.cos(ang), r * math.sin(ang)
        h = rng.uniform(3.0, 7.0)
        crown = rng.uniform(1.2, 2.4)
        green = f"{rng.uniform(0.15, 0.3):.2f} {rng.uniform(0.45, 0.6):.2f} 0.2 1"
        g.append(
            f'<geom name="trunk{i}" type="cylinder" pos="{x:.2f} {y:.2f} {h / 2:.2f}" '
            f'size="0.15 {h / 2:.2f}" rgba="0.4 0.28 0.18 1"/>'
        )
        g.append(
            f'<geom name="crown{i}" type="ellipsoid" pos="{x:.2f} {y:.2f} {h + crown * 0.5:.2f}" '
            f'size="{crown:.2f} {crown:.2f} {crown * 1.2:.2f}" rgba="{green}"/>'
        )

    # A few buildings far out.
    for i, (bx, by, sx, sy, sz) in enumerate(
        [(-35, 20, 6, 4, 8), (40, 30, 5, 8, 12), (30, -40, 10, 5, 6), (-30, -35, 4, 4, 15)]
    ):
        g.append(
            f'<geom name="building{i}" type="box" pos="{bx} {by} {sz / 2}" '
            f'size="{sx / 2} {sy / 2} {sz / 2}" rgba="0.75 0.72 0.68 1"/>'
        )

    return "\n    ".join(g)


GRASS_TEXTURE = (
    'builtin="checker" rgb1="0.42 0.55 0.33" rgb2="0.38 0.50 0.30" mark="edge" '
    'markrgb="0.55 0.65 0.45"'
)


def build_mjcf(
    cfg: DroneConfig,
    timestep: float = 0.002,
    spawn_xy=(0.0, 0.0),
    scenery: str | None = None,
    ground_texture: str = GRASS_TEXTURE,
    ground_repeat: float = 0.5,
    sun_dir: tuple[float, float, float] = (0.15, 0.1, -1.0),
    sun_diffuse: float = 0.55,
    ambient: float = 0.35,
    assets_xml: str = "",
    spawn_z: float = 0.011,
    spawn_yaw_deg: float = 0.0,
    headlight: float = 0.35,
    sky: tuple[str, str] | None = None,
    fill: float = 0.25,
    drone_com: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    """The scene. ``scenery``, the ground and the light can be replaced (the CV dataset
    generator does, to vary what a detector sees; a room with a dock does too); by default
    it is the training field. ``assets_xml``: extra textures and materials the scenery
    uses. ``spawn_z``: height of the surface the drone starts on (the field's pad: 11 mm).
    ``drone_com``: the frame's centre of mass in its body frame (moved to balance an arm)."""
    af = Airframe.from_config(cfg)
    sky = sky or ("0.45 0.62 0.86", "0.88 0.93 0.98")
    scenery = _scenery_xml() if scenery is None else scenery
    spawn = (spawn_xy[0], spawn_xy[1], af.rest_height + spawn_z)
    extent = max(1.0, af.arm_length * 8)
    # A built-in texture needs a size; an image (file="...") has its own.
    size_attr = "" if "file=" in ground_texture else ' width="512" height="512"'
    sections = ""
    if cfg.arm is not None:
        from drone_sim.physics.arm import CARGO_BODY, arm_sections_xml

        sections = arm_sections_xml(cfg.arm, DRONE_BODY, f'name="{CARGO_BODY}"' in scenery)
    return f"""<mujoco model="drone-sim:{cfg.name}">
  <compiler angle="degree"/>
  <option timestep="{timestep}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <statistic extent="{extent:.3g}" center="0 0 1"/>
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="0" elevation="-20"/>
    <quality shadowsize="8192" offsamples="4"/>
    <map znear="0.005" zfar="400" haze="0.25" shadowclip="{12 / extent:.3g}"/>
    <rgba haze="0.82 0.88 0.95 1"/>
    <headlight ambient="{ambient:.3g} {ambient:.3g} {ambient * 1.08:.3g}"
               diffuse="{headlight:.3g} {headlight:.3g} {headlight:.3g}" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="{sky[0]}"
             rgb2="{sky[1]}" width="512" height="3072"/>
    <texture name="grid" type="2d" {ground_texture}{size_attr}/>
    <material name="ground" texture="grid" texrepeat="{ground_repeat:.3g} {ground_repeat:.3g}"
              texuniform="true" reflectance="0.0"/>
    <texture name="aruco" type="2d" file="aruco_landing.png"/>
    <material name="aruco" texture="aruco" specular="0.05" shininess="0.1"/>
    {assets_xml}
  </asset>
  <worldbody>
    <light name="sky_fill" directional="true" castshadow="false" pos="0 0 50"
           dir="-0.3 0.4 -1" diffuse="{fill:.3g} {fill:.3g} {fill:.3g}"/>
    <geom name="ground" type="plane" size="150 150 0.1" material="ground"
          friction="1.0 0.01 0.001"/>
    {scenery}
    {_drone_xml(cfg, af, spawn, sun_dir, sun_diffuse, spawn_yaw_deg, drone_com)}
  </worldbody>
{sections}</mujoco>
"""


def spawn_position(cfg: DroneConfig) -> np.ndarray:
    af = Airframe.from_config(cfg)
    return np.array([0.0, 0.0, af.rest_height + 0.011])
