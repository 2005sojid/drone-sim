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


def landing_marker_half_extent() -> float:
    """Half the side of the textured square, white margin included (m)."""
    cells = _MARKER_CELLS + 2 * _MARGIN_CELLS
    return LANDING_MARKER_SIZE_M * cells / _MARKER_CELLS / 2


FRONT_RGBA = "0.90 0.25 0.20 1"
REAR_RGBA = "0.18 0.18 0.20 1"
BODY_RGBA = "0.12 0.12 0.14 1"


def _f(values) -> str:
    return " ".join(f"{v:.5g}" for v in values)


def _camera_axes(tilt_deg: float) -> str:
    """xyaxes for a body-mounted camera looking forward, tilted up by ``tilt_deg``."""
    t = math.radians(tilt_deg)
    right = (0.0, -1.0, 0.0)
    up = (-math.sin(t), 0.0, math.cos(t))
    return _f(right + up)


def _drone_xml(cfg: DroneConfig, af: Airframe, spawn: tuple[float, float, float]) -> str:
    hx, hy, hz = af.body_half
    arm_r = max(0.0035, af.arm_length * 0.035)
    leg_r = max(0.002, min(hx, hy) * 0.08)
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
        parts.append(
            f'<geom name="prop{i}" type="cylinder" pos="{x:.5g} {y:.5g} {pz:.5g}" '
            f'size="{cfg.propeller.diameter / 2:.5g} 0.0008" rgba="{prop_rgba}" '
            'contype="0" conaffinity="0" group="1"/>'
        )

    # Landing gear sits under the arms, 70 % of the way out (as on an F450 with legs), never
    # inside the body. A stance as narrow as the body tips over at ~20 deg with tall legs.
    leg_len = af.leg_height
    leg_r_xy = max(0.7 * af.arm_length, 0.7 * math.hypot(hx, hy)) / math.sqrt(2)
    for sx in (1, -1):
        for sy in (1, -1):
            lx, ly = sx * leg_r_xy, sy * leg_r_xy
            top = 0.0  # from the arm down; the foot (and so the rest height) is unchanged
            bottom = -hz - leg_len + leg_r
            parts.append(
                f'<geom name="leg{sx}{sy}" type="capsule" '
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
    if cfg.down_camera is not None:
        dc = cfg.down_camera
        parts.append(
            f'<camera name="{DOWN_CAMERA}" pos="0 0 {-hz - 0.002:.5g}" '
            f'xyaxes="{_camera_axes(dc.tilt_deg)}" fovy="{dc.vertical_fov_deg:.4g}"/>'
        )
    parts.append('<site name="imu" pos="0 0 0" size="0.002"/>')
    # Light that follows the drone and casts its shadow straight down: the best height cue.
    parts.append(
        '<light name="drone_sun" mode="trackcom" directional="true" castshadow="true" '
        'pos="0 0 12" dir="0.15 0.1 -1" diffuse="0.55 0.55 0.52" specular="0.1 0.1 0.1"/>'
    )

    inertia = _f(af.inertia)
    body = "\n      ".join(parts)
    return f"""
    <body name="{DRONE_BODY}" pos="{_f(spawn)}">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{af.mass:.6g}" diaginertia="{inertia}"/>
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


def build_mjcf(cfg: DroneConfig, timestep: float = 0.002, spawn_xy=(0.0, 0.0)) -> str:
    af = Airframe.from_config(cfg)
    spawn = (spawn_xy[0], spawn_xy[1], af.rest_height + 0.011)  # on top of the pad
    extent = max(1.0, af.arm_length * 8)
    return f"""<mujoco model="drone-sim:{cfg.name}">
  <compiler angle="degree"/>
  <option timestep="{timestep}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <statistic extent="{extent:.3g}" center="0 0 1"/>
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="0" elevation="-20"/>
    <quality shadowsize="8192" offsamples="4"/>
    <map znear="0.005" zfar="400" haze="0.25" shadowclip="{12 / extent:.3g}"/>
    <rgba haze="0.82 0.88 0.95 1"/>
    <headlight ambient="0.35 0.35 0.38" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.45 0.62 0.86"
             rgb2="0.88 0.93 0.98" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.42 0.55 0.33"
             rgb2="0.38 0.50 0.30" mark="edge" markrgb="0.55 0.65 0.45" width="512" height="512"/>
    <material name="ground" texture="grid" texrepeat="0.5 0.5" texuniform="true"
              reflectance="0.0"/>
    <texture name="aruco" type="2d" file="aruco_landing.png"/>
    <material name="aruco" texture="aruco" specular="0.05" shininess="0.1"/>
  </asset>
  <worldbody>
    <light name="sky_fill" directional="true" castshadow="false" pos="0 0 50"
           dir="-0.3 0.4 -1" diffuse="0.25 0.25 0.25"/>
    <geom name="ground" type="plane" size="150 150 0.1" material="ground"
          friction="1.0 0.01 0.001"/>
    {_scenery_xml()}
    {_drone_xml(cfg, af, spawn)}
  </worldbody>
</mujoco>
"""


def spawn_position(cfg: DroneConfig) -> np.ndarray:
    af = Airframe.from_config(cfg)
    return np.array([0.0, 0.0, af.rest_height + 0.011])
