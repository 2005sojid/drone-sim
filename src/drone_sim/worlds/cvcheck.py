"""Does the dock's marker detection hold up in this world, in this light?

For each world and light: a dock on an open patch of floor, the drone's landing camera at
random poses above it (0.15-1.5 m up, a few degrees of tilt, the drift and turn rates of a
hover, so the blur of a real one), its image degraded as the camera module would deliver it
(auto exposure, gain noise, lens, motion blur) and given to the same OpenCV ArUco code the
drone runs. Scored per marker against where it truly is: found when in view, missed, seen
when it is not (a false detection), and how far off the position from it is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np

from drone_sim.config import DroneConfig, load_profile
from drone_sim.dock import dock_assets, dock_xml
from drone_sim.missions.docking import dock_for
from drone_sim.perception.aruco import ArucoDetector
from drone_sim.physics.scene import (
    ARUCO_DICT,
    DOWN_CAMERA,
    DRONE_BODY,
    FPV_CAMERA,
    build_mjcf,
    scene_assets,
)
from drone_sim.sensors.camera import _MJ_TO_CV, CameraSensor
from drone_sim.worlds import catalog

HEIGHTS_M = (0.15, 1.5)
BANDS_M = (0.4, 0.8)  # scores are kept per height band: below 0.4 m, 0.4-0.8 m, above


def band(h: float) -> int:
    return sum(h >= b for b in BANDS_M)


@dataclass
class Score:
    world: str
    light: str
    frames: int = 0
    # (marker id, height band) -> frames it was fully in view / of those, frames it was found
    in_view: dict = field(default_factory=dict)
    found: dict = field(default_factory=dict)
    false: int = 0  # detections of a marker that was not in view (or not on the dock)
    errors_cm: list = field(default_factory=list)  # position error of each correct detection
    exposure_ms: list = field(default_factory=list)
    gain: list = field(default_factory=list)
    samples: list = field(default_factory=list)  # a few images, for a contact sheet

    def counts(self, marker_id: int, bands=(0, 1, 2)) -> tuple[int, int]:
        """(found, in view) over the height bands."""
        return (sum(self.found.get((marker_id, b), 0) for b in bands),
                sum(self.in_view.get((marker_id, b), 0) for b in bands))  # fmt: skip


def _quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, yaw]), "xyz")
    return q


def _corners_world(dock, dx: float, dy: float, yaw_deg: float, marker) -> np.ndarray:
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    h = marker.size_m / 2
    local = np.array([[-h, h], [h, h], [h, -h], [-h, -h]]) + np.array([marker.x, marker.y])
    xy = local @ np.array([[c, s], [-s, c]]) + (dx, dy)
    return np.column_stack([xy, np.full(4, dock.thickness_m)])


def _in_view(pts_w: np.ndarray, r_wc: np.ndarray, c_w: np.ndarray, sensor) -> bool:
    p_c = (pts_w - c_w) @ r_wc
    if np.any(p_c[:, 2] <= 0.02):
        return False
    img, _ = cv2.projectPoints(p_c, np.zeros(3), np.zeros(3), sensor.K, sensor.dist)
    img = img.reshape(-1, 2)
    m = 2.0
    return bool(np.all((img[:, 0] >= m) & (img[:, 0] <= sensor.width - 1 - m)
                       & (img[:, 1] >= m) & (img[:, 1] <= sensor.height - 1 - m)))  # fmt: skip


def check(
    world: str,
    light: str,
    profile: DroneConfig | str = "esp32_mini",
    dock: str = "strips_aligned",
    frames: int = 40,
    seed: int = 0,
    keep: int = 3,
) -> Score:
    cfg = profile if isinstance(profile, DroneConfig) else load_profile(profile)
    rng = np.random.default_rng(seed)
    pl = catalog.place(world, light, seed)
    cfg = pl.with_camera(cfg)
    d = dock_for(cfg, dock)
    x0, x1, y0, y1 = pl.bounds
    dx, dy = (x0 + x1) / 2, (y0 + y1) / 2
    dyaw = float(rng.uniform(-180, 180))
    files, axml = dock_assets(d)
    parts = pl.scene_parts(dock_xml(d, dx, dy, dyaw), files, axml)
    xml = build_mjcf(cfg, scenery=parts.scenery_xml, ground_texture=parts.ground_texture,
                     ground_repeat=parts.ground_repeat, sun_dir=parts.sun_dir,
                     sun_diffuse=parts.sun_diffuse, ambient=parts.ambient,
                     assets_xml=parts.assets_xml, spawn_xy=(dx, dy), headlight=parts.headlight,
                     sky=parts.sky, fill=parts.fill)  # fmt: skip
    model = mujoco.MjModel.from_xml_string(xml, scene_assets() | parts.assets)
    data = mujoco.MjData(model)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, DRONE_BODY)
    cam = cfg.landing_camera
    name = DOWN_CAMERA if cfg.down_camera is not None else FPV_CAMERA
    sensor = CameraSensor(model, data, cam, name, body, seed)
    detector = ArucoDetector({m.marker_id: m.size_m for m in d.markers}, ARUCO_DICT)
    truth_xy = {m.marker_id: _corners_world(d, dx, dy, dyaw, m) for m in d.markers}
    score = Score(world, light)
    try:
        for i in range(frames):
            h = float(rng.uniform(*HEIGHTS_M))
            # Over the dock most of the time, and a quarter of the frames beside it: the
            # floor, the furniture, nothing that should be called a marker.
            reach = (0.35 * h + 0.05) * (3.0 if rng.random() < 0.25 else 1.0)
            ang = rng.uniform(0, 2 * math.pi)
            r = reach * math.sqrt(rng.random())
            pos = np.array([dx + r * math.cos(ang), dy + r * math.sin(ang), h + 0.03])
            rpy = (*rng.normal(0, math.radians(3), 2), rng.uniform(-math.pi, math.pi))
            data.qpos[:3] = pos
            data.qpos[3:7] = _quat(*rpy)
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            rot = data.xmat[body].reshape(3, 3).copy()
            truth = SimpleNamespace(
                time=i * 0.1, rotation=rot, position=pos.copy(), altitude=h,
                velocity_body=np.append(rng.normal(0, 0.1, 2), 0.0),
                angular_velocity=rng.normal(0, 0.2, 3),
            )  # fmt: skip
            sensor._ae = None  # a camera that has hovered here a moment: exposure settled
            frame = sensor.capture(data, truth, truth)
            r_wc = data.cam_xmat[sensor.cam_id].reshape(3, 3) @ _MJ_TO_CV
            c_w = data.cam_xpos[sensor.cam_id].copy()
            visible = {k for k, pts in truth_xy.items() if _in_view(pts, r_wc, c_w, sensor)}
            hb = band(h)
            for k in visible:
                score.in_view[k, hb] = score.in_view.get((k, hb), 0) + 1
            for det in detector.detect(frame):
                if det.marker_id not in visible:
                    score.false += 1
                    continue
                score.found[det.marker_id, hb] = score.found.get((det.marker_id, hb), 0) + 1
                est = ArucoDetector.to_world_offset(frame, det)
                true = truth_xy[det.marker_id].mean(axis=0) - pos
                score.errors_cm.append(100 * float(np.linalg.norm(est[:2] - true[:2])))
            score.frames += 1
            score.exposure_ms.append(frame.exposure_ms)
            score.gain.append(frame.gain)
            if len(score.samples) < keep and visible:
                score.samples.append((frame.image.copy(), h, frame.exposure_ms, frame.gain))
    finally:
        sensor.close()
    return score


def contact_sheet(scores: list[Score], tile_px: int = 240) -> np.ndarray:
    """One row per world and light: its sample frames, labelled."""
    rows = []
    for s in scores:
        tiles = []
        for img, h, exp, gain in s.samples:
            t = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (tile_px, tile_px * 3 // 4))
            cv2.putText(t, f"{h:.2f} m {exp:.0f} ms x{gain:.1f}", (6, t.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
            tiles.append(t)
        while len(tiles) < 3:
            tiles.append(np.zeros((tile_px * 3 // 4, tile_px, 3), np.uint8))
        label = np.zeros((tile_px * 3 // 4, 170, 3), np.uint8)
        cv2.putText(label, s.world, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(label, s.light, (8, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        rows.append(np.hstack([label, *tiles[:3]]))
    return np.vstack(rows) if rows else np.zeros((10, 10, 3), np.uint8)


def table(scores: list[Score], big_id: int = 1, small_id: int = 2) -> list[dict]:
    """One row per world and light (patches pooled). The big marker over every height;
    the small one below the first band (0.4 m), where the final descent needs it."""
    rows: dict[tuple[str, str], dict] = {}
    for s in scores:
        r = rows.setdefault(
            (s.world, s.light),
            {
                "world": s.world,
                "light": s.light,
                "frames": 0,
                "big_found": 0,
                "big_in_view": 0,
                "small_found": 0,
                "small_in_view": 0,
                "false": 0,
                "_err": [],
                "_exp": [],
                "_gain": [],
            },
        )
        r["frames"] += s.frames
        f, n = s.counts(big_id)
        r["big_found"] += f
        r["big_in_view"] += n
        f, n = s.counts(small_id, bands=(0,))
        r["small_found"] += f
        r["small_in_view"] += n
        r["false"] += s.false
        r["_err"] += s.errors_cm
        r["_exp"] += s.exposure_ms
        r["_gain"] += s.gain
    out = []
    for r in rows.values():
        err, exp, gain = r.pop("_err"), r.pop("_exp"), r.pop("_gain")
        r["err_p50_cm"] = round(float(np.percentile(err, 50)), 2) if err else ""
        r["err_p90_cm"] = round(float(np.percentile(err, 90)), 2) if err else ""
        r["exposure_ms"] = round(float(np.median(exp)), 1)
        r["gain"] = round(float(np.median(gain)), 2)
        out.append(r)
    return out


def format_table(rows: list[dict]) -> str:
    def pct(f, n):
        return f"{f:3d}/{n:<3d} {100 * f / n:3.0f} %" if n else "   -        "

    lines = [f"{'world':14} {'light':9} {'big marker':>14} {'small <0.4 m':>14} {'false':>5} "
             f"{'error p50/p90':>14} {'exposure':>9} {'gain':>5}"]  # fmt: skip
    for r in rows:
        err = f"{r['err_p50_cm']}/{r['err_p90_cm']} cm" if r["err_p50_cm"] != "" else "-"
        lines.append(
            f"{r['world']:14} {r['light']:9} {pct(r['big_found'], r['big_in_view']):>14} "
            f"{pct(r['small_found'], r['small_in_view']):>14} {r['false']:5d} {err:>14} "
            f"{r['exposure_ms']:6.1f} ms {r['gain']:5.1f}"
        )
    return "\n".join(lines)
