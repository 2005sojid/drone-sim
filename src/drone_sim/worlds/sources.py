"""Where each world comes from, and how its files are laid out into ``Placed`` models."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from drone_sim.worlds.meshes import Placed


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """SDF / URDF convention: fixed-axis roll about x, then pitch about y, then yaw about z."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))  # fmt: skip
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def pose_matrix(text: str | None) -> np.ndarray:
    t = np.eye(4)
    if text:
        x, y, z, r, p, w = (float(v) for v in text.split())
        t[:3, :3] = _rpy_matrix(r, p, w)
        t[:3, 3] = (x, y, z)
    return t


def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


# ---- AWS RoboMaker small house (Gazebo SDF + COLLADA) -----------------------------------------


def _sdf_mesh(geom: ET.Element | None, models: Path) -> tuple[Path | None, np.ndarray]:
    if geom is None:
        return None, np.eye(4)
    uri = geom.findtext("geometry/mesh/uri")
    if not uri or not uri.startswith("model://"):
        return None, np.eye(4)
    scale = geom.findtext("geometry/mesh/scale")
    s = np.eye(4)
    if scale:
        s[:3, :3] = np.diag([float(v) for v in scale.split()])
    return models / uri[len("model://") :], pose_matrix(geom.findtext("pose")) @ s


def aws_house(raw: Path) -> tuple[list[Placed], dict]:
    models = raw / "models"
    world = ET.parse(raw / "worlds" / "small_house.world").getroot().find("world")
    placed = []
    for model in world.findall("model"):
        uri = model.findtext("include/uri")
        if not uri:
            continue
        sdf = ET.parse(models / uri[len("model://") :] / "model.sdf").getroot().find("model")
        at = pose_matrix(model.findtext("pose") or model.findtext("include/pose"))
        for link in sdf.findall("link"):
            at_link = at @ pose_matrix(link.findtext("pose"))
            visual, t_vis = _sdf_mesh(link.find("visual"), models)
            hit, t_hit = _sdf_mesh(link.find("collision"), models)
            if visual is None:
                continue
            # The collision mesh is placed like the visual one (it is drawn to match it);
            # its own pose and scale only nudge it a centimetre in two models.
            del t_hit
            placed.append(Placed(model.get("name"), visual, at_link @ t_vis, collision=hit))
    lights = []
    for light in world.findall("light"):
        if light.get("type") == "directional":
            continue
        t = pose_matrix(light.findtext("pose"))
        diffuse = [float(v) for v in (light.findtext("diffuse") or "0.5 0.5 0.5 1").split()][:3]
        lights.append({"name": light.get("name"), "pos": t[:3, 3].round(3).tolist(),
                       "power": round(sum(diffuse) / 3, 3)})  # fmt: skip
    meta = {
        "title": "AWS RoboMaker small house",
        "license": "MIT-0 (Amazon.com, 2019; its package.xml says Apache 2.0)",
        "source": "https://github.com/aws-robotics/aws-robomaker-small-house-world (branch ros1)",
        "indoor": True,
        "surface": "laminate",
        "lights": lights,
        "ceiling_m": "top",  # drawn without one, for Gazebo's view from above
    }
    return placed, meta


# ---- ReplicaCAD (Habitat: glTF, y up) ----------------------------------------------------------

# Habitat is y-up, MuJoCo z-up: x stays, y -> z, z -> -y.
Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)


def _habitat_transform(item: dict) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = _quat_matrix(item.get("rotation", [1, 0, 0, 0]))
    t[:3, 3] = item.get("translation", [0, 0, 0])
    return t


def _urdf_parts(urdf: Path) -> list[tuple[Path, np.ndarray]]:
    """The meshes of an articulated object (a fridge, a counter), all joints at zero."""
    root = ET.parse(urdf).getroot()
    child_of = {j.find("child").get("link"): j for j in root.findall("joint")}

    def link_pose(name: str) -> np.ndarray:
        j = child_of.get(name)
        if j is None:
            return np.eye(4)
        o = j.find("origin")
        t = np.eye(4)
        if o is not None:
            t[:3, :3] = _rpy_matrix(*(float(v) for v in o.get("rpy", "0 0 0").split()))
            t[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        return link_pose(j.find("parent").get("link")) @ t

    parts = []
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            o = vis.find("origin")
            t = np.eye(4)
            if o is not None:
                t[:3, :3] = _rpy_matrix(*(float(v) for v in o.get("rpy", "0 0 0").split()))
                t[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            parts.append((urdf.parent / mesh.get("filename"), link_pose(link.get("name")) @ t))
    return parts


def replicacad(raw: Path, layout: str = "apt_0") -> tuple[list[Placed], dict]:
    scene = json.loads((raw / "configs" / "scenes" / f"{layout}.scene_instance.json").read_text())
    placed = [Placed("stage", raw / "stages" / "frl_apartment_stage.glb", Y_UP_TO_Z_UP.copy())]
    for i, obj in enumerate(scene.get("object_instances", [])):
        name = obj["template_name"].split("/")[-1]
        cfg = json.loads((raw / "configs" / "objects" / f"{name}.object_config.json").read_text())
        visual = raw / "configs" / "objects" / cfg["render_asset"]
        hit = cfg.get("collision_asset")
        # Rigid objects: the translation is the asset's own origin (Habitat's default).
        t = Y_UP_TO_Z_UP @ _habitat_transform(obj)
        hit_path = raw / "configs" / "objects" / hit if hit else None
        placed.append(Placed(f"{name}_{i}", visual, t, collision=hit_path))
    for i, ao in enumerate(scene.get("articulated_object_instances", [])):
        name = ao["template_name"]
        urdfs = list((raw / "urdf").rglob(f"{name}.urdf"))
        if not urdfs:
            continue
        s = float(ao.get("uniform_scale", 1.0))
        base = Y_UP_TO_Z_UP @ _habitat_transform(ao) @ np.diag([s, s, s, 1.0])
        for k, (mesh, t) in enumerate(_urdf_parts(urdfs[0])):
            placed.append(Placed(f"{name}_{i}_{k}", mesh, base @ t))
    lights = []
    light_cfg = raw / "configs" / "lighting" / "frl_apartment_stage.lighting_config.json"
    if light_cfg.is_file():
        for k, light in json.loads(light_cfg.read_text()).get("lights", {}).items():
            if light.get("type") != "point":
                continue
            pos = Y_UP_TO_Z_UP[:3, :3] @ np.asarray(light["position"], float)
            power = round(min(1.0, 0.25 * float(light.get("intensity", 1))), 3)
            lights.append({"name": f"lamp{k}", "pos": pos.round(3).tolist(), "power": power})
    meta = {
        "title": f"ReplicaCAD apartment ({layout})",
        "license": "CC BY 4.0, ReplicaCAD (Meta AI): credit it when you share images",
        "source": "https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset",
        "indoor": True,
        "surface": "laminate",
        "lights": lights,
    }
    return placed, meta
