"""Textured meshes (DAE, GLB, OBJ) into MuJoCo: what you see, and what you hit.

What you see: one OBJ mesh per texture (MuJoCo gives a geom one material), with its UVs,
drawn but never collided with. What you hit: the scene's collision meshes sampled into
4 cm voxels and merged into boxes. A box follows any shape (a wall with a doorway, a sofa),
which MuJoCo's convex hull of a whole mesh would not; the price is that surfaces grow by up
to one voxel. Surfaces within 3 cm of the floor are left out (the floor itself and rugs:
the ground plane carries the drone there), or every box would stand a voxel proud of it.

The conversion runs once (``drone-sim world fetch``) and is cached as ``world.json`` plus
the meshes and textures; ``load`` reads the cache, which needs no extra packages.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PITCH_M = 0.04  # collision voxel
FLOOR_SKIP_M = 0.03  # surfaces this close to the floor do not collide (floor, rugs)
MAX_TEXTURE_PX = 1024
CACHE_VERSION = 1


@dataclass
class Placed:
    """A model placed in the world. ``transform``: 4x4 from the file's coordinates (in its
    own unit) to the world (metres, z up)."""

    name: str
    visual: Path
    transform: np.ndarray
    collision: Path | None = None  # its own collision mesh; None: the visual one
    collide: bool = True


def unit_scale(path: Path) -> float:
    """Metres per file unit. COLLADA states it (<unit meter="0.01"/>: centimetres) and
    trimesh ignores it; glTF and OBJ are in metres."""
    if path.suffix.lower() == ".dae":
        m = re.search(rb'<unit[^>]*meter="([0-9.eE+-]+)"', path.read_bytes()[:20000])
        if m:
            return float(m.group(1))
    return 1.0


def world_meshes(path: Path, transform: np.ndarray) -> list:
    """Every triangle mesh in ``path``, moved into world coordinates."""
    import trimesh

    scene = trimesh.load(str(path), force="scene")
    s = unit_scale(path)
    to_world = transform @ np.diag([s, s, s, 1.0])
    out = []
    for node in scene.graph.nodes_geometry:
        t_node, name = scene.graph[node]
        g = scene.geometry[name]
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        m = g.copy()
        m.apply_transform(to_world @ t_node)
        m.update_faces(m.nondegenerate_faces())
        if len(m.faces):
            out.append(m)
    return out


def _colour(c, default=(0.7, 0.7, 0.7, 1.0)) -> tuple[float, ...]:
    if c is None:
        return default
    a = np.asarray(c, dtype=float).ravel()
    if a.size == 3:
        a = np.append(a, 255.0 if a.max() > 1.0 else 1.0)
    if a.max() > 1.0:
        a = a / 255.0
    return tuple(float(round(v, 3)) for v in a[:4])


def _look(mesh):
    """(texture image or None, rgba) of a trimesh mesh."""
    from trimesh.visual import ColorVisuals, TextureVisuals

    v = mesh.visual
    if isinstance(v, TextureVisuals):
        mat = v.material
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        rgba = _colour(
            getattr(mat, "baseColorFactor", None)
            if hasattr(mat, "baseColorFactor")
            else getattr(mat, "diffuse", None)
        )
        if v.uv is None or len(v.uv) != len(mesh.vertices):
            img = None
        return img, rgba
    if isinstance(v, ColorVisuals) and v.kind is not None:
        return None, _colour(np.asarray(v.face_colors).mean(axis=0))
    return None, (0.7, 0.7, 0.7, 1.0)


def _texture_png(img) -> bytes:
    """RGB PNG no larger than MAX_TEXTURE_PX (MuJoCo keeps every texture in GPU memory)."""
    rgb = np.asarray(img.convert("RGB"))[:, :, ::-1]
    h, w = rgb.shape[:2]
    k = MAX_TEXTURE_PX / max(h, w)
    if k < 1:
        rgb = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", rgb)
    if not ok:
        raise RuntimeError("could not encode a texture")
    return png.tobytes()


def _obj(verts: np.ndarray, faces: np.ndarray, uv: np.ndarray | None) -> bytes:
    buf = io.StringIO()
    np.savetxt(buf, verts, fmt="v %.5f %.5f %.5f")
    f = faces + 1
    if uv is not None:
        np.savetxt(buf, uv, fmt="vt %.5f %.5f")
        np.savetxt(buf, np.repeat(f, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
    else:
        np.savetxt(buf, f, fmt="f %d %d %d")
    return buf.getvalue().encode()


def merge_boxes(occ: np.ndarray) -> list[tuple[int, int, int, int, int, int]]:
    """Cover the True cells of a 3D grid with boxes (inclusive index ranges), greedily:
    grow along x, then y, then z. A flat wall becomes a handful of boxes."""
    occ = occ.copy()
    nx, ny, nz = occ.shape
    boxes = []
    for x, y, z in np.argwhere(occ):
        if not occ[x, y, z]:
            continue
        x1 = x
        while x1 + 1 < nx and occ[x1 + 1, y, z]:
            x1 += 1
        y1 = y
        while y1 + 1 < ny and occ[x : x1 + 1, y1 + 1, z].all():
            y1 += 1
        z1 = z
        while z1 + 1 < nz and occ[x : x1 + 1, y : y1 + 1, z1 + 1].all():
            z1 += 1
        occ[x : x1 + 1, y : y1 + 1, z : z1 + 1] = False
        boxes.append((int(x), int(y), int(z), int(x1), int(y1), int(z1)))
    return boxes


def collision_boxes(meshes: list, pitch: float = PITCH_M, floor_z: float = 0.0) -> list:
    """Boxes (cx, cy, cz, hx, hy, hz) covering the surfaces of ``meshes``."""
    import trimesh

    pts = []
    for m in meshes:
        n = int(min(4e6, max(1000, m.area / (pitch / 3) ** 2)))  # ~9 points per voxel face
        p, _ = trimesh.sample.sample_surface(m, n, seed=0)
        pts += [p, m.vertices]
    if not pts:
        return []
    p = np.vstack(pts)
    base = floor_z + FLOOR_SKIP_M  # the grid starts here, so no box reaches below it
    p = p[p[:, 2] > base]
    if not len(p):
        return []
    origin = np.array([0.0, 0.0, base])
    idx = np.floor((p - origin) / pitch).astype(np.int64)
    pad = 3  # empty voxels round the edge: the closing below grows by 2 and must not wrap
    lo = idx.min(axis=0) - pad
    idx -= lo
    occ = np.zeros(tuple(idx.max(axis=0) + 1 + pad), bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    occ = _close(occ)
    out = []
    for x0, y0, z0, x1, y1, z1 in merge_boxes(occ):
        a = origin + (lo + np.array([x0, y0, z0])) * pitch
        b = origin + (lo + np.array([x1, y1, z1]) + 1) * pitch
        a[2] = max(a[2], base)  # the closing may reach one voxel under the grid's start
        c, h = (a + b) / 2, (b - a) / 2
        out.append([round(float(v), 4) for v in (*c, *h)])
    return out


def _close(occ: np.ndarray) -> np.ndarray:
    """Morphological closing (3 x 3 x 3): fills the gaps random surface samples leave and
    the inside of a wall two or three voxels thick, so a wall merges into a few boxes."""

    def shifted(a, op):
        out = a.copy()
        for axis in range(3):
            for step in (1, -1):
                out = op(out, np.roll(a, step, axis=axis))
        return out

    grown = shifted(occ, np.logical_or)
    grown = shifted(grown, np.logical_or)  # dilate twice (6-neighbourhood): fills 2-voxel gaps
    shrunk = shifted(grown, np.logical_and)
    shrunk = shifted(shrunk, np.logical_and)
    return shrunk | occ


def convert(
    placed: list[Placed],
    out_dir: Path,
    meta: dict,
    pitch: float = PITCH_M,
    log=print,
) -> dict:
    """Write the cache for ``placed`` into ``out_dir``; returns its world.json content."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[str, dict] = {}  # texture/colour -> merged geometry
    textures: dict[str, str] = {}  # image hash -> file
    boxes: list = []
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    floor_z = float(meta.get("floor_z", 0.0))
    # The visible floor a hair above the ground plane, or the two flicker (z-fighting).
    lift = float(meta.get("lift_m", 0.002))
    for i, p in enumerate(placed):
        meshes = world_meshes(p.visual, p.transform)
        for m in meshes:
            img, rgba = _look(m)
            if img is not None:
                h = hashlib.md5(np.asarray(img).tobytes()).hexdigest()[:12]
                if h not in textures:
                    textures[h] = f"t{len(textures):03d}.png"
                    (out_dir / textures[h]).write_bytes(_texture_png(img))
                key = f"{textures[h]}|{rgba}"
            else:
                key = f"-|{rgba}"
            g = groups.setdefault(
                key,
                {"v": [], "f": [], "uv": [], "n": 0, "rgba": rgba,
                 "texture": textures[h] if img is not None else None},
            )  # fmt: skip
            g["v"].append(np.asarray(m.vertices) + np.array([0.0, 0.0, lift]))
            g["f"].append(np.asarray(m.faces) + g["n"])
            if img is not None:
                g["uv"].append(np.asarray(m.visual.uv)[:, :2])
            g["n"] += len(m.vertices)
            lo, hi = np.minimum(lo, m.bounds[0]), np.maximum(hi, m.bounds[1])
        if p.collide:
            hit = meshes if p.collision is None else world_meshes(p.collision, p.transform)
            boxes += collision_boxes(hit, pitch, floor_z)
        log(f"  [{i + 1}/{len(placed)}] {p.name}: {sum(len(m.faces) for m in meshes)} faces")
    pieces = []
    for k, g in enumerate(groups.values()):
        verts, faces = np.vstack(g["v"]), np.vstack(g["f"])
        uv = np.vstack(g["uv"]) if g["texture"] else None
        file = f"m{k:03d}.obj"
        (out_dir / file).write_bytes(_obj(verts, faces, uv))
        pieces.append({"mesh": file, "texture": g["texture"], "rgba": list(g["rgba"])})
    ceiling = None
    if meta.get("ceiling_m"):
        # A model drawn for a top-down view has no ceiling; a real room has one (it makes the
        # light indoors, and the drone can hit it). A slab over the whole footprint.
        z = float(hi[2]) if meta["ceiling_m"] == "top" else float(meta["ceiling_m"])
        ceiling = [round(float((lo[0] + hi[0]) / 2), 3), round(float((lo[1] + hi[1]) / 2), 3),
                   z + 0.03, round(float((hi[0] - lo[0]) / 2), 3),
                   round(float((hi[1] - lo[1]) / 2), 3), 0.03]  # fmt: skip
        boxes.append(ceiling)
    world = {
        "version": CACHE_VERSION,
        **meta,
        "pieces": pieces,
        "boxes": boxes,
        "ceiling": ceiling,
        "bounds": [lo.round(3).tolist(), hi.round(3).tolist()],
    }
    (out_dir / "world.json").write_text(json.dumps(world), encoding="utf-8")
    log(f"  {len(pieces)} meshes, {len(textures)} textures, {len(boxes)} collision boxes")
    return world


# ---- free floor ------------------------------------------------------------------------------


def _largest_rectangle(free: np.ndarray, min_side: int = 1) -> tuple[int, int, int, int, int]:
    """Largest all-True axis-aligned rectangle with both sides at least ``min_side`` cells:
    (area, r0, r1, c0, c1), inclusive; area 0 if there is none. Every maximal rectangle is
    a histogram bar at full height and full width, so the constrained best is among them."""
    best = (0, 0, -1, 0, -1)
    heights = np.zeros(free.shape[1], int)
    for r in range(free.shape[0]):
        heights = np.where(free[r], heights + 1, 0)
        stack: list[int] = []
        for c in range(len(heights) + 1):
            h = heights[c] if c < len(heights) else 0
            while stack and heights[stack[-1]] >= h:
                top = stack.pop()
                left = stack[-1] + 1 if stack else 0
                area = heights[top] * (c - left)
                if area > best[0] and heights[top] >= min_side and c - left >= min_side:
                    best = (int(area), r - heights[top] + 1, r, left, c - 1)
            stack.append(c)
    return best


def open_areas(
    boxes: list,
    bounds: list,
    indoor: bool,
    cell: float = 0.1,
    margin: float = 0.35,
    min_side: float = 1.0,
    clear_to: float = 2.0,
    count: int = 6,
) -> list[tuple[float, float, float, float, float]]:
    """Open floor: rectangles (x0, x1, y0, y1, ceiling height) with nothing between 3 cm
    and ``clear_to`` above them, ``margin`` from anything, at least ``min_side`` across;
    indoors also enclosed by walls (so not the garden round a house). Largest first."""
    (x0, y0, _), (x1, y1, _) = bounds
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    blocked = np.zeros((ny, nx), bool)
    roof = np.full((ny, nx), np.inf)
    for cx, cy, cz, hx, hy, hz in boxes:
        c0 = max(0, int((cx - hx - x0) / cell))
        c1 = min(nx, int(np.ceil((cx + hx - x0) / cell)))
        r0 = max(0, int((cy - hy - y0) / cell))
        r1 = min(ny, int(np.ceil((cy + hy - y0) / cell)))
        if cz - hz < clear_to and cz + hz > FLOOR_SKIP_M:
            blocked[r0:r1, c0:c1] = True
        if cz - hz >= clear_to:
            roof[r0:r1, c0:c1] = np.minimum(roof[r0:r1, c0:c1], cz - hz)
    free = ~blocked
    if indoor:
        # Inside: not reachable from the edge of the map without crossing a wall, doorways
        # (up to ~1 m) closed by thickening the walls first.
        k = max(1, round(0.5 / cell))
        walls = cv2.dilate(blocked.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        flood = np.pad(1 - walls, 1, constant_values=1).astype(np.uint8)
        mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
        cv2.floodFill(flood, mask, (0, 0), 2)
        free &= flood[1:-1, 1:-1] != 2
    top = float(bounds[1][2])
    k = max(1, round(margin / cell))
    free = cv2.erode(free.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    out = []
    need = round(min_side / cell)
    while len(out) < count:
        area, r0, r1, c0, c1 = _largest_rectangle(free, need)
        if area == 0:
            break
        above = roof[r0 : r1 + 1, c0 : c1 + 1].min()
        ceiling = (float(above) if np.isfinite(above) else top) if indoor else 30.0
        out.append((round(float(x0 + c0 * cell), 2), round(float(x0 + (c1 + 1) * cell), 2),
                    round(float(y0 + r0 * cell), 2), round(float(y0 + (r1 + 1) * cell), 2),
                    round(ceiling, 2)))  # fmt: skip
        g = round(0.5 / cell)  # the next area at least half a metre away
        free[max(0, r0 - g) : r1 + 1 + g, max(0, c0 - g) : c1 + 1 + g] = False
    return out


# ---- the cache in a MuJoCo scene ---------------------------------------------------------------


def load(cache_dir: Path) -> dict:
    path = cache_dir / "world.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    world = json.loads(path.read_text(encoding="utf-8"))
    if world.get("version") != CACHE_VERSION:
        raise ValueError(f"{path}: converted by another version: run drone-sim world fetch again")
    return world


def mjcf_parts(world: dict, cache_dir: Path, prefix: str = "w") -> tuple[str, str, dict]:
    """(worldbody xml, asset xml, asset files) for a converted world."""
    assets: dict[str, bytes] = {}
    axml, body = [], []
    for i, p in enumerate(world["pieces"]):
        name = f"{prefix}{i:03d}"
        file = f"{prefix}_{p['mesh']}"
        assets[file] = (cache_dir / p["mesh"]).read_bytes()
        axml.append(f'<mesh name="{name}" file="{file}" inertia="shell"/>')
        rgba = " ".join(f"{v:.3g}" for v in p["rgba"])
        if p["texture"]:
            tex = f"{prefix}_{p['texture']}"
            if tex not in assets:
                assets[tex] = (cache_dir / p["texture"]).read_bytes()
                axml.append(f'<texture name="{tex[:-4]}" type="2d" file="{tex}"/>')
            axml.append(f'<material name="{name}" texture="{tex[:-4]}" rgba="{rgba}" '
                        'specular="0.1" shininess="0.2"/>')  # fmt: skip
        else:
            axml.append(f'<material name="{name}" rgba="{rgba}" specular="0.1" shininess="0.2"/>')
        # Group 2: drawn, but left out of the rays physics casts (the boxes stand for it).
        body.append(f'<geom type="mesh" mesh="{name}" material="{name}" contype="0" '
                    'conaffinity="0" group="2"/>')  # fmt: skip
    if world.get("ceiling"):
        cx, cy, cz, hx, hy, hz = world["ceiling"]
        body.append(
            f'<geom type="box" pos="{cx:.4g} {cy:.4g} {cz:.4g}" contype="0" '
            f'conaffinity="0" size="{hx:.4g} {hy:.4g} {hz:.4g}" rgba="0.93 0.93 0.91 1"/>'
        )
    for cx, cy, cz, hx, hy, hz in world["boxes"]:
        body.append(f'<geom type="box" pos="{cx:.4g} {cy:.4g} {cz:.4g}" '
                    f'size="{hx:.4g} {hy:.4g} {hz:.4g}" group="3" rgba="0 0 0 0"/>')  # fmt: skip
    return "\n    ".join(body), "\n    ".join(axml), assets
