"""Charging docks: what the drone lands on, how it finds it, and whether it then charges.

A dock is a board on the floor with

* conductive **contacts** (copper tape or plates) of two polarities. The drone's feet are its
  contacts; each foot goes to the charger through a diode bridge, so it does not matter
  which foot lands on which polarity, only that at least one foot sits on each and no foot
  bridges two (that shorts the supply);
* ArUco **markers**: a large one to find the dock from the search height, a small one at
  the landing point that stays in view almost down to the touchdown;
* optionally **guides**: sloped walls round a pocket that slide the feet into place
  (a funnel; printed or cut from plywood).

Whether a landing charges is judged after the drone has settled, from where MuJoCo has put
it: the copper each foot touches in MuJoCo's contacts, plus the copper a foot stands over
within its spring travel (a rigid frame rocks on two feet over a 0.1 mm step; sprung feet
all touch), the force on each foot, and whether the drone stands level. A prop
that touches a guide wall on the way down is a strike (on a real drone: a broken prop and
a fall), found with ``mj_geomDistance`` so it does not change the physics.

``DOCKS`` are drawn for the micro (``esp32_mini``: feet on a 45.6 mm square, 2 mm radius;
props of 22.5 mm radius whose underside is 23.6 mm above the feet); ``design()`` builds
one for other feet.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import cv2
import mujoco
import numpy as np

from drone_sim.physics.scene import ARUCO_DICT

DOCK_BODY = "dock"
_MARKER_CELLS = 6  # 4x4 bits + 1-cell black border on each side
_MARGIN_CELLS = 1  # white quiet zone printed round each marker

# Copper on plywood / PLA, and the feet's plastic on it: a static friction of ~0.3-0.5 is
# typical for dry plastics [E]; the dock matrix tries both ends.
DEFAULT_FRICTION = 0.4


@dataclass(frozen=True)
class Marker:
    marker_id: int
    size_m: float  # black square edge (the printed sheet is 8/6 of that with its margin)
    x: float = 0.0  # centre in the dock frame, m; the landing point is the origin
    y: float = 0.0

    @property
    def half_extent(self) -> float:
        return self.size_m * (_MARKER_CELLS + 2 * _MARGIN_CELLS) / _MARKER_CELLS / 2


@dataclass(frozen=True)
class Contact:
    """A conductive rectangle on the dock top, in the dock frame (m)."""

    polarity: int  # +1 or -1
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class Guide:
    """Sloped walls round a square pocket at the landing point: a funnel for the feet."""

    pocket_m: float  # inner side of the pocket (its floor carries the contacts)
    height_m: float  # wall height above the pocket floor
    slope_deg: float  # wall angle from the horizontal


@dataclass(frozen=True)
class Dock:
    name: str
    description: str
    size_m: tuple[float, float]  # board, x by y
    thickness_m: float
    contacts: tuple[Contact, ...]
    markers: tuple[Marker, ...]
    land_yaw_deg: float | None = None  # drone heading relative to the dock; None: any
    guide: Guide | None = None
    friction: float = DEFAULT_FRICTION
    board_offset_y: float = 0.0  # board centre from the landing point (room for the marker)
    board_rgba: str = "0.78 0.68 0.52 1"  # plywood

    @property
    def top_z(self) -> float:
        """Height of the surface the feet stand on (contacts included)."""
        return self.thickness_m + CONTACT_THICKNESS_M

    @property
    def search_marker(self) -> Marker:
        return max(self.markers, key=lambda m: m.size_m)

    @property
    def final_marker(self) -> Marker:
        """The marker at the landing point: in view the longest on the way down."""
        return min(self.markers, key=lambda m: (math.hypot(m.x, m.y), m.size_m))

    def check(self) -> None:
        """Markers must not cover contacts (a foot on paper does not conduct)."""
        ids = [m.marker_id for m in self.markers]
        if len(set(ids)) != len(ids):
            raise ValueError(f"dock {self.name}: marker ids repeat")
        for m in self.markers:
            e = m.half_extent
            for c in self.contacts:
                if m.x + e > c.x0 and m.x - e < c.x1 and m.y + e > c.y0 and m.y - e < c.y1:
                    raise ValueError(f"dock {self.name}: marker {m.marker_id} covers a contact")


CONTACT_THICKNESS_M = 0.0001
# Sprung feet (a bent phosphor-bronze strip, a coil): how far each reaches down past the
# others. A rigid frame on 0.1 mm copper rocks on two feet; plywood is flat to ~0.5 mm
# over 26 cm, copper tape wrinkles [E]. 0: rigid feet.
FOOT_TRAVEL_M = 0.0005


def strips(
    area: float, pitch: float, gap: float, y0: float, y1: float, centred: bool = True
) -> tuple[Contact, ...]:
    """Strips along y, alternating polarity, filling ``area`` across (centred on x = 0).
    ``centred``: a strip in the middle; otherwise a gap in the middle (the feet then stand
    mid-strip either side of it when the pitch is their spacing)."""
    c0 = pitch / 2 if centred else 0.0  # a gap centre
    k0 = -math.floor((area / 2 + c0) / pitch) - 1
    out = []
    k = k0
    while True:
        x0 = c0 + k * pitch + gap / 2
        x1 = c0 + (k + 1) * pitch - gap / 2
        if x0 >= area / 2:
            break
        x0, x1 = max(x0, -area / 2), min(x1, area / 2)  # the outer ones cut at the edge
        if x1 - x0 > _MIN_PIECE:
            out.append(Contact(1 if k % 2 == 0 else -1, x0, y0, x1, y1))
        k += 1
    return tuple(out)


# ---- designs ----------------------------------------------------------------------------------
# Drawn for the micro (feet on a 45.6 mm square) and rebuilt for other feet by ``design``:
# the pattern and the small marker scale with the feet, the contact area only by the feet's
# span (the landing error is a few cm for either drone), the search marker with the
# search height. Patterns were chosen by a Monte-Carlo over the flown landing spread
# (``charge_probability``), then flown (docs/dock.md).

_BIG = 0.12  # search marker: 26 px (the detector's minimum) from ~1.1 m; searched from 0.9 m
_SMALL = 0.028  # landing-point marker: its 37 mm sheet fits between the feet (41.6 mm apart)
_FOOT_SPAN = 0.0456  # the micro's feet, centre to centre
_GAP = 0.003  # set by the foot's tip (2 mm domes), not by the drone's size
_MIN_PIECE = 0.005  # narrower pieces of tape are dropped: nobody lays a 1 mm strip
_MARGIN = 0.107  # contacts reach this far past the feet: the flown spread's 99 %


def cut_hole(contacts: tuple[Contact, ...], half: float) -> tuple[Contact, ...]:
    """Remove a square hole of half-side ``half`` round the origin (for the small marker):
    a contact crossing it is split into what is left of it on each side."""
    out = []
    for c in contacts:
        if c.x1 <= -half or c.x0 >= half or c.y1 <= -half or c.y0 >= half:
            out.append(c)
            continue
        for x0, y0, x1, y1 in (
            (c.x0, c.y0, c.x1, -half),  # below
            (c.x0, half, c.x1, c.y1),  # above
            (c.x0, -half, -half, half),  # left of it
            (half, -half, c.x1, half),  # right of it
        ):
            x0, y0 = max(x0, c.x0), max(y0, c.y0)
            x1, y1 = min(x1, c.x1), min(y1, c.y1)
            if x1 - x0 > _MIN_PIECE and y1 - y0 > _MIN_PIECE:  # no slivers of tape
                out.append(Contact(c.polarity, x0, y0, x1, y1))
    return tuple(out)


def _board(name: str, description: str, k: float, big_m: float, contacts, area: float,
           **kw) -> Dock:  # fmt: skip
    """A flat board: the contacts round the landing point, the big marker beside them."""
    small = Marker(2, _SMALL * k)
    big = Marker(1, big_m)
    y_big = area / 2 + 0.005 + big.half_extent
    lo, hi = -area / 2 - 0.01, y_big + big.half_extent + 0.01  # board edges in y
    return Dock(
        name=name,
        description=description,
        size_m=(max(area, 2 * big.half_extent) + 0.02, hi - lo),  # the sheet on the board
        board_offset_y=(lo + hi) / 2,
        thickness_m=0.006,
        contacts=cut_hole(contacts, small.half_extent + 0.001),
        markers=(Marker(1, big_m, 0.0, y_big), small),
        **kw,
    )


def _strip_dock(k: float, big_m: float) -> Dock:
    # Any heading. Over a uniform heading, a pitch just under the feet's span (44 mm)
    # puts feet on both polarities most often (Monte-Carlo: 94 %, flown 49 of 50; what
    # it loses is a foot on the small marker's paper with another in a gap).
    area = _FOOT_SPAN * k + 2 * _MARGIN
    pitch = 0.044 * k
    return _board(
        "strips",
        f"strips {(pitch - _GAP) * 1000:.0f} mm wide, 3 mm gaps; any heading",
        k, big_m, strips(area, pitch, _GAP, -area / 2, area / 2, centred=True), area,
    )  # fmt: skip


def _aligned_dock(k: float, big_m: float) -> Dock:
    # The drone turns to a set heading over the strips (any of four, 90 deg apart). Square
    # to them, with the pitch at the feet's span, both pairs of feet share one phase:
    # flown, they ended in two gaps at once 8 % of the time (a domed foot slides off a
    # 0.1 mm edge into the groove). At 30 deg each foot has its own phase, and a 42 mm
    # pitch puts feet on both polarities wherever the drone lands (Monte-Carlo: 98 %;
    # 97.5 % with the heading 3 deg off).
    area = _FOOT_SPAN * k + 2 * _MARGIN
    pitch = 0.042 * k
    return _board(
        "strips_aligned",
        f"strips {(pitch - _GAP) * 1000:.0f} mm wide, 3 mm gaps; the drone lands turned "
        "30 deg to them",
        k, big_m, strips(area, pitch, _GAP, -area / 2, area / 2, centred=False), area,
        land_yaw_deg=30.0,
    )  # fmt: skip


def _plates_dock(k: float, big_m: float) -> Dock:
    # The obvious design, for comparison: two plates either side of a slit. The drone
    # must land square to it with its left feet on one and its right feet on the other,
    # so it forgives only +-(22.8 - 1.5) mm across the slit (Monte-Carlo: 58 %).
    area = _FOOT_SPAN * k + 2 * _MARGIN
    a = area / 2
    return _board(
        "plates",
        "two copper plates 3 mm apart; the heading matters (the naive design)",
        k, big_m, (Contact(1, -a, -a, -_GAP / 2, a), Contact(-1, _GAP / 2, -a, a, a)), area,
        land_yaw_deg=0.0,
    )  # fmt: skip


def _funnel_dock(k: float, big_m: float) -> Dock:
    # A printed pocket with sloped walls, contacts in it. The micro's props turn only
    # 23.6 mm above its feet and 55 mm out from the centre; tipping 15 deg on a wall (as
    # it does, flown) brings a prop tip 14 mm lower, so walls must stay under ~10 mm. At
    # 30 deg (steep enough to slide on at a friction of 0.4) they reach only 14 mm past
    # the pocket: they centre a drone that lands within ~1.6 cm, which it does anyway.
    # (Scaled as a whole for another drone: its props may allow more; not checked.)
    pocket = 0.050 * k
    gd = Guide(pocket, 0.008 * k, 30.0)
    reach = pocket / 2 + gd.height_m / math.tan(math.radians(gd.slope_deg))
    small = Marker(2, _SMALL * k)
    big = Marker(1, big_m)
    y_big = reach + 0.005 + big.half_extent
    h = small.half_extent + 0.001
    return Dock(
        name="funnel",
        description=f"{pocket * 1000:.0f} mm pocket, {gd.height_m * 1000:.0f} mm walls at "
        "30 deg (printed), contacts in the pocket",
        size_m=(max(2 * reach, 2 * big.half_extent) + 0.02, reach + y_big + big.half_extent + 0.02),
        board_offset_y=(y_big + big.half_extent - reach) / 2,
        thickness_m=0.006,
        contacts=(
            Contact(1, -pocket / 2, -pocket / 2, -h, pocket / 2),
            Contact(-1, h, -pocket / 2, pocket / 2, pocket / 2),
        ),
        markers=(Marker(1, big_m, 0.0, y_big), small),
        land_yaw_deg=0.0,
        guide=gd,
    )


_DESIGNS = {
    "strips": _strip_dock,
    "strips_aligned": _aligned_dock,
    "plates": _plates_dock,
    "funnel": _funnel_dock,
}


def design(name: str, foot_span_m: float = _FOOT_SPAN, big_marker_m: float = _BIG) -> Dock:
    """Dock ``name`` built for feet on a square of side ``foot_span_m`` (centre to centre)
    with a search marker of ``big_marker_m``."""
    if name not in _DESIGNS:
        raise ValueError(f"dock {name!r}: choose from {', '.join(_DESIGNS)}")
    return _DESIGNS[name](foot_span_m / _FOOT_SPAN, big_marker_m)


DOCKS: dict[str, Dock] = {name: design(name) for name in _DESIGNS}  # for the micro


# ---- geometry alone: would these feet charge? ---------------------------------------------


def foot_polarities(dock: Dock, x: float, y: float, foot_r: float) -> set[int]:
    """Polarities a domed foot centred at (x, y) in the dock frame touches: it reaches a
    contact's edge from sqrt(2 r t) outside it (it rests on the copper's corner)."""
    t = CONTACT_THICKNESS_M
    reach = math.sqrt(max(2 * foot_r * t - t * t, 0.0))
    return {
        c.polarity
        for c in dock.contacts
        if c.x0 - reach < x < c.x1 + reach and c.y0 - reach < y < c.y1 + reach
    }


def would_charge(dock: Dock, feet_xy: np.ndarray, foot_r: float) -> bool:
    """``feet_xy``: (n, 2) foot centres in the dock frame, drone standing level."""
    sets = [foot_polarities(dock, float(fx), float(fy), foot_r) for fx, fy in feet_xy]
    if any(len(s) > 1 for s in sets):
        return False  # a foot across a gap: short
    return any(s == {1} for s in sets) and any(s == {-1} for s in sets)


def charge_probability(
    dock: Dock,
    feet_xy: np.ndarray,
    foot_r: float,
    spread_m: float = 0.024,
    wide_share: float = 0.15,
    wide_m: float = 0.065,
    yaw_sd_deg: float = 1.0,
    n: int = 20000,
    seed: int = 0,
) -> float:
    """Share of landings that charge when the drone's centre lands with a Gaussian error
    (``spread_m`` per axis, a ``wide_share`` of them ``wide_m``: the tail flown) and its
    heading is ``land_yaw_deg`` +- ``yaw_sd_deg`` mod 90 (uniform if the dock takes any).
    Pure geometry: the drone stands level where it lands, nothing slides."""
    rng = np.random.default_rng(seed)
    off = rng.normal(0.0, spread_m, (n, 2))
    wide = rng.random(n) < wide_share
    off[wide] = rng.normal(0.0, wide_m, (int(wide.sum()), 2))
    if dock.land_yaw_deg is None:
        yaw = rng.uniform(0.0, 2 * math.pi, n)
    else:
        yaw = math.radians(dock.land_yaw_deg) + np.radians(rng.normal(0.0, yaw_sd_deg, n))
    ok = 0
    for (ox, oy), a in zip(off, yaw, strict=True):
        c, s = math.cos(a), math.sin(a)
        feet = np.array([[ox + c * fx - s * fy, oy + s * fx + c * fy] for fx, fy in feet_xy])
        ok += would_charge(dock, feet, foot_r)
    return ok / n


# ---- scene ---------------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def marker_png(marker_id: int) -> bytes:
    """The printed sheet: the marker with its white margin."""
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    cell = 40
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, _MARKER_CELLS * cell)
    img = cv2.copyMakeBorder(img, *(4 * [_MARGIN_CELLS * cell]), cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
    assert ok
    return png.tobytes()


def dock_assets(dock: Dock) -> tuple[dict[str, bytes], str]:
    """Marker textures (file name -> PNG) and the <texture>/<material> XML for them."""
    files, xml = {}, []
    for m in dock.markers:
        f = f"dock_marker_{m.marker_id}.png"
        files[f] = marker_png(m.marker_id)
        xml.append(f'<texture name="dock_m{m.marker_id}" type="2d" file="{f}"/>')
        xml.append(
            f'<material name="dock_m{m.marker_id}" texture="dock_m{m.marker_id}" '
            'specular="0.05" shininess="0.1"/>'
        )
    return files, "\n    ".join(xml)


def dock_xml(dock: Dock, x: float, y: float, yaw_deg: float) -> str:
    """The dock as a static body. Its geoms have priority over the drone's, so the
    dock's friction (not the feet's) sets how the feet slide on it."""
    dock.check()
    t = dock.thickness_m
    sx, sy = dock.size_m
    g = [
        f'<geom name="dock_board" type="box" pos="0 {dock.board_offset_y:.5g} {t / 2:.5g}" '
        f'size="{sx / 2:.5g} {sy / 2:.5g} {t / 2:.5g}" rgba="{dock.board_rgba}" '
        f'friction="{dock.friction:.3g} 0.01 0.001" priority="1"/>'
    ]
    # A contact's top is CONTACT_THICKNESS_M above the board, but its box reaches 3 mm
    # down into the board: a foot that sinks into a 0.1 mm box on touchdown (MuJoCo's
    # contacts are soft: a few mm at 0.3 m/s) would pass its middle and be pushed down.
    ct, sink = CONTACT_THICKNESS_M, min(0.003, t)
    for i, c in enumerate(dock.contacts):
        g.append(
            f'<geom name="dock_c{i}" type="box" '
            f'pos="{(c.x0 + c.x1) / 2:.5g} {(c.y0 + c.y1) / 2:.5g} {t + (ct - sink) / 2:.6g}" '
            f'size="{(c.x1 - c.x0) / 2:.5g} {(c.y1 - c.y0) / 2:.5g} {(ct + sink) / 2:.6g}" '
            f'rgba="0.80 0.47 0.30 1" friction="{dock.friction:.3g} 0.01 0.001" '
            'priority="1"/>'
        )
    for m in dock.markers:
        e = m.half_extent
        g.append(
            f'<geom name="dock_marker{m.marker_id}" type="box" '
            f'pos="{m.x:.5g} {m.y:.5g} {t + 0.0001:.6g}" size="{e:.5g} {e:.5g} 0.0001" '
            f'material="dock_m{m.marker_id}" contype="0" conaffinity="0"/>'
        )
    if dock.guide is not None:
        g += _guide_geoms(dock.guide, t, dock.friction)
    body = "\n      ".join(g)
    return (
        f'<body name="{DOCK_BODY}" pos="{x:.5g} {y:.5g} 0" euler="0 0 {yaw_deg:.6g}">\n'
        f"      {body}\n    </body>"
    )


def _guide_geoms(gd: Guide, floor_z: float, friction: float) -> list[str]:
    """Four sloped plates, each rising from a pocket edge outwards."""
    a = math.radians(gd.slope_deg)
    run = gd.height_m / math.tan(a)  # horizontal reach of a wall
    half_len = gd.pocket_m / 2 + run  # walls overlap at the corners
    slant = math.hypot(run, gd.height_m) / 2
    thick = 0.0015
    out = []
    r = gd.pocket_m / 2 + run / 2
    for k, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        # A box tilted about the axis along its edge, its top face being the slope.
        if dx:
            euler = f"0 {-dx * gd.slope_deg:.6g} 0"
            size = f"{slant:.5g} {half_len:.5g} {thick:.5g}"
        else:
            euler = f"{dy * gd.slope_deg:.6g} 0 0"
            size = f"{half_len:.5g} {slant:.5g} {thick:.5g}"
        # centre of the slope's surface, then down by half the thickness along its normal
        nx, ny, nz = -dx * math.sin(a), -dy * math.sin(a), math.cos(a)
        cx = dx * r - nx * thick
        cy = dy * r - ny * thick
        cz = floor_z + gd.height_m / 2 - nz * thick
        out.append(
            f'<geom name="dock_guide{k}" type="box" pos="{cx:.5g} {cy:.5g} {cz:.5g}" '
            f'size="{size}" euler="{euler}" rgba="0.92 0.92 0.95 1" '
            f'friction="{friction:.3g} 0.01 0.001" priority="1"/>'
        )
    return out


# ---- did it charge? ---------------------------------------------------------------------------


@dataclass
class DockResult:
    charging: bool
    reason: str
    feet_plus: int
    feet_minus: int
    shorted: bool
    tilt_deg: float
    prop_strike: bool
    foot_forces_n: list[float] = field(default_factory=list)
    offset_m: float = 0.0  # body centre from the landing point, horizontally
    yaw_error_deg: float | None = None  # from land_yaw_deg (mod 90 deg: the feet are square)
    touching: list[set[int]] = field(default_factory=list)  # per foot: MuJoCo's contacts only


class DockMonitor:
    """Watches one drone over one dock in a running ``DroneSim``."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dock: Dock,
        foot_travel_m: float = FOOT_TRAVEL_M,
    ) -> None:
        self.m, self.d, self.dock = model, data, dock
        self.foot_travel_m = foot_travel_m
        name = functools.partial(mujoco.mj_name2id, model, mujoco.mjtObj.mjOBJ_GEOM)
        self.legs = [name(f"leg{i}") for i in range(4)]
        self.props = [g for g in (name(f"prop{i}") for i in range(8)) if g >= 0]
        self.guides = [g for g in (name(f"dock_guide{k}") for k in range(4)) if g >= 0]
        self.dock_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, DOCK_BODY)
        self.copper = {name(f"dock_c{i}"): c.polarity for i, c in enumerate(dock.contacts)}
        if -1 in self.copper:
            raise ValueError("the scene has no contact geoms for this dock (dock_xml)")
        self.prop_strike = False
        self._fromto = np.zeros(6)

    def watch(self) -> None:
        """Call every step (cheap; does nothing without guide walls)."""
        if self.prop_strike or not self.guides:
            return
        for p in self.props:
            for g in self.guides:
                if mujoco.mj_geomDistance(self.m, self.d, p, g, 0.002, self._fromto) < 0.0:
                    self.prop_strike = True
                    return

    def _foot(self, leg: int, dock_rot: np.ndarray, dock_pos: np.ndarray):
        """A leg's lowest point in the dock frame (x, y, z) and its tip radius."""
        r, half = float(self.m.geom_size[leg][0]), float(self.m.geom_size[leg][1])
        axis = self.d.geom_xmat[leg].reshape(3, 3)[:, 2]
        ends = (self.d.geom_xpos[leg] + axis * half, self.d.geom_xpos[leg] - axis * half)
        tip = min(ends, key=lambda e: e[2])
        x, y, z = dock_rot.T @ (tip - dock_pos)
        return float(x), float(y), float(z) - r, r

    def result(self, drone_body: int) -> DockResult:
        m, d = self.m, self.d
        forces = dict.fromkeys(self.legs, 0.0)
        touching: dict[int, set[int]] = {leg: set() for leg in self.legs}  # MuJoCo's
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            pair = (int(c.geom1), int(c.geom2))
            for leg, other in (pair, pair[::-1]):
                if leg in forces:
                    mujoco.mj_contactForce(m, d, i, f6)
                    forces[leg] += abs(float(f6[0]))
                    if other in self.copper:
                        touching[leg].add(self.copper[other])
        touches = {leg: set(s) for leg, s in touching.items()}
        # Which copper each foot reaches: over it (or on its edge) and down to it within
        # the foot's spring travel. A rigid four-legged frame rocks on two feet over a
        # 0.1 mm step; sprung feet (or a frame that flexes) all touch.
        dock_rot = d.xmat[self.dock_body].reshape(3, 3)
        dock_pos = d.xpos[self.dock_body]
        for leg in self.legs:
            x, y, z, r = self._foot(leg, dock_rot, dock_pos)
            if z - self.dock.top_z <= self.foot_travel_m + 2e-5:  # 20 um: contact softness
                touches[leg] |= foot_polarities(self.dock, x, y, r)
        plus = sum(1 for s in touches.values() if s == {1})
        minus = sum(1 for s in touches.values() if s == {-1})
        shorted = any(len(s) > 1 for s in touches.values())
        rot = d.xmat[drone_body].reshape(3, 3)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rot[2, 2])))))
        rel = dock_rot.T @ (d.xpos[drone_body] - d.xpos[self.dock_body])
        offset = float(math.hypot(rel[0], rel[1]))
        yaw_err = None
        if self.dock.land_yaw_deg is not None:
            fwd = dock_rot.T @ rot[:, 0]
            yaw = math.degrees(math.atan2(fwd[1], fwd[0])) - self.dock.land_yaw_deg
            yaw_err = (yaw + 45.0) % 90.0 - 45.0

        if self.prop_strike:
            ok, why = False, "a prop hit a guide wall"
        elif tilt > 10.0:
            ok, why = False, f"not level ({tilt:.0f} deg)"
        elif shorted:
            ok, why = False, "a foot bridges + and - (short)"
        elif plus and minus:
            ok, why = True, f"feet on +: {plus}, on -: {minus}"
        elif plus or minus:
            ok, why = False, "feet on one polarity only"
        else:
            ok, why = False, "no foot on a contact"
        return DockResult(
            charging=ok,
            reason=why,
            feet_plus=plus,
            feet_minus=minus,
            shorted=shorted,
            tilt_deg=tilt,
            prop_strike=self.prop_strike,
            foot_forces_n=[forces[leg] for leg in self.legs],
            offset_m=offset,
            yaw_error_deg=yaw_err,
            touching=[touching[leg] for leg in self.legs],
        )
