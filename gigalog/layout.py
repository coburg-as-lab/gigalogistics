"""Custom map layouts in YAML: parse and validate, export procedural maps, check and render.

A layout file describes one fixed map (zones, walls, obstacles, overhead obstacles, racks, trailers, block
stacks, floor stations) plus how the fleet is spawned on it (``fleet``, ``spawn_zones``, ``spawn_points``,
``person_goals``). The format is documented in docs/LAYOUTS.md; examples are in ``layouts/``.

    lay = load_layout("layouts/minimal.yaml")       # parse + validate -> Layout (numeric buffer for C)
    cfg = SimConfig(layout="layouts/minimal.yaml")  # every map of the batch uses it
    cfg = SimConfig(layout=["layouts/demo_hall.yaml", "procedural:site"])  # maps assigned round-robin

The parsed layout is a flat float32 buffer (format in csrc/core/layout.h) handed to the C core with
``sim_set_layout``. The C core builds the map from it at every reset of that map, with the same
rasterisation, routing grids and station checks as procedural maps; spawns, orders and people still come
from the map's own random stream, so a fixed layout gives different episodes.

Command line (``gigalog layout ...``):

    gigalog layout export --family hall --seed 900000 -o my_hall.yaml   # procedural map -> YAML
    gigalog layout check layouts/demo_hall.yaml                         # validate + summary
    gigalog layout render layouts/demo_hall.yaml -o hall.png            # top-down picture
"""

from __future__ import annotations

import argparse
import difflib
import functools
import itertools
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT_DIR = os.path.join(ROOT, "layouts")
"""Folder of the example layouts. Relative layout paths not found in the working folder are tried from ROOT."""

# ---------------------------------------------------------------------- C buffer format (csrc/core/layout.h)
LAY_HDR = 16
LAY_VERSION = 1
LAY_PROC = -1
_WIDTH = {"zones": 5, "rects": 7, "racks": 12, "stations": 6, "spawn_zones": 5, "spawn_points": 4, "goals": 4}
_SECTIONS = list(_WIDTH)
ANY_HEADING = 99.0
"""Spawn point heading stored for "random heading" (anything above 50 in C)."""
PROCEDURAL_PREFIX = "procedural:"

# C limits (csrc/core/types.h, csrc/core/layout.h)
MAX_W, MAX_H = 96.0, 64.0
LIMITS = {"zones": 32, "rects": 160, "racks": 64, "stations": 160, "spawn_zones": 64, "spawn_points": 64, "goals": 64}
_LIMIT_NAMES = {
    "zones": "MAX_ZONES",
    "rects": "MAX_RECTS",
    "racks": "MAX_RACKS",
    "stations": "MAX_ST",
    "spawn_zones": "LAY_MAX_SP",
    "spawn_points": "LAY_MAX_SP",
    "goals": "LAY_MAX_SP",
}
MAX_LEVELS = 6
MAX_AGENTS = 64

FAMILIES = {"hall": 0, "yard": 1, "site": 2}
FAM_NAMES = ["hall", "yard", "site"]
ZONE_KINDS = {"indoor": 0, "outdoor": 1, "walkway": 2, "apron": 3}
ZONE_ALIASES = {"walk": "walkway", "dock": "apron"}
ZONE_NAMES = ["indoor", "outdoor", "walkway", "apron"]
# rect kinds (R_* in csrc/core/types.h)
R_RACK, R_WALL, R_TRAILER, R_STACK, R_BUILDING, R_FENCE, R_OVERHEAD, R_MEZZ, R_COLUMN = range(9)
OBSTACLE_KINDS = {
    "building": R_BUILDING,
    "container": R_BUILDING,
    "conveyor": R_BUILDING,
    "column": R_COLUMN,
    "pole": R_COLUMN,
    "wall": R_WALL,
    "fence": R_FENCE,
    "rack": R_RACK,
    "trailer": R_TRAILER,
    "stack": R_STACK,
}
OBSTACLE_EXPORT_NAMES = {
    R_RACK: "rack",
    R_WALL: "wall",
    R_TRAILER: "trailer",
    R_STACK: "stack",
    R_BUILDING: "building",
    R_FENCE: "fence",
    R_COLUMN: "column",
}
OVERHEAD_KINDS = {
    "overhead": R_OVERHEAD,
    "duct": R_OVERHEAD,
    "pipe_bridge": R_OVERHEAD,
    "lintel": R_OVERHEAD,
    "canopy": R_OVERHEAD,
    "mezzanine": R_MEZZ,
}
# station / storage kinds (ST_* in csrc/core/types.h)
ST_RACK, ST_FLOOR, ST_TRAILER, ST_BLOCK = range(4)
STORAGE_SECTIONS = {"racks": ST_RACK, "trailers": ST_TRAILER, "block_stacks": ST_BLOCK}
STORAGE_RECT = {ST_RACK: R_RACK, ST_TRAILER: R_TRAILER, ST_BLOCK: R_STACK}
BLOCK_LEV_H = np.float32(1.25)
RACK_TOP_ABOVE_LEVEL = np.float32(1.4)  # rack structure top = highest level + 1.4 m (as rack_row)
# agent types and spawn masks (1 << AMR / FORK / PED)
AGENT_TYPES = {"amr": 0, "forklift": 1, "person": 2}
TYPE_ALIASES = {"fork": "forklift", "forklifts": "forklift", "amrs": "amr", "ped": "person", "people": "person"}
DEFAULT_FLEET = {"amr": 8, "forklift": 5, "person": 4}

PI_F = np.float32(3.14159265)  # PI_F of the C core, so named headings are bit-identical to procedural ones
_HALF_PI = np.float32(PI_F / np.float32(2))
HEADINGS = {"right": np.float32(0.0), "down": _HALF_PI, "left": PI_F, "up": -_HALF_PI}
"""Named headings (rad): +x is right, +y is down (as the viewer draws the map)."""
FACES = ("top", "bottom", "left", "right")
FACE_HEADING = {"top": HEADINGS["down"], "bottom": HEADINGS["up"], "left": HEADINGS["right"], "right": HEADINGS["left"]}
"""Side of a storage object the forklift works from -> heading of the forklift engaging it."""

SECTION_KEYS = (
    "zones",
    "walls",
    "obstacles",
    "overhead",
    "racks",
    "trailers",
    "block_stacks",
    "stations",
    "spawn_zones",
    "spawn_points",
    "person_goals",
)
TOP_KEYS = ("name", "description", "family", "size", "fleet", "areas", *SECTION_KEYS)
AREA_KEYS = ("name", "description", *SECTION_KEYS)


class LayoutError(ValueError):
    """A layout file or dict is invalid; the message names the file, the element and the problem."""


@dataclass
class Layout:
    """A parsed, validated layout.

    Attributes:
        name: Layout name (``name:`` or the file name without extension).
        family: ``hall`` / ``yard`` / ``site``.
        width: Map width in m.
        height: Map height in m.
        fleet: ``{"amr", "forklift", "person"}`` counts, or None if the file has no ``fleet`` section.
        buffer: The float32 buffer for ``sim_set_layout`` (csrc/core/layout.h).
        source: Path of the file, if loaded from one.
        warnings: Soft problems found while parsing (the layout still loads).
    """

    name: str
    family: str
    width: float
    height: float
    fleet: dict[str, int] | None
    buffer: np.ndarray
    source: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def family_id(self) -> int:
        """C family id (0 hall, 1 yard, 2 site)."""
        return FAMILIES[self.family]

    def counts(self) -> dict[str, int]:
        """Number of zones, rects, racks (storage objects), stations, spawn zones, spawn points and goal zones."""
        return {k: int(self.buffer[4 + i]) for i, k in enumerate(_SECTIONS)}

    def decode(self) -> dict[str, Any]:
        """The buffer as lists of rows (see :func:`decode_buffer`)."""
        return decode_buffer(self.buffer)

    def summary(self) -> str:
        """Multi-line human-readable summary (``gigalog layout check``)."""
        c = self.counts()
        d = self.decode()
        kinds = [int(r[4]) for r in d["racks"]]
        st_kinds = [int(s[2]) for s in d["stations"]]
        lines = [
            f"layout {self.name!r} ({self.source or 'dict'})",
            f"  family {self.family}, size {_fmt(self.width)} x {_fmt(self.height)} m",
            f"  fleet  {self.fleet if self.fleet is not None else 'not set (taken from the config)'}",
            f"  zones {c['zones']}, boxes {c['rects']} (limit {LIMITS['rects']}), storage objects {c['racks']} "
            f"(racks {kinds.count(ST_RACK)}, trailers {kinds.count(ST_TRAILER)}, block stacks {kinds.count(ST_BLOCK)})",
            f"  stations {c['stations']} (limit {LIMITS['stations']}): rack slots {st_kinds.count(ST_RACK)}, floor "
            f"{st_kinds.count(ST_FLOOR)}, trailer beds {st_kinds.count(ST_TRAILER)}, block stacks "
            f"{st_kinds.count(ST_BLOCK)}",
            f"  spawn zones {c['spawn_zones']}, spawn points {c['spawn_points']}, people goal zones {c['goals']}",
        ]
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def procedural_buffer(family: str) -> np.ndarray:
    """Buffer that pins a map to procedural maps of one family (entry ``procedural:<family>``)."""
    b = np.zeros(LAY_HDR, np.float32)
    b[0], b[1] = LAY_PROC, FAMILIES[family]
    return b


# ---------------------------------------------------------------------- decoding the C buffer
def decode_buffer(buf: np.ndarray) -> dict[str, Any]:
    """Split a layout buffer into its header and per-section rows (lists of float lists).

    Returns:
        ``{"version", "family", "width", "height", "zones", "rects", "racks", "stations", "spawn_zones",
        "spawn_points", "goals"}``; racks rows are ``x0 y0 x1 y1 kind nlev lev[6]``.
    """
    b = np.asarray(buf, np.float32)
    out: dict[str, Any] = {
        "version": int(b[0]),
        "family": FAM_NAMES[int(b[1])],
        "width": float(b[2]),
        "height": float(b[3]),
    }
    k = LAY_HDR
    for i, sec in enumerate(_SECTIONS):
        n, w = int(b[4 + i]), _WIDTH[sec]
        out[sec] = [b[k + j * w : k + (j + 1) * w].tolist() for j in range(n)]
        k += n * w
    return out


def encode_buffer(
    family: str, width: float, height: float, rows: Mapping[str, Sequence[Sequence[float]]]
) -> np.ndarray:
    """Inverse of :func:`decode_buffer` (missing sections are empty)."""
    parts = [np.zeros(LAY_HDR, np.float32)]
    hdr = parts[0]
    hdr[0], hdr[1], hdr[2], hdr[3] = LAY_VERSION, FAMILIES[family], width, height
    for i, sec in enumerate(_SECTIONS):
        r = rows.get(sec, [])
        hdr[4 + i] = len(r)
        if r:
            a = np.asarray(r, np.float32).reshape(len(r), _WIDTH[sec])
            parts.append(a.ravel())
    return np.concatenate(parts).astype(np.float32)


# ---------------------------------------------------------------------- parsing helpers
def _fmt(v: float) -> str:
    """Shortest decimal that reads back (via float64) as the same float32."""
    f = np.float32(v)
    if f == 0:
        return "0"
    s = np.format_float_positional(f, unique=True, trim="-")
    if np.float32(float(s)) != f:
        s = repr(float(f))
    return s


class _Ctx:
    """Error-message context: the file and the path of the element being parsed."""

    def __init__(self, source: str) -> None:
        self.source = source

    def err(self, where: str, msg: str) -> LayoutError:
        return LayoutError(f"{self.source}: {where}: {msg}" if where else f"{self.source}: {msg}")


def _check_keys(ctx: _Ctx, where: str, d: Any, allowed: Sequence[str], required: Sequence[str] = ()) -> None:
    if not isinstance(d, Mapping):
        raise ctx.err(where, f"expected a mapping ({{key: value}}), got {type(d).__name__}")
    for k in d:
        if k not in allowed:
            hint = difflib.get_close_matches(str(k), allowed, n=1)
            raise ctx.err(
                where,
                f"unknown key {k!r}"
                + (f" (did you mean {hint[0]!r}?)" if hint else "")
                + f"; allowed: {', '.join(allowed)}",
            )
    for k in required:
        if k not in d:
            raise ctx.err(where, f"missing key {k!r}")


def _num(ctx: _Ctx, where: str, v: Any, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ctx.err(where, f"expected a number, got {v!r}")
    x = float(v)
    if lo is not None and x < lo:
        raise ctx.err(where, f"{_fmt(x)} is below the minimum {_fmt(lo)}")
    if hi is not None and x > hi:
        raise ctx.err(where, f"{_fmt(x)} is above the maximum {_fmt(hi)}")
    return x


def _int(ctx: _Ctx, where: str, v: Any, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ctx.err(where, f"expected an integer, got {v!r}")
    if not lo <= v <= hi:
        raise ctx.err(where, f"{v} is outside {lo}..{hi}")
    return int(v)


def _pair(ctx: _Ctx, where: str, v: Any) -> tuple[float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ctx.err(where, f"expected [x, y], got {v!r}")
    return _num(ctx, where, v[0]), _num(ctx, where, v[1])


def _name(ctx: _Ctx, where: str, v: Any, table: Mapping[str, Any], aliases: Mapping[str, str] | None = None) -> str:
    s = str(v).strip().lower()
    s = (aliases or {}).get(s, s)
    if s not in table:
        raise ctx.err(where, f"unknown value {v!r}; expected one of {', '.join(table)}")
    return s


def _heading(ctx: _Ctx, where: str, v: Any) -> np.float32:
    """A named heading (right, down, left, up) or a number in degrees."""
    if isinstance(v, str):
        return HEADINGS[_name(ctx, where, v, HEADINGS)]
    deg = _num(ctx, where, v, -360.0, 360.0)
    return np.float32(math.radians(deg))


class _Builder:
    """Collects the rows of every buffer section while the YAML elements are parsed (in document order)."""

    def __init__(self, ctx: _Ctx, width: float, height: float) -> None:
        self.ctx, self.W, self.H = ctx, width, height
        self.rows: dict[str, list[list[float]]] = {k: [] for k in _SECTIONS}
        self.storage: list[tuple[str, tuple[float, float, float, float]]] = []  # (label, box) for overlap checks
        self.floor_st: list[tuple[str, float, float]] = []
        self.warnings: list[str] = []

    # -------------------------------------------------------------- geometry
    def rect(self, where: str, d: Mapping[str, Any]) -> tuple[float, float, float, float]:
        """``rect: [x0, y0, x1, y1]`` or ``at: [x0, y0]`` + ``size: [w, h]``; checked against the map bounds."""
        ctx = self.ctx
        if "rect" in d:
            if "at" in d or "size" in d:
                raise ctx.err(where, "give either rect or at + size, not both")
            r = d["rect"]
            if not isinstance(r, (list, tuple)) or len(r) != 4:
                raise ctx.err(f"{where}.rect", f"expected [x0, y0, x1, y1], got {r!r}")
            x0, y0, x1, y1 = (_num(ctx, f"{where}.rect", v) for v in r)
        elif "at" in d and "size" in d:
            x0, y0 = _pair(ctx, f"{where}.at", d["at"])
            w, h = _pair(ctx, f"{where}.size", d["size"])
            x1, y1 = x0 + w, y0 + h
        else:
            raise ctx.err(where, "needs rect: [x0, y0, x1, y1] (or at: [x0, y0] with size: [w, h])")
        if not (x1 > x0 and y1 > y0):
            raise ctx.err(
                where, f"empty rectangle [{_fmt(x0)}, {_fmt(y0)}, {_fmt(x1)}, {_fmt(y1)}] (need x0 < x1, y0 < y1)"
            )
        self.inside(where, x0, y0, x1, y1)
        return x0, y0, x1, y1

    def inside(self, where: str, x0: float, y0: float, x1: float, y1: float) -> None:
        eps = 1e-3
        if x0 < -eps or y0 < -eps or x1 > self.W + eps or y1 > self.H + eps:
            raise self.ctx.err(
                where,
                f"[{_fmt(x0)}, {_fmt(y0)}, {_fmt(x1)}, {_fmt(y1)}] lies outside the map (size {_fmt(self.W)} x "
                f"{_fmt(self.H)} m)",
            )

    def point(self, where: str, v: Any) -> tuple[float, float]:
        x, y = _pair(self.ctx, where, v)
        self.inside(where, x, y, x, y)
        return x, y

    # -------------------------------------------------------------- rows
    def add(self, sec: str, row: Sequence[float], where: str) -> None:
        rows = self.rows[sec]
        if len(rows) >= LIMITS[sec]:
            what = {"rects": "boxes (walls, obstacles, overhead, storage)", "racks": "storage objects"}.get(sec, sec)
            raise self.ctx.err(
                where,
                f"too many {what}: the C core holds at most {LIMITS[sec]} per map ({_LIMIT_NAMES[sec]} in "
                "csrc/core/types.h or layout.h)",
            )
        rows.append([float(np.float32(v)) for v in row])

    def add_station(self, where: str, x: float, y: float, kind: int, z: float, face: float, rack: int) -> None:
        self.inside(where, x, y, x, y)
        self.add("stations", [x, y, kind, z, face, rack], where)


# ---------------------------------------------------------------------- element sections
def _zones(b: _Builder, where: str, items: Any) -> None:
    for i, d in enumerate(_list(b.ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(b.ctx, w, d, ("type", "rect", "at", "size", "name"), ("type",))
        kind = ZONE_KINDS[_name(b.ctx, f"{w}.type", d["type"], ZONE_KINDS, ZONE_ALIASES)]
        x0, y0, x1, y1 = b.rect(w, d)
        b.add("zones", [x0, y0, x1, y1, kind], w)


def _walls(b: _Builder, where: str, items: Any) -> None:
    ctx = b.ctx
    for i, d in enumerate(_list(ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(ctx, w, d, ("from", "to", "thickness", "height", "kind", "gates", "name"), ("from", "to"))
        kind_name = _name(ctx, f"{w}.kind", d.get("kind", "wall"), {"wall": 0, "fence": 0})
        kind = R_WALL if kind_name == "wall" else R_FENCE
        th = _num(ctx, f"{w}.thickness", d.get("thickness", 0.3 if kind == R_WALL else 0.15), 0.05, 5.0)
        hgt = _num(ctx, f"{w}.height", d.get("height", 8.0 if kind == R_WALL else 2.0), 0.1, 25.0)
        (ax, ay), (bx, by) = _pair(ctx, f"{w}.from", d["from"]), _pair(ctx, f"{w}.to", d["to"])
        if ay == by and ax != bx:
            horiz, lo, hi, c = True, min(ax, bx), max(ax, bx), ay
        elif ax == bx and ay != by:
            horiz, lo, hi, c = False, min(ay, by), max(ay, by), ax
        else:
            raise ctx.err(w, "a wall runs along x (same y) or along y (same x) and has a length > 0")
        b.inside(w, *((lo, c, hi, c + th) if horiz else (c, lo, c + th, hi)))
        gates = []
        for j, g in enumerate(_list(ctx, f"{w}.gates", d.get("gates", []))):
            gw = f"{w}.gates[{j}]"
            _check_keys(ctx, gw, g, ("at", "width", "lintel", "name"), ("at", "width"))
            at = _num(ctx, f"{gw}.at", g["at"])
            width = _num(ctx, f"{gw}.width", g["width"], 0.5, hi - lo)
            lintel = g.get("lintel")
            lz = None if lintel is None else _num(ctx, f"{gw}.lintel", lintel, 0.1, hgt)
            if lz is not None and lz >= hgt:
                raise ctx.err(
                    f"{gw}.lintel", f"the lintel bottom {_fmt(lz)} m must be below the wall height {_fmt(hgt)}"
                )
            if at - width / 2 < lo - 1e-6 or at + width / 2 > hi + 1e-6:
                raise ctx.err(
                    gw,
                    f"gate {_fmt(at - width / 2)}..{_fmt(at + width / 2)} does not fit on the wall "
                    f"{_fmt(lo)}..{_fmt(hi)}",
                )
            gates.append((at, width, lz, gw))
        gates.sort(key=lambda t: t[0])
        cur = lo
        for k in range(len(gates) + 1):  # wall segment before gate k (the last one runs to the wall's end)
            end = gates[k][0] - gates[k][1] / 2 if k < len(gates) else hi
            if end < cur - 1e-6:
                raise ctx.err(gates[k][3], "gates overlap")
            if end > cur:
                box = (cur, c, end, c + th) if horiz else (c, cur, c + th, end)
                b.add("rects", [*box, kind, 0.0, hgt], w)
            if k < len(gates):
                at, width, lz, gw = gates[k]
                g0, g1 = at - width / 2, at + width / 2
                if lz is not None:
                    box = (g0, c, g1, c + th) if horiz else (c, g0, c + th, g1)
                    b.add("rects", [*box, R_OVERHEAD, lz, hgt], gw)
                cur = g1


def _obstacles(b: _Builder, where: str, items: Any) -> None:
    ctx = b.ctx
    for i, d in enumerate(_list(ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(ctx, w, d, ("rect", "at", "size", "height", "kind", "name"), ("height",))
        kind = OBSTACLE_KINDS[_name(ctx, f"{w}.kind", d.get("kind", "building"), OBSTACLE_KINDS)]
        h = _num(ctx, f"{w}.height", d["height"], 0.05, 25.0)
        b.add("rects", [*b.rect(w, d), kind, 0.0, h], w)


def _overhead(b: _Builder, where: str, items: Any) -> None:
    ctx = b.ctx
    for i, d in enumerate(_list(ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(ctx, w, d, ("rect", "at", "size", "bottom", "top", "kind", "name"), ("bottom",))
        kind = OVERHEAD_KINDS[_name(ctx, f"{w}.kind", d.get("kind", "overhead"), OVERHEAD_KINDS)]
        zb = _num(ctx, f"{w}.bottom", d["bottom"], 0.1, 25.0)
        zt = _num(ctx, f"{w}.top", d.get("top", zb + 0.4), 0.1, 25.0)
        if zt <= zb:
            raise ctx.err(f"{w}.top", f"top {_fmt(zt)} m must be above bottom {_fmt(zb)} m")
        b.add("rects", [*b.rect(w, d), kind, zb, zt], w)


def _levels(ctx: _Ctx, where: str, v: Any) -> list[float]:
    if not isinstance(v, (list, tuple)) or not 1 <= len(v) <= MAX_LEVELS:
        raise ctx.err(where, f"expected a list of 1..{MAX_LEVELS} level heights in m (C limit), got {v!r}")
    lev = [_num(ctx, where, x, 0.0, 12.0) for x in v]
    if any(b <= a for a, b in itertools.pairwise(lev)):
        raise ctx.err(where, f"level heights must increase, got {lev}")
    return lev


def _slot_pos(box: tuple[float, float, float, float], face: str, inset: float) -> tuple[float, float]:
    """Load centre on side ``face`` of a box, ``inset`` m inside it, centred along that side."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return {
        "top": (cx, y0 + inset),
        "bottom": (cx, y1 - inset),
        "left": (x0 + inset, cy),
        "right": (x1 - inset, cy),
    }[face]


def _explicit_slots(
    b: _Builder,
    w: str,
    d: Mapping[str, Any],
    box: tuple[float, float, float, float],
    kind: int,
    lev: list[float],
    ri: int,
) -> None:
    ctx = b.ctx
    for j, s in enumerate(_list(ctx, f"{w}.slots", d["slots"])):
        sw = f"{w}.slots[{j}]"
        _check_keys(ctx, sw, s, ("at", "face", "level", "name"), ("face",))
        face = _name(ctx, f"{sw}.face", s["face"], FACE_HEADING)
        li = len(lev) - 1 if kind == ST_BLOCK else 0
        if "level" in s:
            li = _int(ctx, f"{sw}.level", s["level"], 0, len(lev) - 1)
        inset = 0.65 if kind == ST_TRAILER else 0.6
        x, y = b.point(f"{sw}.at", s["at"]) if "at" in s else _slot_pos(box, face, inset)
        if not (box[0] - 1e-3 <= x <= box[2] + 1e-3 and box[1] - 1e-3 <= y <= box[3] + 1e-3):
            raise ctx.err(
                f"{sw}.at", f"slot ({_fmt(x)}, {_fmt(y)}) lies outside its storage object {list(map(_fmt, box))}"
            )
        b.add_station(sw, x, y, kind, lev[li], float(FACE_HEADING[face]), ri)


def _storage_common(
    b: _Builder, w: str, d: Mapping[str, Any], kind: int, lev: list[float], top: float
) -> tuple[tuple[float, float, float, float], int]:
    box = b.rect(w, d)
    for label, o in b.storage:
        if box[0] < o[2] - 1e-6 and o[0] < box[2] - 1e-6 and box[1] < o[3] - 1e-6 and o[1] < box[3] - 1e-6:
            raise b.ctx.err(w, f"overlaps {label}: storage objects must not overlap (each grid cell belongs to one)")
    b.storage.append((w, box))
    ri = len(b.rows["racks"])
    b.add("racks", [*box, kind, len(lev), *lev, *[0.0] * (MAX_LEVELS - len(lev))], w)
    if d.get("solid", True):
        b.add("rects", [*box, STORAGE_RECT[kind], 0.0, top], w)
    return box, ri


def _racks(b: _Builder, where: str, items: Any) -> None:
    ctx = b.ctx
    keys = ("rect", "at", "size", "levels", "faces", "bay", "level", "slots", "height", "solid", "name")
    for i, d in enumerate(_list(ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(ctx, w, d, keys, ("levels",))
        lev = _levels(ctx, f"{w}.levels", d["levels"])
        top = float(np.float32(lev[-1]) + RACK_TOP_ABOVE_LEVEL)
        if "height" in d:
            top = _num(ctx, f"{w}.height", d["height"], lev[-1], 25.0)
        if "slots" in d and ("faces" in d or "level" in d or "bay" in d):
            raise ctx.err(w, "give either slots (explicit) or faces / bay / level (generated), not both")
        box, ri = _storage_common(b, w, d, ST_RACK, lev, top)
        if "slots" in d:
            _explicit_slots(b, w, d, box, ST_RACK, lev, ri)
            continue
        faces = [
            _name(ctx, f"{w}.faces", f, FACE_HEADING)
            for f in _list(ctx, f"{w}.faces", d.get("faces", ["top", "bottom"]))
        ]
        if len(set(faces)) != len(faces):
            raise ctx.err(f"{w}.faces", "a face is listed twice")
        along_x = {"top", "bottom"} >= set(faces)
        if not (along_x or {"left", "right"} >= set(faces)):
            raise ctx.err(
                f"{w}.faces", "use top/bottom (rack runs along x) or left/right (rack runs along y), not both"
            )
        x0, y0, x1, y1 = box
        length, depth = (x1 - x0, y1 - y0) if along_x else (y1 - y0, x1 - x0)
        if depth < 2.0 and len(faces) > 1:
            raise ctx.err(
                f"{w}.faces",
                f"a single-deep rack (depth {_fmt(depth)} m < 2 m) has one pallet position per bay: list one face "
                "(or make it back-to-back, depth >= 2 m)",
            )
        bay = _num(ctx, f"{w}.bay", d.get("bay", 2.7), 1.0, 20.0)
        nb = int(length / bay)
        if nb < 1:
            b.warnings.append(f"{w}: shorter than one bay ({_fmt(length)} m < {_fmt(bay)} m), no slots")
            continue
        lvl = d.get("level", "cycle")
        bw = length / nb
        for k in range(nb):
            c = (x0 if along_x else y0) + (k + 0.5) * bw
            for face in faces:
                if lvl == "cycle":
                    li = k % len(lev)
                elif lvl == "top":
                    li = len(lev) - 1
                elif lvl == "bottom":
                    li = 0
                else:
                    li = _int(ctx, f"{w}.level", lvl, 0, len(lev) - 1)
                px, py = _slot_pos(box, face, 0.6)
                x, y = (c, py) if along_x else (px, c)
                b.add_station(w, x, y, ST_RACK, lev[li], float(FACE_HEADING[face]), ri)


def _trailers(b: _Builder, where: str, items: Any) -> None:
    ctx = b.ctx
    keys = ("rect", "at", "size", "door", "face", "length", "width", "bed", "height", "slots", "solid", "name")
    for i, d in enumerate(_list(ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(ctx, w, d, keys)
        bed = _num(ctx, f"{w}.bed", d.get("bed", 1.2), 0.0, 3.0)
        top = _num(ctx, f"{w}.height", d.get("height", 4.0), bed, 25.0)
        face = _name(ctx, f"{w}.face", d.get("face", "bottom"), FACE_HEADING)
        if "door" in d:
            if any(k in d for k in ("rect", "at", "size")):
                raise ctx.err(w, "give either door (+ face, length, width) or rect, not both")
            dx, dy = _pair(ctx, f"{w}.door", d["door"])
            ln = _num(ctx, f"{w}.length", d.get("length", 12.0), 2.0, 20.0)
            wd = _num(ctx, f"{w}.width", d.get("width", 2.5), 1.0, 4.0)
            box = {
                "bottom": (dx - wd / 2, dy - ln, dx + wd / 2, dy),
                "top": (dx - wd / 2, dy, dx + wd / 2, dy + ln),
                "right": (dx - ln, dy - wd / 2, dx, dy + wd / 2),
                "left": (dx, dy - wd / 2, dx + ln, dy + wd / 2),
            }[face]
            d = {**d, "rect": list(box)}
            d.pop("door")
        elif "length" in d or "width" in d:
            raise ctx.err(w, "length / width go with door: [x, y]; with rect the box gives the size")
        box, ri = _storage_common(b, w, d, ST_TRAILER, [bed], top)
        if "slots" in d:
            _explicit_slots(b, w, d, box, ST_TRAILER, [bed], ri)
        else:
            x, y = _slot_pos(box, face, 0.65)
            b.add_station(w, x, y, ST_TRAILER, bed, float(FACE_HEADING[face]), ri)


def _block_stacks(b: _Builder, where: str, items: Any) -> None:
    ctx = b.ctx
    keys = ("rect", "at", "size", "layers", "face", "height", "slots", "solid", "name")
    for i, d in enumerate(_list(ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(ctx, w, d, keys)
        nl = _int(ctx, f"{w}.layers", d.get("layers", 2), 1, MAX_LEVELS)
        lev = [float(np.float32(k) * BLOCK_LEV_H) for k in range(nl)]
        top = float(np.float32(nl) * BLOCK_LEV_H)
        if "height" in d:
            top = _num(ctx, f"{w}.height", d["height"], 0.05, 25.0)
        box, ri = _storage_common(b, w, d, ST_BLOCK, lev, top)
        if "slots" in d:
            if "face" in d:
                raise ctx.err(w, "give either slots or face, not both")
            _explicit_slots(b, w, d, box, ST_BLOCK, lev, ri)
        else:
            face = _name(ctx, f"{w}.face", d.get("face", "bottom"), FACE_HEADING)
            x, y = _slot_pos(box, face, 0.6)
            b.add_station(w, x, y, ST_BLOCK, lev[-1], float(FACE_HEADING[face]), ri)


def _stations(b: _Builder, where: str, items: Any) -> None:
    ctx = b.ctx
    for i, d in enumerate(_list(ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(ctx, w, d, ("at", "heading", "z", "name"), ("at", "heading"))
        x, y = b.point(f"{w}.at", d["at"])
        z = _num(ctx, f"{w}.z", d.get("z", 0.0), 0.0, 6.0)
        b.floor_st.append((w, x, y))
        b.add_station(w, x, y, ST_FLOOR, z, float(_heading(ctx, f"{w}.heading", d["heading"])), -1)


def _types(ctx: _Ctx, where: str, v: Any) -> int:
    mask = 0
    for t in _list(ctx, where, v):
        mask |= 1 << AGENT_TYPES[_name(ctx, where, t, AGENT_TYPES, TYPE_ALIASES)]
    if not mask:
        raise ctx.err(where, "lists no agent type")
    return mask


def _spawn_zones(b: _Builder, where: str, items: Any) -> None:
    for i, d in enumerate(_list(b.ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(b.ctx, w, d, ("rect", "at", "size", "types", "name"))
        mask = _types(b.ctx, f"{w}.types", d.get("types", ["amr", "forklift"]))
        b.add("spawn_zones", [*b.rect(w, d), mask], w)


def _spawn_points(b: _Builder, where: str, items: Any) -> None:
    for i, d in enumerate(_list(b.ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(b.ctx, w, d, ("at", "heading", "types", "name"), ("at",))
        x, y = b.point(f"{w}.at", d["at"])
        h = ANY_HEADING if d.get("heading", "any") == "any" else float(_heading(b.ctx, f"{w}.heading", d["heading"]))
        mask = _types(b.ctx, f"{w}.types", d.get("types", ["amr", "forklift"]))
        b.add("spawn_points", [x, y, h, mask], w)


def _person_goals(b: _Builder, where: str, items: Any) -> None:
    for i, d in enumerate(_list(b.ctx, where, items)):
        w = f"{where}[{i}]"
        _check_keys(b.ctx, w, d, ("rect", "at", "size", "name"))
        b.add("goals", list(b.rect(w, d)), w)


_SECTION_FN = {
    "zones": _zones,
    "walls": _walls,
    "obstacles": _obstacles,
    "overhead": _overhead,
    "racks": _racks,
    "trailers": _trailers,
    "block_stacks": _block_stacks,
    "stations": _stations,
    "spawn_zones": _spawn_zones,
    "spawn_points": _spawn_points,
    "person_goals": _person_goals,
}


def _list(ctx: _Ctx, where: str, v: Any) -> list[Any]:
    if v is None:
        return []
    if not isinstance(v, list):
        raise ctx.err(where, f"expected a list, got {type(v).__name__}")
    return v


# ---------------------------------------------------------------------- top level
def parse_layout(doc: Mapping[str, Any], source: str = "<dict>", name: str | None = None) -> Layout:
    """Validate a layout document (the YAML as a dict) and build its C buffer.

    Element sections are built in the order they appear in the document (then the ``areas``, each in its
    own order); the order of the storage objects and stations is the order of the C arrays, which the
    random order generator indexes.

    Args:
        doc: The layout mapping.
        source: File name for error messages.
        name: Default name (the file stem) if the document has no ``name``.

    Returns:
        The Layout.

    Raises:
        LayoutError: Anything invalid, with the element path in the message.
    """
    ctx = _Ctx(source)
    _check_keys(ctx, "", doc, TOP_KEYS, ("family", "size"))
    family = _name(ctx, "family", doc["family"], FAMILIES)
    size = doc["size"]
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ctx.err("size", f"expected [width, height] in m, got {size!r}")
    W = _num(ctx, "size[0] (width)", size[0], 4.0, MAX_W)
    H = _num(ctx, "size[1] (height)", size[1], 4.0, MAX_H)
    fleet = None
    if doc.get("fleet") is not None:
        _check_keys(ctx, "fleet", doc["fleet"], tuple(AGENT_TYPES) + tuple(TYPE_ALIASES))
        fleet = dict(DEFAULT_FLEET)
        for k, v in doc["fleet"].items():
            fleet[_name(ctx, "fleet", k, AGENT_TYPES, TYPE_ALIASES)] = _int(ctx, f"fleet.{k}", v, 0, MAX_AGENTS)
        if sum(fleet.values()) > MAX_AGENTS:
            raise ctx.err("fleet", f"at most {MAX_AGENTS} agents per map (robots + people), got {sum(fleet.values())}")
    b = _Builder(ctx, W, H)
    for key, val in doc.items():
        if key in _SECTION_FN:
            _SECTION_FN[key](b, key, val)
    for ai, area in enumerate(_list(ctx, "areas", doc.get("areas"))):
        aw = f"areas[{ai}]"
        _check_keys(ctx, aw, area, AREA_KEYS)
        for key, val in area.items():
            if key in _SECTION_FN:
                _SECTION_FN[key](b, f"{aw}.{key}", val)
    _final_checks(b, fleet)
    lay_name = str(doc.get("name") or name or "layout")
    buf = encode_buffer(family, W, H, b.rows)
    return Layout(lay_name, family, float(np.float32(W)), float(np.float32(H)), fleet, buf, None, b.warnings)


def _final_checks(b: _Builder, fleet: dict[str, int] | None) -> None:
    ctx = b.ctx
    st = b.rows["stations"]
    if not st:
        raise ctx.err(
            "", "the layout has no stations (pallet locations): add racks, trailers, block_stacks or stations"
        )
    for w, x, y in b.floor_st:
        for label, (x0, y0, x1, y1) in b.storage:
            if x0 < x < x1 and y0 < y < y1:
                raise ctx.err(w, f"floor station ({_fmt(x)}, {_fmt(y)}) lies inside {label}")
    n_floor = sum(1 for s in st if int(s[2]) == ST_FLOOR)
    f = fleet or DEFAULT_FLEET
    if f["amr"] > 0 and n_floor < 2:
        raise ctx.err("stations", f"AMRs serve floor stations only and need at least 2; the layout has {n_floor}")
    if f["forklift"] > 0 and len(st) < 2:
        raise ctx.err("", "forklifts need at least 2 stations")
    if b.rows["spawn_zones"] or b.rows["spawn_points"]:
        masks = [int(r[4]) for r in b.rows["spawn_zones"]] + [int(r[3]) for r in b.rows["spawn_points"]]
        for t, bit in (("amr", 1), ("forklift", 2)):
            if f[t] > 0 and not any(m & bit for m in masks):
                b.warnings.append(f"no spawn zone or point lists {t}: those spawn anywhere on the map")
    walk = any(int(z[4]) == ZONE_KINDS["walkway"] for z in b.rows["zones"])
    has_person_spawn = any(int(r[4]) & 4 for r in b.rows["spawn_zones"]) or any(
        int(r[3]) & 4 for r in b.rows["spawn_points"]
    )
    if f["person"] > 0 and not walk and not has_person_spawn:
        b.warnings.append("no walkway zone and no person spawn zone: people spawn anywhere on the map")


@functools.lru_cache(maxsize=64)
def _load_cached(path: str, mtime: float, size: int) -> Layout:
    import yaml

    try:
        with open(path) as f:
            doc = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise LayoutError(f"{path}: not valid YAML: {e}") from None
    if doc is None:
        raise LayoutError(f"{path}: the file is empty")
    stem = os.path.splitext(os.path.basename(path))[0]
    lay = parse_layout(doc, source=path, name=stem)
    lay.source = path
    return lay


def resolve_path(path: str) -> str:
    """Absolute path of a layout file: as given (relative to the working folder), else relative to the
    repository root (so ``layouts/minimal.yaml`` works from anywhere).

    Raises:
        LayoutError: Neither exists.
    """
    p = os.path.expanduser(str(path))
    if os.path.exists(p):
        return os.path.abspath(p)
    q = os.path.join(ROOT, p)
    if not os.path.isabs(p) and os.path.exists(q):
        return q
    raise LayoutError(f"layout file {path!r} not found (also looked in {ROOT})")


def load_layout(path_or_doc: str | os.PathLike[str] | Mapping[str, Any] | Layout) -> Layout:
    """Load and validate a layout from a YAML file (or a dict, or pass a Layout through).

    Files are cached by path and modification time, so repeated loads (``SimConfig.replace``) are cheap.

    Raises:
        LayoutError: The file is missing, not YAML, or invalid.
    """
    if isinstance(path_or_doc, Layout):
        return path_or_doc
    if isinstance(path_or_doc, Mapping):
        return parse_layout(path_or_doc)
    p = resolve_path(os.fspath(path_or_doc))
    stt = os.stat(p)
    lay = _load_cached(p, stt.st_mtime, stt.st_size)
    return Layout(
        lay.name, lay.family, lay.width, lay.height, lay.fleet, lay.buffer.copy(), lay.source, list(lay.warnings)
    )


LayoutEntry = Layout | str
"""One entry of a layout list: a parsed Layout or a procedural family name (``hall`` / ``yard`` / ``site``)."""


def parse_entries(spec: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalise a layout setting to a tuple of entry strings (comma-separated strings are split).

    Raises:
        LayoutError: An entry ``procedural:<x>`` names an unknown family.
    """
    if spec is None:
        return ()
    items = [spec] if isinstance(spec, str) else list(spec)
    out: list[str] = []
    for it in items:
        for s in str(it).split(","):
            s = s.strip()
            if not s:
                continue
            if s.startswith(PROCEDURAL_PREFIX):
                fam = s[len(PROCEDURAL_PREFIX) :].strip()
                if fam not in FAMILIES:
                    raise LayoutError(f"layout entry {s!r}: unknown family {fam!r}; expected procedural:hall|yard|site")
                s = PROCEDURAL_PREFIX + fam
            out.append(s)
    return tuple(out)


def entry_family(entry: str) -> str | None:
    """Family of a ``procedural:<family>`` entry, None for a file entry."""
    return entry[len(PROCEDURAL_PREFIX) :] if entry.startswith(PROCEDURAL_PREFIX) else None


def load_entries(entries: Sequence[str]) -> list[LayoutEntry]:
    """Load every file entry; procedural entries become their family name."""
    return [entry_family(e) or load_layout(e) for e in entries]


def entry_label(entry: LayoutEntry) -> str:
    """Short name of an entry for result keys: the layout name, or the procedural family."""
    return entry.name if isinstance(entry, Layout) else entry


def common_fleet(entries: Sequence[LayoutEntry]) -> dict[str, int] | None:
    """The fleet every file entry with a ``fleet`` section agrees on (None if none has one).

    Raises:
        LayoutError: Two layouts ask for different fleets (one batch has one fleet size per map).
    """
    fleet, src = None, None
    for e in entries:
        if isinstance(e, Layout) and e.fleet is not None:
            if fleet is not None and e.fleet != fleet:
                raise LayoutError(
                    f"layouts {src} and {e.source or e.name} ask for different fleets ({fleet} vs {e.fleet}); "
                    "every map of a batch has the same fleet size"
                )
            fleet, src = e.fleet, e.source or e.name
    return fleet


# ---------------------------------------------------------------------- export (procedural map -> YAML)
def _face_name(face: float) -> str:
    f = np.float32(face)
    for name, h in FACE_HEADING.items():
        if f == h:
            return name
    raise LayoutError(f"station heading {face} is not one of the four axis headings; cannot export it as a face")


def _heading_name(h: float) -> str:
    f = np.float32(h)
    for name, v in HEADINGS.items():
        if f == v or (name == "left" and f == -PI_F):
            return name
    return _fmt(math.degrees(float(f)))


def buffer_to_doc(
    buf: np.ndarray, name: str, fleet: Mapping[str, int] | None = None, description: str | None = None
) -> dict[str, Any]:
    """Turn a map buffer (``GigaLogEnv.map_layout``) into a layout document that loads back to the same map.

    Zones, storage objects (racks, trailers, block stacks) and stations keep their order and exact float32
    values; boxes that belong to a storage object are folded into it, the others become ``obstacles`` /
    ``overhead``. Stations go into the storage element they belong to (explicit ``slots``) or into
    ``stations``; ``areas`` are added where the station order needs a section twice.

    Raises:
        LayoutError: Something the format cannot express (e.g. a station heading that is not axis-aligned).
    """
    d = decode_buffer(buf)
    doc: dict[str, Any] = {"name": name}
    if description:
        doc["description"] = description
    doc["family"] = d["family"]
    doc["size"] = [d["width"], d["height"]]
    if fleet is not None:
        doc["fleet"] = {k: int(fleet[k]) for k in ("amr", "forklift", "person")}
    doc["zones"] = [{"type": ZONE_NAMES[int(z[4])], "rect": z[:4]} for z in d["zones"]]
    rects = d["rects"]
    used = [False] * len(rects)
    racks = d["racks"]
    rack_top: list[float | None] = []
    for r in racks:
        want = STORAGE_RECT[int(r[4])]
        top = None
        for k, q in enumerate(rects):
            if not used[k] and int(q[4]) == want and q[:4] == r[:4] and q[5] == 0.0:
                used[k], top = True, q[6]
                break
        rack_top.append(top)
    obstacles, overhead = [], []
    for k, q in enumerate(rects):
        if used[k]:
            continue
        if q[5] > 0.05:
            overhead.append(
                {"kind": "mezzanine" if int(q[4]) == R_MEZZ else "overhead", "rect": q[:4], "bottom": q[5], "top": q[6]}
            )
        elif q[5] == 0.0:
            obstacles.append({"kind": OBSTACLE_EXPORT_NAMES[int(q[4])], "rect": q[:4], "height": q[6]})
        else:
            raise LayoutError(f"box {q[:4]} has a bottom of {q[5]} m (a floor obstacle must start at 0)")
    if obstacles:
        doc["obstacles"] = obstacles
    if overhead:
        doc["overhead"] = overhead
    # storage elements (with their slots) and floor stations as tokens in array order
    tokens: list[tuple[str, Any]] = []
    rack_el: dict[int, dict[str, Any]] = {}
    next_rack = 0

    def emit_rack(ri: int) -> None:
        r = racks[ri]
        kind, nlev = int(r[4]), int(r[5])
        lev = r[6 : 6 + nlev]
        el: dict[str, Any] = {"rect": r[:4]}
        top = rack_top[ri]
        if kind == ST_RACK:
            el["levels"] = lev
            if top is not None and np.float32(top) != np.float32(lev[-1]) + RACK_TOP_ABOVE_LEVEL:
                el["height"] = top
            sec = "racks"
        elif kind == ST_TRAILER:
            el["bed"] = lev[0]
            if nlev != 1:
                raise LayoutError(f"trailer {r[:4]} has {nlev} levels; the format has one bed height")
            if top is not None and np.float32(top) != np.float32(4.0):
                el["height"] = top
            sec = "trailers"
        else:
            if [np.float32(x) for x in lev] != [np.float32(k) * BLOCK_LEV_H for k in range(nlev)]:
                raise LayoutError(f"block stack {r[:4]} levels {lev} are not multiples of 1.25 m")
            el["layers"] = nlev
            if top is not None and np.float32(top) != np.float32(nlev) * BLOCK_LEV_H:
                el["height"] = top
            sec = "block_stacks"
        if top is None:
            el["solid"] = False
        el["slots"] = []
        rack_el[ri] = el
        tokens.append((sec, el))

    for s in d["stations"]:
        ri, kind = int(s[5]), int(s[2])
        if ri < 0:
            if kind != ST_FLOOR:
                raise LayoutError(f"station at ({s[0]}, {s[1]}) of kind {kind} is not on a storage object")
            st: dict[str, Any] = {"at": s[:2], "heading": _heading_name(s[4])}
            if s[3] != 0.0:
                st["z"] = s[3]
            tokens.append(("stations", st))
            continue
        if ri < next_rack - 1:
            raise LayoutError(f"the stations of storage object {ri} are not contiguous; cannot export the order")
        while next_rack <= ri:
            emit_rack(next_rack)
            next_rack += 1
        r = racks[ri]
        if kind != int(r[4]):
            raise LayoutError(
                f"station at ({s[0]}, {s[1]}) has kind {kind} but its storage object has kind {int(r[4])}"
            )
        lev = [np.float32(x) for x in r[6 : 6 + int(r[5])]]
        if np.float32(s[3]) not in lev:
            raise LayoutError(f"station at ({s[0]}, {s[1]}) has height {s[3]}, not a level of its storage object")
        slot = {"at": s[:2], "face": _face_name(s[4])}
        if kind == ST_RACK or (kind == ST_BLOCK and lev.index(np.float32(s[3])) != len(lev) - 1):
            slot["level"] = lev.index(np.float32(s[3]))
        rack_el[ri]["slots"].append(slot)
    while next_rack < len(racks):
        emit_rack(next_rack)
        next_rack += 1
    # group tokens into sections; open a new area when a section repeats
    areas: list[dict[str, list[Any]]] = [{}]
    last = None
    for sec, el in tokens:
        if sec != last and sec in areas[-1]:
            areas.append({})
        areas[-1].setdefault(sec, []).append(el)
        last = sec
    doc.update(areas[0])
    if len(areas) > 1:
        doc["areas"] = areas[1:]
    return doc


def _yaml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _fmt(v)
    if isinstance(v, str):
        return (
            v
            if v.replace("_", "").replace("-", "").isalnum() and v not in ("yes", "no", "on", "off", "null")
            else repr(v)
        )
    if isinstance(v, list):
        return "[" + ", ".join(_yaml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_yaml_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(type(v))


def doc_to_yaml(doc: Mapping[str, Any], header: str | None = None) -> str:
    """Format a layout document as YAML: one flow mapping per element; storage slots one per line."""
    lines = [f"# {h}" if h else "#" for h in (header or "").splitlines()]

    def items(lst: list[Any], ind: str) -> None:
        for el in lst:
            if isinstance(el, dict) and el.get("slots"):
                first = True
                for k, v in el.items():
                    if k == "slots":
                        continue
                    lines.append(f"{ind}{'- ' if first else '  '}{k}: {_yaml_value(v)}")
                    first = False
                lines.append(f"{ind}  slots:")
                lines.extend(f"{ind}    - {_yaml_value(sl)}" for sl in el["slots"])
            else:
                lines.append(f"{ind}- {_yaml_value(el)}")

    for k, v in doc.items():
        if k == "areas":
            lines.append("areas:")
            for area in v:
                for j, (ak, av) in enumerate(area.items()):
                    pre = "  - " if j == 0 else "    "
                    if isinstance(av, list):
                        lines.append(f"{pre}{ak}:")
                        items(av, "      ")
                    else:
                        lines.append(f"{pre}{ak}: {_yaml_value(av)}")
        elif isinstance(v, list) and k != "size":
            lines.append(f"{k}:")
            items(v, "  ")
        else:
            lines.append(f"{k}: {_yaml_value(v)}")
    return "\n".join(lines) + "\n"


def export_procedural(
    family: str,
    seed: int,
    fleet: Mapping[str, int] | None = None,
    name: str | None = None,
    mode: int = 0,
) -> str:
    """YAML text of the procedural map of ``family`` generated from ``seed`` (as ``gigalog eval`` map seeds).

    Loading the text back gives the same zones, boxes, storage objects and stations (see docs/LAYOUTS.md).
    """
    from .env import GigaLogEnv

    fl = dict(DEFAULT_FLEET, **(fleet or {}))
    env = GigaLogEnv(n_envs=1, mode=mode, families=(family,), seed=seed, n_amr=0, n_fork=0, n_ped=0)
    try:
        env.reset_env(0, seed, family)
        buf = env.map_layout(0)
    finally:
        env.close()
    nm = name or f"{family}_{seed}"
    doc = buffer_to_doc(buf, nm, fl)
    header = (
        f"Procedural {family} map, seed {seed}, exported with: gigalog layout export --family {family} --seed {seed}\n"
        "Format: docs/LAYOUTS.md. Positions in m (x right, y down), heights in m."
    )
    return doc_to_yaml(doc, header)


# ---------------------------------------------------------------------- check (C build) and render
def build_report(layout: Layout, modes: Sequence[int] = (0, 1)) -> dict[str, Any]:
    """Build the layout in the C core and report which stations each robot type can serve per mode.

    Returns:
        ``{mode: {"stations", "amr", "forklift", "dropped"}}`` with the counts and the indices of stations
        that no robot type can serve after the reachability / clearance / pre-dock checks.
    """
    from .env import GigaLogEnv

    out: dict[str, Any] = {}
    f = layout.fleet or DEFAULT_FLEET
    for m in modes:
        env = GigaLogEnv(
            n_envs=1, mode=m, families=(layout.family,), seed=0, n_amr=f["amr"], n_fork=f["forklift"], n_ped=f["person"]
        )
        try:
            env.set_layout(layout, 0)
            env.reset_env(0, 0, layout.family)
            amr, fork = env.station_lists(0)
        finally:
            env.close()
        n = layout.counts()["stations"]
        dropped = sorted(set(range(n)) - set(amr) - set(fork))
        out["2d" if m == 0 else "2.5d"] = {"stations": n, "amr": len(amr), "forklift": len(fork), "dropped": dropped}
    return out


_RECT_COLORS = {
    R_RACK: "#c98b2b",
    R_WALL: "#555555",
    R_TRAILER: "#4a78b5",
    R_STACK: "#b5844a",
    R_BUILDING: "#7a7a7a",
    R_FENCE: "#999999",
    R_COLUMN: "#333333",
}
_ZONE_COLORS = {0: "#eef1f5", 1: "#f3f6ea", 2: "#cfe8cf", 3: "#f6e7c8"}


def render(layout: Layout, out: str, dpi: int = 110) -> None:
    """Draw a top-down picture of a layout (zones, boxes, overhead outlines, storage, stations, spawns)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt

    d = layout.decode()
    W, H = d["width"], d["height"]
    fig, ax = plt.subplots(figsize=(max(4.0, W / 6), max(3.0, H / 6) + 0.6))
    ax.add_patch(mp.Rectangle((0, 0), W, H, fc=_ZONE_COLORS[1], ec="none"))
    for z in d["zones"]:
        ax.add_patch(mp.Rectangle((z[0], z[1]), z[2] - z[0], z[3] - z[1], fc=_ZONE_COLORS[int(z[4])], ec="none"))
    for r in d["rects"]:
        if r[5] > 0.05:
            continue
        ax.add_patch(
            mp.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fc=_RECT_COLORS.get(int(r[4]), "#777"), ec="none")
        )
    for r in d["rects"]:
        if r[5] > 0.05:
            ax.add_patch(
                mp.Rectangle(
                    (r[0], r[1]),
                    r[2] - r[0],
                    r[3] - r[1],
                    fc="none",
                    ec="#b03060",
                    ls="--",
                    lw=0.8,
                    hatch="//",
                    alpha=0.6,
                )
            )
    for z in d["spawn_zones"]:
        ax.add_patch(mp.Rectangle((z[0], z[1]), z[2] - z[0], z[3] - z[1], fc="none", ec="#2a9d8f", ls=":", lw=1.4))
    for g in d["goals"]:
        ax.add_patch(mp.Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fc="none", ec="#6a4c93", ls=":", lw=1.2))
    for p in d["spawn_points"]:
        ax.plot(p[0], p[1], marker="*", color="#2a9d8f", ms=9)
    colors = {ST_RACK: "#d62828", ST_FLOOR: "#1d3557", ST_TRAILER: "#457b9d", ST_BLOCK: "#e76f51"}
    for s in d["stations"]:
        ax.plot(s[0], s[1], "o", color=colors[int(s[2])], ms=3.5)
        ax.arrow(
            s[0] - math.cos(s[4]) * 1.2,
            s[1] - math.sin(s[4]) * 1.2,
            math.cos(s[4]) * 0.7,
            math.sin(s[4]) * 0.7,
            head_width=0.35,
            color=colors[int(s[2])],
            lw=0.6,
        )
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.set_title(f"{layout.name} ({layout.family}, {_fmt(W)} x {_fmt(H)} m)", fontsize=10)
    handles = [
        mp.Patch(color=_ZONE_COLORS[0], label="indoor"),
        mp.Patch(color=_ZONE_COLORS[2], label="walkway"),
        mp.Patch(color=_ZONE_COLORS[3], label="apron"),
        mp.Patch(color=_RECT_COLORS[R_RACK], label="rack"),
        mp.Patch(fc="none", ec="#b03060", ls="--", label="overhead"),
        mp.Patch(fc="none", ec="#2a9d8f", ls=":", label="spawn zone"),
        mp.Patch(fc="none", ec="#6a4c93", ls=":", label="people goals"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=7, fontsize=7, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------- command line
def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Command line of ``gigalog layout``."""
    p = argparse.ArgumentParser(prog=prog, description="Custom YAML map layouts (docs/LAYOUTS.md).")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write a procedural map as a layout YAML (a starting point for your own)")
    e.add_argument("--family", default="hall", choices=FAM_NAMES, help="map family (default hall)")
    e.add_argument("--seed", type=int, default=900000, help="map seed, as gigalog eval map seeds (default 900000)")
    e.add_argument("--name", default=None, help="layout name (default <family>_<seed>)")
    e.add_argument("--amr", type=int, default=DEFAULT_FLEET["amr"], help="fleet.amr written to the file (default 8)")
    e.add_argument("--fork", type=int, default=DEFAULT_FLEET["forklift"], help="fleet.forklift (default 5)")
    e.add_argument("--ped", type=int, default=DEFAULT_FLEET["person"], help="fleet.person (default 4)")
    e.add_argument("-o", "--out", required=True, help="output YAML file")
    c = sub.add_parser("check", help="validate layouts, print a summary and which stations each robot type can serve")
    c.add_argument("files", nargs="+", help="layout YAML files")
    c.add_argument("--no-build", dest="build", action="store_false", help="only parse; do not build the map in C")
    r = sub.add_parser("render", help="draw a top-down PNG of a layout")
    r.add_argument("file", help="layout YAML file")
    r.add_argument("-o", "--out", required=True, help="output image (png, svg, pdf)")
    return p


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """``gigalog layout export|check|render``; exits with status 1 when a layout is invalid."""
    a = build_parser(prog).parse_args(argv)
    if a.cmd == "export":
        txt = export_procedural(a.family, a.seed, {"amr": a.amr, "forklift": a.fork, "person": a.ped}, a.name)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(txt)
        print("wrote", a.out)
        return
    if a.cmd == "render":
        try:
            lay = load_layout(a.file)
        except LayoutError as err:
            raise SystemExit(f"error: {err}") from None
        render(lay, a.out)
        print("wrote", a.out)
        return
    bad = 0
    for path in a.files:
        try:
            lay = load_layout(path)
        except LayoutError as err:
            print(f"error: {err}")
            bad += 1
            continue
        print(lay.summary())
        if a.build:
            for mode, rep in build_report(lay).items():
                line = (
                    f"  {mode:4s}: stations usable by AMRs {rep['amr']}, by forklifts {rep['forklift']} "
                    f"of {rep['stations']}"
                )
                if rep["dropped"]:
                    line += f"; unusable (unreachable / no clearance / no pre-dock pose): {rep['dropped']}"
                print(line)
                fl = lay.fleet or DEFAULT_FLEET
                if fl["amr"] > 0 and rep["amr"] < 2:
                    print(f"  warning ({mode}): fewer than 2 stations for AMRs, they get no orders")
                if fl["forklift"] > 0 and rep["forklift"] < 2:
                    print(f"  warning ({mode}): fewer than 2 stations for forklifts, they get no orders")
        print("  ok")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    # run the canonical module's main: gigalog.env imports gigalog.layout, and its classes must be the same
    from gigalog.layout import main as _main

    _main()
