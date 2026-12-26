"""Generate synthetic evaluation cases: known mutations of a few base assemblies.

Run from the repo root:
    PYTHONPATH=tests .venv/bin/python -m eval.make_cases <out_dir> [--n 200] [--seed 0] [--sweep]

Each case is a folder with a.step, b.step and expected.json (the format
is in diffforge.evaluate). The expected changes come from the mutation
that turned a into b, never from running diff. Cases are written to a
cache folder at evaluation time and not committed.

Generation is seeded and deterministic: case k of seed s is built from
numpy's generator seeded with (s, k), and its category is
CATEGORIES[k % len(CATEGORIES)], so the first 20 cases of a 200-case run
are the 20-case run, and every category appears in any 15 in a row.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.gp import gp_Trsf

from fixtures.make_drive_plate import export
from fixtures.step_header import AP214, AP242

# Bump when a change to this file changes what a case contains, so cached
# cases from an older generator are rebuilt.
GENERATOR_VERSION = 1

# Tolerances on reported detail values. These score how exactly diff()
# reports what it found; they are not diff thresholds. STEP keeps about 15
# significant digits, so a reported distance should match the mutation to
# far below a micron.
DISTANCE_TOL_MM = 1e-6
ROTATION_TOL_DEG = 1e-4
RADIUS_TOL_MM = 1e-6
VOLUME_TOL_MM3 = 1e-3

# The move threshold in diff (MOVE_TOL_MM), copied rather than imported so
# the generator does not depend on the code it measures. small_move cases
# sit just above it.
MOVE_THRESHOLD_MM = 1e-3


# --- models -------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    name: str
    shape: str  # key into SHAPES
    params: tuple[float, ...]
    loc: tuple[tuple[float, ...], ...]  # 4x4, relative to the parent, mm
    material: str | None = None
    parent: str | None = None  # subassembly name; None: top level


@dataclass(frozen=True)
class Sub:
    name: str
    loc: tuple[tuple[float, ...], ...]  # 4x4, relative to the root


@dataclass(frozen=True)
class Model:
    root: str
    parts: tuple[Part, ...]  # in export order
    subs: tuple[Sub, ...] = ()

    def part(self, name: str) -> Part:
        return next(p for p in self.parts if p.name == name)

    def replace(self, name: str, /, **changes) -> Model:
        parts = tuple(dataclasses.replace(p, **changes) if p.name == name else p for p in self.parts)
        return dataclasses.replace(self, parts=parts)


def matrix(translation=(0, 0, 0), axis=(0, 0, 1), degrees=0.0) -> np.ndarray:
    """4x4 rigid transform: rotation about `axis` through the origin, then translation."""
    k = np.array(axis, dtype=float)
    k /= np.linalg.norm(k)
    theta = math.radians(degrees)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(theta) * cross + (1 - math.cos(theta)) * cross @ cross
    m[:3, 3] = translation
    return m


def _loc(m: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in m)


def _place(translation, axis=(0, 0, 1), degrees=0.0):
    return _loc(matrix(translation, axis, degrees))


# --- shapes ---------------------------------------------------------------------


def box(lx, ly, lz) -> cq.Workplane:
    return cq.Workplane().box(lx, ly, lz)


def holed_plate(lx, ly, lz, d, dx) -> cq.Workplane:
    # One through hole off-centre along X: the only cylinder, so the hole
    # is the part's one radius. Symmetric under 180 deg about its X axis.
    return cq.Workplane().box(lx, ly, lz).faces(">Z").workplane().center(dx, 0).hole(d)


def bolt(r_shaft, length, r_head, head) -> cq.Workplane:
    return cq.Workplane().circle(r_shaft).extrude(length).faces(">Z").workplane().circle(r_head).extrude(head)


def cylinder(r, h) -> cq.Workplane:
    return cq.Workplane().circle(r).extrude(h)


def washer(r_out, r_in, t) -> cq.Workplane:
    return cq.Workplane().circle(r_out).circle(r_in).extrude(t)


def nut(across, h, d) -> cq.Workplane:
    return cq.Workplane().polygon(6, across).extrude(h).faces(">Z").workplane().hole(d)


def l_bracket(a, b, t, w, r, hx, hz) -> cq.Workplane:
    # Unequal legs and a hole off-centre along the extrusion: no mirror
    # symmetry, so its mirror image is a different part (D3). With
    # (40, 25, 6, 20, 2.5, 28, 6) this is the fixtures' l_bracket.
    profile = [(0, 0), (a, 0), (a, t), (t, t), (t, b), (0, b)]
    body = cq.Workplane("XY").polyline(profile).close().extrude(w)
    hole = cq.Workplane("XZ").center(hx, hz).circle(r).extrude(t + 4, both=True)
    return body.cut(hole)


def l_bracket_mirror(*params) -> cq.Workplane:
    """The mirror image, mirrored through the bracket's own centroid so it stays in place."""
    shape = l_bracket(*params).val()
    c = shape.Center()
    return cq.Workplane().add(shape.mirror("YZ", (c.x, 0, 0)))


SHAPES = {
    "box": box,
    "holed_plate": holed_plate,
    "bolt": bolt,
    "cylinder": cylinder,
    "washer": washer,
    "nut": nut,
    "l_bracket": l_bracket,
    "l_bracket_mirror": l_bracket_mirror,
}

# Shapes with no symmetry at all: a rotation of one is always visible.
CHIRAL = {"l_bracket"}
# Shapes turned onto themselves by a rotation about their own Z axis.
ROUND = {"bolt", "cylinder", "washer"}
# Shapes whose material survives CadQuery's STEP export. On a shape built
# with a boolean (a hole, a cut, a fused head) CadQuery 2.8 writes no
# material at all, so a material change there is not in the file and
# can't be expected (checked by test_make_cases).
MATERIAL_KEPT = {"box", "cylinder", "washer"}


# --- base assemblies -------------------------------------------------------------

BRACKET = (40, 25, 6, 20, 2.5, 28, 6)
CLIP = (60, 35, 8, 24, 3, 42, 8)
BOLT = (3, 16, 5, 4)


def _plate() -> Model:
    # Like the diff fixtures: a plate, four identical bolts and loose parts.
    parts = [Part("plate", "box", (160, 100, 8), _place((0, 0, 0)), material="steel")]
    for i, (x, y) in enumerate([(60, 35), (-60, 35), (-60, -35), (60, -35)], start=1):
        parts.append(Part(f"bolt_{i}", "bolt", BOLT, _place((x, y, -12))))
    parts += [
        Part("bracket", "l_bracket", BRACKET, _place((20, 0, 4))),
        Part("spacer", "cylinder", (5, 20), _place((-30, 10, 4))),
        Part("block", "box", (20, 12, 10), _place((-40, -30, 9)), material="aluminium"),
        Part("cover", "holed_plate", (50, 30, 6, 8, -10), _place((45, -28, 7))),
    ]
    return Model("plate_asm", tuple(parts))


def _rig() -> Model:
    # A subassembly turned about Z, so moves inside it are not along world axes.
    mount = Sub("motor_mount", _place((20, 0, 4), (0, 0, 1), 30))
    parts = (
        Part("base_plate", "box", (120, 80, 8), _place((0, 0, 0)), material="steel"),
        Part("bolt_1", "bolt", BOLT, _place((50, 30, -12))),
        Part("bolt_2", "bolt", BOLT, _place((-50, -30, -12))),
        Part("clip", "l_bracket", CLIP, _place((0, 0, 25)), parent="motor_mount"),
        Part("motor", "cylinder", (15, 40), _place((0, -5, 35), (1, 0, 0), 90), "steel", "motor_mount"),
        Part("lid", "holed_plate", (44, 36, 5, 10, 8), _place((-30, 10, 6.5))),
        Part("standoff", "cylinder", (4, 15), _place((-45, 25, 4)), material="brass"),
    )
    return Model("rig", parts, (mount,))


def _frame() -> Model:
    # 400 mm across with 1 mm washers, so the parts span two orders of size.
    mount = Sub("sensor_mount", _place((60, 0, 15), (0, 0, 1), 90))
    parts = [
        Part("rail_1", "box", (400, 30, 30), _place((0, 100, 0))),
        Part("rail_2", "box", (400, 30, 30), _place((0, -100, 0))),
        Part("cross_1", "box", (30, 170, 30), _place((-150, 0, 0))),
        Part("cross_2", "box", (30, 170, 30), _place((150, 0, 0))),
        Part("sensor", "holed_plate", (40, 24, 10, 6, 9), _place((0, 0, 10)), parent="sensor_mount"),
        Part("bracket", "l_bracket", BRACKET, _place((-30, 0, 5)), parent="sensor_mount"),
        Part("deck", "box", (80, 60, 4), _place((-60, 0, 17)), material="steel"),
    ]
    for i, x in enumerate([-100, 0, 100], start=1):
        parts.append(Part(f"washer_{i}", "washer", (5, 2.7, 1), _place((x, 100, 15))))
    for i, x in enumerate([-100, 100], start=1):
        parts.append(Part(f"pin_{i}", "cylinder", (2, 12), _place((x, -100, 15))))
    return Model("frame", tuple(parts), (mount,))


BASES = {"plate": _plate, "rig": _rig, "frame": _frame}


def build(model: Model) -> cq.Assembly:
    """The model as a cq.Assembly, one shared definition per distinct shape."""
    shapes: dict[tuple, cq.Workplane] = {}

    def shape(part: Part) -> cq.Workplane:
        # The same object for identical parts, so the export writes one
        # definition with several instances, as CAD tools do.
        key = (part.shape, part.params)
        if key not in shapes:
            shapes[key] = SHAPES[part.shape](*part.params)
        return shapes[key]

    def add(assembly: cq.Assembly, part: Part) -> None:
        material = None if part.material is None else cq.Material(part.material)
        assembly.add(shape(part), name=part.name, loc=_cq_location(part.loc), material=material)

    root = cq.Assembly(name=model.root)
    subs = {s.name: cq.Assembly(name=s.name) for s in model.subs}
    for part in model.parts:
        add(root if part.parent is None else subs[part.parent], part)
    for s in model.subs:
        root.add(subs[s.name], name=s.name, loc=_cq_location(s.loc))
    return root


def _cq_location(m) -> cq.Location:
    trsf = gp_Trsf()
    r = m
    trsf.SetValues(*r[0][:4], *r[1][:4], *r[2][:4])
    return cq.Location(trsf)


def leaf_names(model: Model) -> list[str]:
    return [p.name for p in model.parts]


def check_names(model: Model) -> None:
    names = [model.root, *(s.name for s in model.subs), *leaf_names(model)]
    if len(set(names)) != len(names):
        raise ValueError(f"{model.root}: instance names must be unique, got {names}")


def world(model: Model, part: Part) -> np.ndarray:
    """World transform of a part's definition frame."""
    m = np.array(part.loc)
    if part.parent is not None:
        m = np.array(next(s for s in model.subs if s.name == part.parent).loc) @ m
    return m


def centroid_local(part: Part) -> np.ndarray:
    """Centre of mass in the part's own definition frame."""
    c = SHAPES[part.shape](*part.params).val().Center()
    return np.array([c.x, c.y, c.z])


# --- mutations --------------------------------------------------------------------


@dataclass
class Mutation:
    b: Model
    description: str
    changes: list[dict] = field(default_factory=list)
    renames: dict[str, str] = field(default_factory=dict)  # leaf name in a -> in b
    unpaired: set[str] = field(default_factory=set)  # leaves of a that are no part of b
    unit: str = "MM"
    schema: str = AP214


def _change(kind, before, after, **detail) -> dict:
    return {"kind": kind, "before": before, "after": after, "detail": detail}


def _check(value, tol) -> dict:
    return {"value": value, "tol": tol}


def _direction(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _translated(loc, v) -> tuple:
    """loc moved by v, both in the parent's frame."""
    return _loc(matrix(v) @ np.array(loc))


def _pick(rng, items):
    items = list(items)
    if not items:
        raise ValueError("nothing to pick from")
    return items[int(rng.integers(len(items)))]


def _move_by(model: Model, rng, distance: float, label: str) -> Mutation:
    part = _pick(rng, model.parts)
    v = _direction(rng) * distance
    b = model.replace(part.name, loc=_translated(part.loc, v))
    change = _change("moved", part.name, part.name, distance_mm=_check(distance, DISTANCE_TOL_MM))
    return Mutation(b, f"{label}: {part.name} moved {distance:.6g} mm along {np.round(v / distance, 4).tolist()}", [change])


def move(model, rng):
    # Log-uniform from 0.1 to 50 mm, so small and large moves are equally common.
    return _move_by(model, rng, float(10 ** rng.uniform(-1, math.log10(50))), "move")


def small_move(model, rng):
    distance = float(MOVE_THRESHOLD_MM * rng.uniform(1.5, 20))
    return _move_by(model, rng, distance, "small move")


def rotate(model, rng):
    part = _pick(rng, (p for p in model.parts if p.shape in CHIRAL))
    axis, degrees = _direction(rng), float(rng.uniform(5, 175))
    # About the part's own centroid, so the centroid stays where it is.
    c = (np.array(part.loc) @ np.append(centroid_local(part), 1))[:3]
    turn = matrix(c) @ matrix((0, 0, 0), axis, degrees) @ matrix(-c)
    b = model.replace(part.name, loc=_loc(turn @ np.array(part.loc)))
    detail = {"distance_mm": _check(0.0, DISTANCE_TOL_MM), "rotation_deg": _check(degrees, ROTATION_TOL_DEG)}
    text = f"{part.name} rotated {degrees:.4f} deg about {np.round(axis, 4).tolist()} through its centroid"
    return Mutation(b, text, [_change("moved", part.name, part.name, **detail)])


def hole(model, rng):
    part = _pick(rng, (p for p in model.parts if p.shape == "holed_plate"))
    lx, ly, lz, d, dx = part.params
    new_d = round(d + float(rng.choice([-1, 1])) * float(rng.uniform(0.5, 3)), 4)
    b = model.replace(part.name, params=(lx, ly, lz, new_d, dx))
    volume_delta = -math.pi * ((new_d / 2) ** 2 - (d / 2) ** 2) * lz
    detail = {
        "radii_removed": _check([d / 2], RADIUS_TOL_MM),
        "radii_added": _check([new_d / 2], RADIUS_TOL_MM),
        "volume_delta": _check(volume_delta, VOLUME_TOL_MM3),
    }
    return Mutation(b, f"{part.name} hole {d} -> {new_d} mm", [_change("geometry_changed", part.name, part.name, **detail)])


NEW_PARTS = {
    "added_pin": lambda rng: ("cylinder", (round(float(rng.uniform(1, 4)), 3), round(float(rng.uniform(5, 30)), 3))),
    "added_nut": lambda rng: ("nut", (round(float(rng.uniform(7, 14)), 3), round(float(rng.uniform(3, 6)), 3), 4.2)),
    "added_washer": lambda rng: ("washer", (round(float(rng.uniform(4, 8)), 3), 2.2, round(float(rng.uniform(0.5, 2)), 3))),
}


def add(model, rng):
    name = _pick(rng, NEW_PARTS)
    shape, params = NEW_PARTS[name](rng)
    at = rng.uniform(-60, 60, size=3)
    part = Part(name, shape, params, _place(at))
    b = dataclasses.replace(model, parts=model.parts + (part,))
    return Mutation(b, f"{name} ({shape} {params}) added at {np.round(at, 3).tolist()}", [_change("added", None, name)])


def remove(model, rng):
    part = _pick(rng, model.parts)
    b = dataclasses.replace(model, parts=tuple(p for p in model.parts if p.name != part.name))
    return Mutation(b, f"{part.name} removed", [_change("removed", part.name, None)], unpaired={part.name})


MATERIALS = ["steel", "aluminium", "brass", "abs", "pbt", "titanium"]


def _shared(model: Model, part: Part) -> bool:
    return sum(1 for p in model.parts if (p.shape, p.params) == (part.shape, part.params)) > 1


def material(model, rng):
    # Only parts with a definition of their own: CadQuery writes a material
    # on the definition, so on a shared one it would land on every instance.
    candidates = (p for p in model.parts if p.material is not None and p.shape in MATERIAL_KEPT)
    part = _pick(rng, (p for p in candidates if not _shared(model, p)))
    new = _pick(rng, (m for m in MATERIALS if m != part.material))
    b = model.replace(part.name, material=new)
    detail = {"material_before": _check(part.material, 0.0), "material_after": _check(new, 0.0)}
    return Mutation(b, f"{part.name} material {part.material} -> {new}", [_change("material_changed", part.name, part.name, **detail)])


SUFFIXES = ["rev_b", "new", "final", "v2", "alt", "spare"]


def rename(model, rng):
    count = int(rng.integers(1, 3))
    chosen = rng.choice(len(model.parts), size=count, replace=False)
    renames = {model.parts[int(i)].name: f"{model.parts[int(i)].name}_{_pick(rng, SUFFIXES)}" for i in chosen}
    b = model
    for old, new in renames.items():
        b = b.replace(old, name=new)
    changes = [_change("renamed", old, new) for old, new in renames.items()]
    return Mutation(b, "renamed " + ", ".join(f"{o} -> {n}" for o, n in renames.items()), changes, renames)


def identical_reordered(model, rng):
    """Identical parts written in another order, and half the time with their names swapped."""
    groups: dict[tuple, list[Part]] = {}
    for p in model.parts:
        groups.setdefault((p.shape, p.params), []).append(p)
    group = _pick(rng, (g for g in groups.values() if len(g) > 1))
    order = _derangement(rng, len(group))
    # Export order: the group's parts in a new order, in the group's slots.
    slots = [i for i, p in enumerate(model.parts) if p in group]
    parts = list(model.parts)
    for slot, j in zip(slots, order):
        parts[slot] = group[j]
    renames = {}
    if rng.random() < 0.5:
        # Names move to other positions; geometry and placements stay.
        names = [p.name for p in group]
        renames = {p.name: names[j] for p, j in zip(group, _derangement(rng, len(group)))}
        parts = [dataclasses.replace(p, name=renames.get(p.name, p.name)) for p in parts]
    b = dataclasses.replace(model, parts=tuple(parts))
    changes = [_change("renamed", old, new) for old, new in renames.items()]
    text = f"{', '.join(p.name for p in group)} written in order {order}"
    if renames:
        text += "; names swapped " + ", ".join(f"{o} -> {n}" for o, n in renames.items())
    return Mutation(b, text, changes, renames)


def _derangement(rng, n: int) -> list[int]:
    """A permutation of range(n) that moves every element."""
    while True:
        order = [int(i) for i in rng.permutation(n)]
        if all(i != j for i, j in enumerate(order)):
            return order


def mirror_swap(model, rng):
    part = _pick(rng, (p for p in model.parts if p.shape in CHIRAL))
    b = model.replace(part.name, shape="l_bracket_mirror")
    # D3: a mirrored part is another part, never matched to the original.
    changes = [_change("removed", part.name, None), _change("added", None, part.name)]
    return Mutation(b, f"{part.name} replaced by its mirror image in place", changes, unpaired={part.name})


def symmetric(model, rng):
    """A rotation the part's own symmetry hides: nothing visible changed."""
    candidates = [p for p in model.parts if p.shape in ROUND | {"box", "holed_plate"}]
    part = _pick(rng, candidates)
    if part.shape in ROUND:
        axis, degrees = (0, 0, 1), float(rng.uniform(10, 350))
    elif part.shape == "box":
        axis, degrees = _pick(rng, [(1, 0, 0), (0, 1, 0), (0, 0, 1)]), 180.0
    else:
        axis, degrees = (1, 0, 0), 180.0  # the hole lies on the plate's X axis
    # Turned in its own frame, about an axis through its centroid.
    b = model.replace(part.name, loc=_loc(np.array(part.loc) @ matrix((0, 0, 0), axis, degrees)))
    return Mutation(b, f"{part.name} ({part.shape}) turned {degrees:.3f} deg about its own {axis}")


def subassembly_move(model, rng):
    sub = _pick(rng, model.subs)
    distance = float(10 ** rng.uniform(0, math.log10(50)))
    v = _direction(rng) * distance
    subs = tuple(dataclasses.replace(s, loc=_translated(s.loc, v)) if s is sub else s for s in model.subs)
    b = dataclasses.replace(model, subs=subs)
    change = _change("moved", sub.name, sub.name, distance_mm=_check(distance, DISTANCE_TOL_MM))
    return Mutation(b, f"subassembly {sub.name} moved {distance:.6g} mm", [change])


def move_reshape(model, rng):
    part = _pick(rng, (p for p in model.parts if p.shape == "box"))
    axis = int(rng.integers(3))
    factor = float(rng.uniform(1.1, 1.5))
    params = tuple(round(x * factor, 4) if i == axis else x for i, x in enumerate(part.params))
    distance = float(10 ** rng.uniform(0, math.log10(30)))
    v = _direction(rng) * distance
    b = model.replace(part.name, params=params, loc=_translated(part.loc, v))
    volume_delta = math.prod(params) - math.prod(part.params)
    changes = [
        _change("moved", part.name, part.name, distance_mm=_check(distance, DISTANCE_TOL_MM)),
        _change("geometry_changed", part.name, part.name, volume_delta=_check(volume_delta, VOLUME_TOL_MM3)),
    ]
    return Mutation(b, f"{part.name} box {part.params} -> {params}, moved {distance:.6g} mm", changes)


def reexport_inch(model, rng):
    return Mutation(model, "the same model written in inches", unit="INCH")


def reexport_ap242(model, rng):
    return Mutation(model, "the same model written as AP242", schema=AP242)


def reexport_order(model, rng):
    order = [int(i) for i in rng.permutation(len(model.parts))]
    b = dataclasses.replace(model, parts=tuple(model.parts[i] for i in order))
    return Mutation(b, f"the same model with its parts written in order {order}")


# category: (mutation, bases it applies to)
CATEGORIES = {
    "move": (move, ("plate", "rig", "frame")),
    "small_move": (small_move, ("plate", "rig", "frame")),
    "rotate": (rotate, ("plate", "rig", "frame")),
    "hole_radius": (hole, ("plate", "rig", "frame")),
    "add": (add, ("plate", "rig", "frame")),
    "remove": (remove, ("plate", "rig", "frame")),
    "material": (material, ("plate", "rig", "frame")),
    "rename": (rename, ("plate", "rig", "frame")),
    "identical_reordered": (identical_reordered, ("plate", "rig", "frame")),
    "mirror_swap": (mirror_swap, ("plate", "rig", "frame")),
    "symmetric": (symmetric, ("plate", "rig", "frame")),
    "subassembly_move": (subassembly_move, ("rig", "frame")),
    "move_reshape": (move_reshape, ("plate", "rig", "frame")),
    "reexport_inch": (reexport_inch, ("plate", "rig", "frame")),
    "reexport_ap242": (reexport_ap242, ("plate", "rig", "frame")),
    "reexport_order": (reexport_order, ("plate", "rig", "frame")),
}
CATEGORY_NAMES = list(CATEGORIES)


# --- writing cases ------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """Everything a case is made from; writing it needs nothing else."""

    id: str
    category: str
    base: str
    a: Model
    mutation: Mutation
    info: dict

    def expected(self) -> dict:
        m = self.mutation
        pairs = [[n, m.renames.get(n, n)] for n in leaf_names(self.a) if n not in m.unpaired]
        return {
            "id": self.id,
            "category": self.category,
            "base": self.base,
            "description": m.description,
            "generator": GENERATOR_VERSION,
            **self.info,
            "changes": m.changes,
            "pairs": pairs,
        }


def plan(index: int, seed: int) -> Plan:
    category = CATEGORY_NAMES[index % len(CATEGORY_NAMES)]
    mutate, bases = CATEGORIES[category]
    rng = np.random.default_rng([seed, index])
    base = _pick(rng, bases)
    a = BASES[base]()
    mutation = mutate(a, rng)
    return _checked(Plan(f"s{seed}-{index:03d}-{category}", category, base, a, mutation, {"seed": seed, "index": index}))


# Move distances for the detection sweep, mm: from far below the move
# threshold to far above it.
SWEEP_MM = (1e-5, 1e-4, 3e-4, 6e-4, 9e-4, 1.1e-3, 1.5e-3, 3e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
SWEEP_TRIALS = 4


def sweep_plans(seed: int, distances=SWEEP_MM, trials: int = SWEEP_TRIALS) -> list[Plan]:
    """One part moved by each distance, `trials` times with other bases, parts and directions."""
    plans = []
    for i, distance in enumerate(distances):
        for t in range(trials):
            rng = np.random.default_rng([seed, 1_000_000 + i, t])
            base = _pick(rng, BASES)
            a = BASES[base]()
            mutation = _move_by(a, rng, distance, "sweep")
            info = {"seed": seed, "sweep_mm": distance, "trial": t}
            plans.append(_checked(Plan(f"s{seed}-sweep-{i:02d}-{t}", "sweep", base, a, mutation, info)))
    return plans


def _checked(p: Plan) -> Plan:
    check_names(p.a)
    check_names(p.mutation.b)
    return p


def write(p: Plan, folder: Path) -> Path:
    """Write a case folder. expected.json is written last, so a folder that has it is complete."""
    case = folder / p.id
    expected = p.expected()
    marker = case / "expected.json"
    if marker.is_file() and json.loads(marker.read_text()) == expected:
        return case  # cached from an earlier run of the same generator
    case.mkdir(parents=True, exist_ok=True)
    export(build(p.a), case / "a.step", "MM")
    export(build(p.mutation.b), case / "b.step", p.mutation.unit, schema=p.mutation.schema)
    marker.write_text(json.dumps(expected, indent=2) + "\n")
    return case


def generate(folder: str | Path, n: int, seed: int = 0) -> list[Path]:
    return [write(plan(k, seed), Path(folder)) for k in range(n)]


def generate_sweep(folder: str | Path, seed: int = 0) -> list[Path]:
    return [write(p, Path(folder)) for p in sweep_plans(seed)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", help="folder to write case folders into")
    parser.add_argument("--n", type=int, default=200, help="number of cases (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sweep", action="store_true", help="write the move-distance sweep instead")
    args = parser.parse_args()
    folders = generate_sweep(args.out, args.seed) if args.sweep else generate(args.out, args.n, args.seed)
    print(f"{len(folders)} cases in {args.out}")


if __name__ == "__main__":
    main()
