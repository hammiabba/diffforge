"""Interference between placed parts.

A clean merge can still be physically wrong: one branch moves a bracket
into the place where the other adds a bolt. Boxes find the candidates
cheaply: each part is boxed in its principal-axis frame, with the
oriented box the descriptors already measure, placed by the part's world
pose. Boxes also overlap where parts only touch or come close, so each
candidate pair is then intersected exactly from the stored B-reps, and
only volume the merge adds beyond what the parts shared on either branch
is reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape

from diffforge.descriptors import EIGEN_GAP_TOL
from diffforge.diff import MOVE_TOL_MM
from diffforge.match import Leaf
from diffforge.store import Repo

# Boxes must overlap by more than this along every axis to interfere, so
# faces that touch (a bracket standing on a plate) are not interference.
INTERFERENCE_TOL_MM = MOVE_TOL_MM
# Two parts interfere when they share more than this volume. Parts that
# only touch share none (the fixtures' bracket on its plate gives exactly
# 0), so this only has to stay above boolean round-off. A cube 0.1 mm on
# a side.
INTERFERENCE_MIN_VOLUME_MM3 = 1e-3


@dataclass(frozen=True)
class Box:
    """An oriented box in world coordinates, mm."""

    centre: np.ndarray  # (3,)
    axes: np.ndarray  # 3x3, one unit axis per column
    half: np.ndarray  # (3,) half extent along each axis


def world_box(leaf: Leaf) -> Box:
    """A box around the placed part, built so it holds the part even where the descriptors are unsure.

    - The descriptors keep the centroid's offset from the box centre, but
      not always its sign (an axis whose sign is weakly fixed keeps only
      the size). So the box is centred on the centroid and grown by the
      offset on each axis, which holds the true box whichever sign is right.
    - When inertia eigenvalues tie (a cylinder), the axes in the tied plane
      are an arbitrary choice, and the stored box dims may come from another
      choice than this instance's frame. In that plane the box is grown to
      the circle around it, which holds the part in any choice.
    """
    pose = np.array(leaf.pose)
    d = leaf.descriptors
    half = np.array(d.obb_dims) / 2 + np.abs(np.array(d.centroid))
    eigenvalues = np.array(d.inertia_eigenvalues)
    # Eigenvalues are in ascending order, so tied axes are neighbours.
    tied = np.diff(eigenvalues) < EIGEN_GAP_TOL * eigenvalues[-1]
    if tied.all():
        # Three tied axes (a cube, a sphere): every orientation is arbitrary.
        half[:] = np.linalg.norm(half)
    elif tied.any():
        i = int(np.flatnonzero(tied)[0])  # axes i and i + 1 tie
        half[i] = half[i + 1] = np.hypot(half[i], half[i + 1])
    return Box(pose[:3, 3], pose[:3, :3], half)


def boxes_overlap(a: Box, b: Box, tol: float = INTERFERENCE_TOL_MM) -> bool:
    """Separating axis test for two oriented boxes.

    Two convex boxes are apart exactly when their projections onto one of
    15 axes do not overlap: the 3 axes of each box and the 9 cross
    products of one box's axes with the other's. They interfere when every
    projection overlaps by more than `tol`.
    """
    candidates = [a.axes[:, i] for i in range(3)] + [b.axes[:, j] for j in range(3)]
    candidates += [np.cross(a.axes[:, i], b.axes[:, j]) for i in range(3) for j in range(3)]
    offset = b.centre - a.centre
    for axis in candidates:
        length = np.linalg.norm(axis)
        if length < 1e-9:
            continue  # parallel axes: the face axes above already cover this direction
        axis = axis / length
        reach_a = float(np.sum(a.half * np.abs(a.axes.T @ axis)))
        reach_b = float(np.sum(b.half * np.abs(b.axes.T @ axis)))
        if abs(float(offset @ axis)) >= reach_a + reach_b - tol:
            return False
    return True


def overlapping_pairs(leaves: list[Leaf]) -> set[tuple[int, int]]:
    """(smaller, larger) instance_id pairs of parts whose boxes overlap.

    Every pair is tested; demo assemblies have tens of parts, so the
    quadratic cost does not matter.
    """
    boxes = {leaf.instance_id: world_box(leaf) for leaf in leaves}
    return {
        (min(p, q), max(p, q)) for p, q in combinations(sorted(boxes), 2) if boxes_overlap(boxes[p], boxes[q])
    }


def placed_shape(repo: Repo, leaf: Leaf) -> TopoDS_Shape:
    """The part's stored B-rep, moved from its definition frame to where the instance sits in the world."""
    trsf = gp_Trsf()
    trsf.SetValues(*(float(v) for v in np.array(leaf.placement)[:3].ravel()))
    return repo.read_shape(repo.read_part(leaf.part_ref).source_ref).Moved(TopLoc_Location(trsf))


def common_volume(a: TopoDS_Shape, b: TopoDS_Shape) -> float:
    """Volume two solids share, mm^3, from an exact boolean intersection."""
    common = BRepAlgoAPI_Common(a, b)
    if not common.IsDone():
        raise ValueError("could not intersect two parts for the interference check")
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(common.Shape(), props)
    return props.Mass()


@dataclass(frozen=True)
class Interference:
    """Two parts of a merge that share more volume than they did on either branch."""

    parts: tuple[str, str]  # their names in the merge, sorted
    volume_mm3: float  # the volume they share in the merge
    branch_volume_mm3: float = 0.0  # the most they share on one branch


def new_interferences(
    repo: Repo,
    merged: list[Leaf],
    origins: tuple[tuple[int | None, int | None], ...],
    ours: list[Leaf],
    theirs: list[Leaf],
) -> list[Interference]:
    """Overlaps the merge made: pairs that share more volume in `merged` than in either parent.

    origins[i] is merged instance i's instance in ours and in theirs (None
    where that side lacks it). Every pair whose boxes overlap in the merge
    is intersected exactly. On a branch the pair shares nothing when one
    part is missing there or their boxes do not overlap there; otherwise
    it is intersected exactly too, since boxes overlap where parts only
    touch or a bolt sits in its hole. A pair is reported when the merge
    volume exceeds the larger branch volume by more than
    INTERFERENCE_MIN_VOLUME_MM3, so parts that already touched, or that a
    branch itself put into each other, are not news, while a bolt the
    merge pushes out of its hole into the plate is.
    """
    by_id = {leaf.instance_id: leaf for leaf in merged}
    sides = (ours, theirs)
    side_by_id = tuple({leaf.instance_id: leaf for leaf in side} for side in sides)
    before = tuple(overlapping_pairs(side) for side in sides)
    found = []
    for p, q in sorted(overlapping_pairs(merged)):
        volume = common_volume(placed_shape(repo, by_id[p]), placed_shape(repo, by_id[q]))
        if volume <= INTERFERENCE_MIN_VOLUME_MM3:
            continue  # no branch can share less than nothing
        branch_volume = 0.0
        for side in range(2):
            a, b = origins[p][side], origins[q][side]
            if a is None or b is None or (min(a, b), max(a, b)) not in before[side]:
                continue
            leaf_a, leaf_b = side_by_id[side][a], side_by_id[side][b]
            branch_volume = max(branch_volume, common_volume(placed_shape(repo, leaf_a), placed_shape(repo, leaf_b)))
        if volume > branch_volume + INTERFERENCE_MIN_VOLUME_MM3:
            names = tuple(sorted((by_id[p].name, by_id[q].name)))
            found.append(Interference(names, volume, branch_volume))
    return sorted(found, key=lambda i: i.parts)
