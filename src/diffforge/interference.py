"""Bounding-box interference between placed parts.

A clean merge can still be physically wrong: one branch moves a bracket
into the place where the other adds a bolt. This catches the crude
version of that with boxes, not exact geometry, so it can report parts
that only come close and never proves two parts are clear of each other
beyond their boxes.

Each part is boxed in its principal-axis frame, with the oriented box
the descriptors already measure, placed by the part's world pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from diffforge.descriptors import EIGEN_GAP_TOL
from diffforge.diff import MOVE_TOL_MM
from diffforge.match import Leaf

# Boxes must overlap by more than this along every axis to interfere, so
# faces that touch (a bracket standing on a plate) are not interference.
INTERFERENCE_TOL_MM = MOVE_TOL_MM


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


@dataclass(frozen=True)
class Interference:
    """Two parts of a merge whose boxes overlap, where they did not on either branch."""

    parts: tuple[str, str]  # their names in the merge, sorted


def new_interferences(
    merged: list[Leaf], origins: tuple[tuple[int | None, int | None], ...], ours: list[Leaf], theirs: list[Leaf]
) -> list[Interference]:
    """Overlaps the merge made: pairs that overlap in `merged` but in neither parent.

    origins[i] is merged instance i's instance in ours and in theirs (None
    where that side lacks it). A pair is excused when both parts exist on
    one branch and overlap there too: two parts that touched before the
    merge, or that the branch itself put into each other, are not news.
    """
    names = {leaf.instance_id: leaf.name for leaf in merged}
    before = (overlapping_pairs(ours), overlapping_pairs(theirs))
    found = []
    for p, q in sorted(overlapping_pairs(merged)):
        excused = False
        for side, pairs in enumerate(before):
            a, b = origins[p][side], origins[q][side]
            if a is not None and b is not None and (min(a, b), max(a, b)) in pairs:
                excused = True
        if not excused:
            found.append(Interference(tuple(sorted((names[p], names[q])))))
    return sorted(found, key=lambda i: i.parts)
