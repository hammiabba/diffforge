"""Match leaf part instances between two commits.

The matcher derives instance identity across commits; nothing stored says
which instance is which. Output is matched pairs, removed and added
instances, and ambiguous pairs. Classifying what changed is a later step.

Pair cost (all weights are placeholders until Phase 2 calibration, D5):

    cost = W_DESCRIPTOR * descriptor_cost
         + W_POSITION   * min(1, |world centroid a - world centroid b| / assembly size)
         + W_NAME       * (1 if both names are meaningful and differ, else 0)
         + MIRROR_COST  if both handednesses are known and opposite

descriptor_cost is a weighted mean of per-field terms in [0, 1]: 0 when the
field passes the descriptors.mismatches() tolerance, otherwise its largest
relative difference, capped at 1. See descriptor_cost() for the details.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from diffforge.descriptors import ABS_TOL, REL_TOL, Descriptors
from diffforge.store import Repo

W_DESCRIPTOR = 1.0
W_POSITION = 0.5
W_NAME = 0.05  # a hint: never enough to override geometry or position
# Above any dummy cost, so a part and its mirror image are never matched.
MIRROR_COST = 1.0

# Relative weights of the descriptor fields. Face and edge counts are weak:
# kernels split faces differently, so they can only nudge the cost.
FIELD_WEIGHTS = {
    "volume": 1.0,
    "surface_area": 1.0,
    "inertia_eigenvalues": 1.0,
    "obb_dims": 1.0,
    "centroid": 0.5,
    "cylinder_radii": 0.5,
    "face_count": 0.1,
    "edge_count": 0.1,
}


@dataclass(frozen=True)
class Leaf:
    instance_id: int
    name: str
    part_ref: str
    descriptors: Descriptors
    position: tuple[float, float, float]  # world centroid, mm


def leaves(repo: Repo, commit_id: str) -> list[Leaf]:
    """Leaf part instances of a commit, with world centroids."""
    tree = repo.read_tree(repo.read_commit(commit_id).tree)
    world: list[np.ndarray] = []
    parts: dict[str, Descriptors] = {}
    out = []
    for node in tree.nodes:  # depth-first, so a parent's world transform is ready
        local = np.array(node.transform)
        world.append(local if node.parent is None else world[node.parent] @ local)
        if node.part_ref is None:
            continue
        if node.part_ref not in parts:
            parts[node.part_ref] = repo.read_part(node.part_ref).descriptors
        position = world[-1] @ np.append(node.centroid, 1.0)
        out.append(Leaf(node.instance_id, node.name, node.part_ref, parts[node.part_ref], tuple(position[:3])))
    return out


def descriptor_cost(a: Descriptors, b: Descriptors) -> float:
    """Shape difference in [0, 1], plus MIRROR_COST for a known mirror pair."""
    degenerate = a.inertia_degenerate or b.inertia_degenerate
    size = max(max(a.obb_dims), max(b.obb_dims))
    total = weights = 0.0
    for name, weight in FIELD_WEIGHTS.items():
        x, y = getattr(a, name), getattr(b, name)
        if name in ("obb_dims", "centroid") and degenerate:
            continue  # these depend on an arbitrary axis choice
        if name == "cylinder_radii":
            term = _radii_distance(x, y)
        elif name in ("face_count", "edge_count"):
            term = 0.0 if x == y else min(1.0, abs(x - y) / max(x, y))
        elif name == "centroid":
            # Offsets sit near zero, so scale by the part's size instead.
            term = _relative_term(x, y, scale=size)
        else:
            term = _relative_term(x, y)
        total += weight * term
        weights += weight
    cost = total / weights
    if a.handedness is not None and b.handedness is not None and a.handedness != b.handedness:
        cost += MIRROR_COST
    return cost


def pair_cost(a: Leaf, b: Leaf, assembly_size: float) -> float:
    distance = float(np.linalg.norm(np.subtract(a.position, b.position)))
    names_differ = _meaningful(a.name) and _meaningful(b.name) and a.name != b.name
    return (
        W_DESCRIPTOR * descriptor_cost(a.descriptors, b.descriptors)
        + W_POSITION * min(1.0, distance / assembly_size)
        + W_NAME * float(names_differ)
    )


def assembly_size(before: list[Leaf], after: list[Leaf]) -> float:
    """Length that normalizes position distances: the spread of all world
    centroids, or the largest part if that is bigger (one-part assemblies)."""
    everything = before + after
    positions = np.array([leaf.position for leaf in everything])
    spread = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
    largest = max(max(leaf.descriptors.obb_dims) for leaf in everything)
    return max(spread, largest)


def _meaningful(name: str) -> bool:
    # Empty names, and the STEP entity numbers OCC substitutes for missing
    # names ('8', '16'), say nothing about identity.
    return bool(name.strip()) and not name.strip().isdigit()


def _relative_term(x, y, scale: float | None = None) -> float:
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    if np.allclose(x, y, rtol=REL_TOL, atol=ABS_TOL):
        return 0.0
    if scale is None:
        scale = np.maximum(np.abs(x), np.abs(y))
    return float(min(1.0, np.max(np.abs(x - y) / scale)))


def _radii_distance(x: tuple[float, ...], y: tuple[float, ...]) -> float:
    """Jaccard distance between the sets of distinct radii.

    One radius per face would make a cylinder split into two half faces by
    one kernel look different from the same cylinder as one face.
    """
    a, b = _unique(x), _unique(y)
    if not a and not b:
        return 0.0
    common = sum(1 for r in a if any(np.isclose(r, s, rtol=REL_TOL, atol=ABS_TOL) for s in b))
    return 1.0 - common / (len(a) + len(b) - common)


def _unique(radii: tuple[float, ...]) -> list[float]:
    out: list[float] = []
    for r in sorted(radii):
        if not out or not np.isclose(r, out[-1], rtol=REL_TOL, atol=ABS_TOL):
            out.append(r)
    return out
