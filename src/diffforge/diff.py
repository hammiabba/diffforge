"""Semantic diff between two commits: a list of per-attribute ChangeRecords (D6).

The matcher decides which instance is which; this module only says what
changed about each matched pair. A part that moved and was reshaped gives
two records, never one "modified" flag.

Subassemblies (D4) are matched across commits by the leaves they hold,
never by name, so a regrouped or flattened export still lines up. A
matched leaf whose parent subassembly is not the partner of its old
parent gives a restructured record, one per changed grouping.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from diffforge.descriptors import ABS_TOL, REL_TOL, mismatches, unique_radii
from diffforge.match import Leaf, leaves, match, meaningful_name, padded_assignment, world_transforms
from diffforge.model import ChangeRecord, Tree
from diffforge.pose import placement_rotation_deg, rotation_deg
from diffforge.store import Repo

# Placeholders until Phase 2 calibration (D5).
MOVE_TOL_MM = 1e-3
ROTATION_TOL_DEG = 1e-2

# Face and edge counts are a weak signal: kernels split faces differently,
# so they never decide "changed" on their own.
WEAK_FIELDS = {"face_count", "edge_count"}

# Two subassemblies are the same one when more than half of the matched
# leaves either holds are shared (Jaccard overlap above this).
MIN_SUBASSEMBLY_OVERLAP = 0.5


def diff(repo: Repo, commit_a: str, commit_b: str) -> list[ChangeRecord]:
    before = {leaf.instance_id: leaf for leaf in leaves(repo, commit_a)}
    after = {leaf.instance_id: leaf for leaf in leaves(repo, commit_b)}
    result = match(list(before.values()), list(after.values()))
    tree_a = hierarchy(repo.read_tree(repo.read_commit(commit_a).tree))
    tree_b = hierarchy(repo.read_tree(repo.read_commit(commit_b).tree))
    # Only trusted pairs: an ambiguous pick says nothing about grouping.
    pairs = {p.before: p.after for p in result.matched}
    subassemblies = match_subassemblies(tree_a, tree_b, pairs)

    records: list[ChangeRecord] = []
    for pair in result.matched:
        records += _pair_records(before[pair.before], after[pair.after])
    # An ambiguous pick is not trusted, so it gets no attribute records:
    # only the candidates it was torn between.
    for pair in result.ambiguous:
        detail = {
            "candidates_before": sorted({pair.before, *pair.other_before}),
            "candidates_after": sorted({pair.after, *pair.other_after}),
        }
        records.append(ChangeRecord("ambiguous", pair.before, pair.after, detail))
    records += [ChangeRecord("removed", i, None, {"name": before[i].name}) for i in result.removed]
    records += [ChangeRecord("added", None, i, {"name": after[i].name}) for i in result.added]
    records += _restructured(tree_a, tree_b, pairs, subassemblies)
    return records


@dataclass(frozen=True)
class Hierarchy:
    """The subassembly structure of one commit."""

    tree: Tree
    world: list[np.ndarray]  # world transform per instance_id
    # Leaf instance_ids anywhere below each subassembly (roots included).
    leaves_under: dict[int, frozenset[int]]

    def name(self, instance_id: int | None) -> str | None:
        return None if instance_id is None else self.tree.nodes[instance_id].name


def hierarchy(tree: Tree) -> Hierarchy:
    under: dict[int, set[int]] = {}
    # Depth-first order puts children after their parent, so walking it
    # backwards finishes every child before its parent.
    for node in reversed(tree.nodes):
        if node.part_ref is None:
            under[node.instance_id] = set().union(
                *({c} if tree.nodes[c].part_ref is not None else under[c] for c in node.children)
            )
    return Hierarchy(tree, world_transforms(tree), {k: frozenset(v) for k, v in under.items()})


def match_subassemblies(a: Hierarchy, b: Hierarchy, pairs: dict[int, int]) -> dict[int, int]:
    """{subassembly in A: subassembly in B}, matched by the matched leaves they hold.

    Names are not used: exporters rename and regroup. Each side's
    subassembly is reduced to its matched leaves, mapped into B's ids; the
    cost of a pair is 1 - Jaccard overlap, and a padded assignment (as in
    D1) keeps a pair only when the overlap is above MIN_SUBASSEMBLY_OVERLAP.
    A subassembly with no matched leaves matches nothing.
    """
    matched_after = set(pairs.values())
    held_a = {s: {pairs[x] for x in leaves if x in pairs} for s, leaves in sorted(a.leaves_under.items())}
    held_b = {s: leaves & matched_after for s, leaves in sorted(b.leaves_under.items())}
    held_a = {s: x for s, x in held_a.items() if x}
    held_b = {s: x for s, x in held_b.items() if x}
    if not held_a or not held_b:
        return {}
    ids_a, ids_b = list(held_a), list(held_b)
    cost = np.array([[1.0 - len(held_a[s] & held_b[t]) / len(held_a[s] | held_b[t]) for t in ids_b] for s in ids_a])
    return {ids_a[i]: ids_b[j] for i, j in padded_assignment(cost, 1.0 - MIN_SUBASSEMBLY_OVERLAP)}


def _restructured(a: Hierarchy, b: Hierarchy, pairs: dict[int, int], subassemblies: dict[int, int]) -> list[ChangeRecord]:
    """One record per (old parent, new parent) grouping that changed.

    A matched leaf is regrouped when its parent in B is not the partner of
    its parent in A: moved into another subassembly, out to the top level,
    or its subassembly dissolved (flattened export) or newly created.
    """
    moved: dict[tuple[int | None, int | None], list[tuple[int, int]]] = defaultdict(list)
    for x, y in pairs.items():
        parent_a, parent_b = a.tree.nodes[x].parent, b.tree.nodes[y].parent
        # A parentless leaf (a free shape) has no subassembly to compare.
        partner = None if parent_a is None else subassemblies.get(parent_a, -1)
        if partner != parent_b:
            moved[(parent_a, parent_b)].append((x, y))
    records = []
    for (parent_a, parent_b), leaves in sorted(moved.items(), key=lambda item: item[1]):
        detail = {
            "parent_before": a.name(parent_a),
            "parent_after": b.name(parent_b),
            "parts_before": sorted(x for x, _ in leaves),
            "parts_after": sorted(y for _, y in leaves),
        }
        records.append(ChangeRecord("restructured", parent_a, parent_b, detail))
    return records


def _pair_records(a: Leaf, b: Leaf) -> list[ChangeRecord]:
    """Records for the attributes that differ between two matched instances."""
    records = []
    differences = _geometry_differences(a, b)
    distance, direction, rotation = _motion(a, b, reshaped=bool(differences))
    if distance > MOVE_TOL_MM or (rotation is not None and rotation > ROTATION_TOL_DEG):
        # Say which frame the motion was measured in, so a reader knows
        # whether it rests on the definition-frame assumption (see _motion).
        basis = "definition_frame" if differences else "canonical_pose"
        detail = {"distance_mm": distance, "direction": direction, "rotation_deg": rotation, "basis": basis}
        records.append(ChangeRecord("moved", a.instance_id, b.instance_id, detail))
    if differences:
        records.append(ChangeRecord("geometry_changed", a.instance_id, b.instance_id, _geometry_detail(a, b, differences)))
    # Empty names and OCC's numeric fallbacks ('8') are not real names.
    if meaningful_name(a.name) and meaningful_name(b.name) and a.name != b.name:
        records.append(ChangeRecord("renamed", a.instance_id, b.instance_id, {"before": a.name, "after": b.name}))
    if (a.material, a.has_density) != (b.material, b.has_density):
        detail = {
            "before": {"name": a.material, "has_density": a.has_density},
            "after": {"name": b.material, "has_density": b.has_density},
        }
        records.append(ChangeRecord("material_changed", a.instance_id, b.instance_id, detail))
    return records


def _geometry_detail(a: Leaf, b: Leaf, differences: list[str]) -> dict:
    da, db = a.descriptors, b.descriptors
    before, after = unique_radii(da.cylinder_radii), unique_radii(db.cylinder_radii)
    return {
        "fields": differences,
        "volume_delta": db.volume - da.volume,
        "area_delta": db.surface_area - da.surface_area,
        # Distinct radii only: which cylindrical face became which is not
        # tracked (face-level hole matching is a stretch goal).
        "cylinder_radii": {"removed": _missing(before, after), "added": _missing(after, before)},
    }


def _missing(radii: list[float], other: list[float]) -> list[float]:
    """Radii in `radii` with no match in `other`."""
    return [r for r in radii if not any(np.isclose(r, s, rtol=REL_TOL, atol=ABS_TOL) for s in other)]


def _geometry_differences(a: Leaf, b: Leaf) -> list[str]:
    return [name for name in mismatches(a.descriptors, b.descriptors) if name not in WEAK_FIELDS]


def _motion(a: Leaf, b: Leaf, reshaped: bool) -> tuple[float, tuple | None, float | None]:
    """Translation distance, unit direction and rotation between two instances.

    Unchanged shape: compare canonical world poses, so a re-export drawn
    along other axes, or a cylinder spun about its own axis, is not a move.
    Changed shape: the centroid and principal axes move with the geometry
    (a bigger hole shifts the centroid, a taller block can reorder its
    axes), so compare the placements of the definition frame instead. That
    assumes an edited part keeps its definition frame, as it does within
    one CAD tool.
    """
    if reshaped:
        pa, pb = np.array(a.placement), np.array(b.placement)
        rotation = placement_rotation_deg(pa, pb)
    else:
        pa, pb = np.array(a.pose), np.array(b.pose)
        # An axis counts as ambiguous if either side's descriptors say so.
        flags = tuple(x or y for x, y in zip(a.descriptors.axis_sign_ambiguous, b.descriptors.axis_sign_ambiguous))
        rotation = rotation_deg(pa, pb, dataclasses.replace(a.descriptors, axis_sign_ambiguous=flags))
    delta = pb[:3, 3] - pa[:3, 3]
    distance = float(np.linalg.norm(delta))
    direction = tuple(float(v) for v in delta / distance) if distance > MOVE_TOL_MM else None
    return distance, direction, rotation
