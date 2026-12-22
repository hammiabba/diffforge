"""Semantic diff between two commits: a list of per-attribute ChangeRecords (D6).

The matcher decides which instance is which; this module only says what
changed about each matched pair. A part that moved and was reshaped gives
two records, never one "modified" flag. No subassembly roll-up yet (D4
roll-up is Phase 2), so a moved subassembly gives one record per part.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from diffforge.descriptors import ABS_TOL, REL_TOL, mismatches, unique_radii
from diffforge.match import Leaf, leaves, match, meaningful_name
from diffforge.model import ChangeRecord
from diffforge.pose import placement_rotation_deg, rotation_deg
from diffforge.store import Repo

# Placeholders until Phase 2 calibration (D5).
MOVE_TOL_MM = 1e-3
ROTATION_TOL_DEG = 1e-2

# Face and edge counts are a weak signal: kernels split faces differently,
# so they never decide "changed" on their own.
WEAK_FIELDS = {"face_count", "edge_count"}


def diff(repo: Repo, commit_a: str, commit_b: str) -> list[ChangeRecord]:
    before = {leaf.instance_id: leaf for leaf in leaves(repo, commit_a)}
    after = {leaf.instance_id: leaf for leaf in leaves(repo, commit_b)}
    result = match(list(before.values()), list(after.values()))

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
