"""Semantic diff between two commits: a list of per-attribute ChangeRecords (D6).

The matcher decides which instance is which; this module only says what
changed about each matched pair. A part that moved and was reshaped gives
two records, never one "modified" flag.

Subassemblies (D4) are matched across commits by the leaves they hold,
never by name, so a regrouped or flattened export still lines up. A
matched leaf whose parent subassembly is not the partner of its old
parent gives a restructured record, one per changed grouping.

Moves roll up (D4): a subassembly whose parts all moved together gives
one moved record and its parts none. If its parts disagree but some
moved with the subassembly's own placement, that is the subassembly's
move, and each part that moved differently is reported relative to it.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from diffforge.descriptors import ABS_TOL, REL_TOL, mismatches, unique_radii
from diffforge.match import Leaf, MatchResult, leaves, match, meaningful_name, padded_assignment, world_transforms
from diffforge.model import ChangeRecord, Tree
from diffforge.pose import placement_rotation_deg, rotation_angle_deg, rotation_deg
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
    return compare(repo, commit_a, commit_b).records


@dataclass(frozen=True)
class Comparison:
    """A diff's records and what they were derived from; merge works from all of it."""

    records: list[ChangeRecord]
    matching: MatchResult
    before: dict[int, Leaf]  # leaves of A by instance_id
    after: dict[int, Leaf]  # leaves of B by instance_id
    tree_a: Hierarchy
    tree_b: Hierarchy
    subassemblies: SubassemblyMatch


def compare(repo: Repo, commit_a: str, commit_b: str) -> Comparison:
    before = {leaf.instance_id: leaf for leaf in leaves(repo, commit_a)}
    after = {leaf.instance_id: leaf for leaf in leaves(repo, commit_b)}
    result = match(list(before.values()), list(after.values()))
    tree_a = hierarchy(repo.read_tree(repo.read_commit(commit_a).tree))
    tree_b = hierarchy(repo.read_tree(repo.read_commit(commit_b).tree))
    # Only trusted pairs: an ambiguous pick says nothing about grouping.
    pairs = {p.before: p.after for p in result.matched}
    grouping = match_subassemblies(tree_a, tree_b, pairs)
    records = _records(tree_a, tree_b, before, after, result, grouping)
    return Comparison(records, result, before, after, tree_a, tree_b, grouping)


def _records(tree_a, tree_b, before, after, result: MatchResult, grouping: SubassemblyMatch) -> list[ChangeRecord]:
    pairs = {p.before: p.after for p in result.matched}
    subassemblies = grouping.pairs
    differences = {p.before: _geometry_differences(before[p.before], after[p.after]) for p in result.matched}
    rollup = _MoveRollup(tree_a, tree_b, before, after, pairs, subassemblies, differences)
    records: list[ChangeRecord] = list(rollup.subassembly_records)
    for pair in result.matched:
        a, b = before[pair.before], after[pair.after]
        if pair.before in rollup.leaf_records:
            records.append(rollup.leaf_records[pair.before])
        records += _attribute_records(a, b, differences[pair.before])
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
    records += [_ambiguous_subassemblies(tree_a, tree_b, tie) for tie in grouping.ambiguous]
    records += _restructured(tree_a, tree_b, pairs, grouping)
    records += _subassembly_renames(tree_a, tree_b, grouping)
    return records


def _subassembly_renames(a: Hierarchy, b: Hierarchy, grouping: SubassemblyMatch) -> list[ChangeRecord]:
    """A renamed record for each matched subassembly whose name changed, as for parts.

    Subassemblies are matched by the parts they hold (D4), never by name,
    so a new name is a change to report, not a reason to stop matching.
    """
    records = []
    for s, t in sorted(grouping.pairs.items()):
        before, after = a.name(s), b.name(t)
        if meaningful_name(before) and meaningful_name(after) and before != after:
            detail = {
                "before": before,
                "after": after,
                "subassembly": {
                    "name": after,
                    "parts_before": sorted(a.leaves_under[s]),
                    "parts_after": sorted(b.leaves_under[t]),
                },
            }
            records.append(ChangeRecord("renamed", s, t, detail))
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

    def depth(self, instance_id: int) -> int:
        """Number of ancestors: 0 for a root."""
        depth, node = 0, self.tree.nodes[instance_id].parent
        while node is not None:
            depth, node = depth + 1, self.tree.nodes[node].parent
        return depth


def hierarchy(tree: Tree) -> Hierarchy:
    under: dict[int, set[int]] = {}
    # Depth-first order puts children after their parent, so walking it
    # backwards finishes every child before its parent.
    for node in reversed(tree.nodes):
        if node.part_ref is None:
            under[node.instance_id] = set().union(
                *({c} if tree.nodes[c].part_ref is not None else under[c] for c in node.children)
            )
    return Hierarchy(tree, world_transforms(tree.nodes), {k: frozenset(v) for k, v in under.items()})


@dataclass(frozen=True)
class SubassemblyTie:
    """Subassemblies that hold the same parts as well as each other: no pick is trusted."""

    before: tuple[int, ...]  # candidate instance_ids in A, outermost first
    after: tuple[int, ...]  # and in B
    parts_before: tuple[int, ...]  # the matched leaves they hold
    parts_after: tuple[int, ...]


@dataclass(frozen=True)
class SubassemblyMatch:
    pairs: dict[int, int]  # subassembly in A -> subassembly in B
    ambiguous: tuple[SubassemblyTie, ...] = ()


def match_subassemblies(a: Hierarchy, b: Hierarchy, pairs: dict[int, int]) -> SubassemblyMatch:
    """Subassemblies of A and B, matched by the matched leaves they hold.

    Names are not used: exporters rename and regroup. Each side's
    subassembly is reduced to its matched leaves, mapped into B's ids; the
    cost of a pair is 1 - Jaccard overlap, and a padded assignment (as in
    D1) keeps a pair only when the overlap is above MIN_SUBASSEMBLY_OVERLAP.
    A subassembly with no matched leaves matches nothing.

    Subassemblies on one side that hold the same leaves are nested in each
    other (a wrapper with nothing else in it), so overlap can't tell them
    apart. They are matched as one chain, and a chain pairs with a chain
    of the same length outermost to outermost, by nesting depth. A chain
    that gained or lost a level, or two chains that tie for one partner,
    have no pick that the structure supports; instance-id order would
    decide, and it differs between platforms, so they are reported as a
    SubassemblyTie and left unmatched.
    """
    matched_after = set(pairs.values())
    chains_a = _chains(a, {s: frozenset(pairs[x] for x in leaves if x in pairs) for s, leaves in a.leaves_under.items()})
    chains_b = _chains(b, {s: leaves & matched_after for s, leaves in b.leaves_under.items()})
    if not chains_a or not chains_b:
        return SubassemblyMatch({})
    sets_a, sets_b = sorted(chains_a, key=sorted), sorted(chains_b, key=sorted)
    cost = np.array([[1.0 - len(x & y) / len(x | y) for y in sets_b] for x in sets_a])
    limit = 1.0 - MIN_SUBASSEMBLY_OVERLAP

    matched, ties = {}, []
    for i, j in padded_assignment(cost, limit):
        # Another partner that fits exactly as well, on either side, is a tie.
        rivals_b = [k for k in range(len(sets_b)) if k != j and cost[i, k] <= cost[i, j] + TIE_TOL]
        rivals_a = [k for k in range(len(sets_a)) if k != i and cost[k, j] <= cost[i, j] + TIE_TOL]
        chain_a, chain_b = chains_a[sets_a[i]], chains_b[sets_b[j]]
        if rivals_a or rivals_b or len(chain_a) != len(chain_b):
            before = [s for k in [i, *rivals_a] for s in chains_a[sets_a[k]]]
            after = [t for k in [j, *rivals_b] for t in chains_b[sets_b[k]]]
            parts_a = {x for x, y in pairs.items() if y in sets_a[i]}
            ties.append(SubassemblyTie(tuple(before), tuple(after), tuple(sorted(parts_a)), tuple(sorted(sets_b[j]))))
        else:
            matched.update(zip(chain_a, chain_b))
    ties.sort(key=lambda tie: tie.parts_after)
    return SubassemblyMatch(matched, tuple(ties))


# Overlaps are ratios of small integers; anything closer than this is equal.
TIE_TOL = 1e-9


def _chains(h: Hierarchy, held: dict[int, frozenset[int]]) -> dict[frozenset[int], list[int]]:
    """Subassemblies grouped by the leaves they hold, outermost first.

    Two subassemblies holding the same leaves are always nested, since a
    leaf has one parent, so sorting a group by depth gives its chain.
    """
    chains: dict[frozenset[int], list[int]] = defaultdict(list)
    for s, leaves in held.items():
        if leaves:
            chains[frozenset(leaves)].append(s)
    return {k: sorted(v, key=h.depth) for k, v in chains.items()}


def _ambiguous_subassemblies(a: Hierarchy, b: Hierarchy, tie: SubassemblyTie) -> ChangeRecord:
    detail = {
        "candidates_before": list(tie.before),
        "candidates_after": list(tie.after),
        "subassembly": {
            "names_before": [a.name(s) for s in tie.before],
            "names_after": [b.name(t) for t in tie.after],
            "parts_before": list(tie.parts_before),
            "parts_after": list(tie.parts_after),
        },
    }
    # No pick to name: the refs are the outermost candidate on each side.
    return ChangeRecord("ambiguous", tie.before[0], tie.after[0], detail)


def _restructured(a: Hierarchy, b: Hierarchy, pairs: dict[int, int], grouping: SubassemblyMatch) -> list[ChangeRecord]:
    """One record per (old parent, new parent) grouping that changed.

    A matched leaf is regrouped when its parent in B is not the partner of
    its parent in A: moved into another subassembly, out to the top level,
    or its subassembly dissolved (flattened export) or newly created. A
    leaf whose parent is in a subassembly tie is not judged: the tie's
    ambiguous record stands for it.
    """
    subassemblies = grouping.pairs
    tied_a = {s for tie in grouping.ambiguous for s in tie.before}
    tied_b = {t for tie in grouping.ambiguous for t in tie.after}
    moved: dict[tuple[int | None, int | None], list[tuple[int, int]]] = defaultdict(list)
    for x, y in pairs.items():
        parent_a, parent_b = a.tree.nodes[x].parent, b.tree.nodes[y].parent
        if parent_a in tied_a or parent_b in tied_b:
            continue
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
    """Records for the attributes that differ between two matched instances, judged on their own."""
    differences = _geometry_differences(a, b)
    move = _move_record(a, b, differences)
    return ([move] if move else []) + _attribute_records(a, b, differences)


def _move_record(a: Leaf, b: Leaf, differences: list[str], relative: _Reference | None = None) -> ChangeRecord | None:
    """A moved record if b is not where a is, after the reference motion (none: world)."""
    world = _world_motion(a, b, reshaped=bool(differences))
    if relative is not None:
        a = _moved_by(relative.motion, a)
    distance, direction, rotation = _motion(a, b, reshaped=bool(differences))
    if not _is_move(distance, rotation):
        return None
    # Say which frame the motion was measured in, so a reader knows
    # whether it rests on the definition-frame assumption (see _motion).
    basis = "definition_frame" if differences else "canonical_pose"
    detail = {"distance_mm": distance, "direction": direction, "rotation_deg": rotation, "basis": basis}
    detail["relative_to"] = None
    detail["motion"] = _tuple(world)
    if relative is not None:
        detail["direction"] = relative.local_direction(direction)
        detail["relative_to"] = relative.describe()
    return ChangeRecord("moved", a.instance_id, b.instance_id, detail)


def _is_move(distance: float, rotation: float | None) -> bool:
    return distance > MOVE_TOL_MM or (rotation is not None and rotation > ROTATION_TOL_DEG)


def _attribute_records(a: Leaf, b: Leaf, differences: list[str]) -> list[ChangeRecord]:
    """Records for the attributes other than placement."""
    records = []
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


@dataclass(frozen=True)
class _Reference:
    """A subassembly move already reported, that the parts below it are judged against."""

    motion: np.ndarray  # 4x4 world motion: after = motion @ before
    before: int  # the subassembly's instance_id in A
    after: int  # and in B
    name: str
    rotation_after: np.ndarray  # 3x3 world rotation of the subassembly in B

    def local_direction(self, direction):
        """A world unit vector in the subassembly's own axes, so "+X" means its X."""
        if direction is None:
            return None
        return tuple(float(v) for v in self.rotation_after.T @ np.asarray(direction))

    def describe(self) -> dict:
        return {"before": self.before, "after": self.after, "name": self.name}


class _MoveRollup:
    """Moved records with subassembly roll-up (D4).

    Walks the matched subassemblies from the top down, nested by A's
    tree. Each subassembly and part is judged against the motion of the
    nearest enclosing subassembly that was reported as moved (none at the
    top, so a part on its own is judged in world coordinates, as before):

    - A subassembly with at least two matched parts that all fit one
      rigid motion gives one moved record if that motion differs from the
      reference, and nothing below it does.
    - Otherwise, if some of its parts fit the subassembly's own placement
      change, that is its move: one record, and the parts that did not
      follow are reported relative to it. If none fit, the placement
      change moved nothing visible and is not reported.

    A subassembly's distance is that of the mean centroid of its parts;
    relative moves give the direction in the parent subassembly's axes.
    """

    def __init__(self, a: Hierarchy, b: Hierarchy, before, after, pairs, subassemblies, differences):
        self.a, self.b = a, b
        self.before, self.after = before, after
        self.pairs, self.subassemblies, self.differences = pairs, subassemblies, differences
        self.subassembly_records: list[ChangeRecord] = []
        self.leaf_records: dict[int, ChangeRecord] = {}

        # Matched leaves inside each matched subassembly on both sides.
        self.group_leaves = {
            s: [x for x in sorted(a.leaves_under[s]) if x in pairs and pairs[x] in b.leaves_under[t]]
            for s, t in subassemblies.items()
        }
        children: dict[int | None, list[int]] = defaultdict(list)
        for s in sorted(subassemblies):
            children[self._enclosing(a.tree.nodes[s].parent)].append(s)
        home: dict[int | None, list[int]] = defaultdict(list)
        for x in sorted(pairs):
            home[self._home(x)].append(x)
        self.children, self.home = children, home
        self._visit(None, np.eye(4), None)

    def _enclosing(self, node: int | None) -> int | None:
        """Nearest matched subassembly at or above `node` in A."""
        while node is not None and node not in self.subassemblies:
            node = self.a.tree.nodes[node].parent
        return node

    def _home(self, x: int) -> int | None:
        """Deepest matched subassembly that holds leaf x on both sides."""
        node = self.a.tree.nodes[x].parent
        while node is not None:
            if node in self.subassemblies and x in self.group_leaves[node]:
                return node
            node = self.a.tree.nodes[node].parent
        return None

    def _visit(self, group: int | None, motion: np.ndarray, reference: _Reference | None) -> None:
        for s in self.children[group]:
            self._subassembly(s, motion, reference)
        for x in self.home[group]:
            a, b = self.before[x], self.after[self.pairs[x]]
            record = _move_record(a, b, self.differences[x], reference)
            if record is not None:
                self.leaf_records[x] = record

    def _subassembly(self, s: int, motion: np.ndarray, reference: _Reference | None) -> None:
        t = self.subassemblies[s]
        xs = self.group_leaves[s]
        own = self.b.world[t] @ np.linalg.inv(self.a.world[s])
        if len(xs) < 2:
            # One part is its own move; there is nothing to roll up.
            self._visit(s, motion, reference)
            return
        common = self._common_motion(xs, [motion, own, *self._leaf_motions(xs)])
        if common is not None:
            basis = "parts"
        elif any(self._fits(own, x) for x in xs):
            common, basis = own, "subassembly_frame"
        else:
            self._visit(s, motion, reference)
            return
        centre = np.mean([self.before[x].position for x in xs], axis=0)
        distance, direction, rotation = _relative_motion(motion, common, centre)
        if not _is_move(distance, rotation):
            self._visit(s, motion, reference)
            return
        if reference is not None:
            direction = reference.local_direction(direction)
        detail = {
            "distance_mm": distance,
            "direction": direction,
            "rotation_deg": rotation,
            "basis": basis,
            "relative_to": None if reference is None else reference.describe(),
            "subassembly": {
                "name": self.b.name(t),
                "parts_before": xs,
                "parts_after": sorted(self.pairs[x] for x in xs),
            },
            "motion": _tuple(common),
        }
        self.subassembly_records.append(ChangeRecord("moved", s, t, detail))
        self._visit(s, common, _Reference(common, s, t, self.b.name(t), self.b.world[t][:3, :3]))

    def _leaf_motions(self, xs: list[int]) -> list[np.ndarray]:
        """Each part's own world motion, by placement and by canonical pose."""
        out = []
        for x in xs:
            a, b = self.before[x], self.after[self.pairs[x]]
            out.append(np.array(b.placement) @ np.linalg.inv(np.array(a.placement)))
            out.append(np.array(b.pose) @ np.linalg.inv(np.array(a.pose)))
        return out

    def _common_motion(self, xs: list[int], candidates: list[np.ndarray]) -> np.ndarray | None:
        """The first candidate motion that every part in xs fits, or None."""
        return next((m for m in candidates if all(self._fits(m, x) for x in xs)), None)

    def _fits(self, motion: np.ndarray, x: int) -> bool:
        """Whether part x after is where `motion` takes it from before, within the move tolerances."""
        a, b = _moved_by(motion, self.before[x]), self.after[self.pairs[x]]
        distance, _, rotation = _motion(a, b, reshaped=bool(self.differences[x]))
        return not _is_move(distance, rotation)


def _world_motion(a: Leaf, b: Leaf, reshaped: bool) -> np.ndarray:
    """The world motion taking a to b: after = motion @ before.

    Measured on the same frames as _motion: canonical poses, or the
    definition frames when the shape changed. For a symmetric part this is
    one of several motions that look the same.
    """
    if reshaped:
        return np.array(b.placement) @ np.linalg.inv(np.array(a.placement))
    return np.array(b.pose) @ np.linalg.inv(np.array(a.pose))


def _moved_by(motion: np.ndarray, leaf: Leaf) -> Leaf:
    """The leaf carried along by a world motion."""
    pose = motion @ np.array(leaf.pose)
    placement = motion @ np.array(leaf.placement)
    return dataclasses.replace(leaf, pose=_tuple(pose), placement=_tuple(placement))


def _relative_motion(reference: np.ndarray, motion: np.ndarray, point: np.ndarray) -> tuple[float, tuple | None, float]:
    """Distance, world direction and rotation of `motion` beyond `reference`, measured at `point`."""
    p = np.append(point, 1.0)
    delta = (motion @ p)[:3] - (reference @ p)[:3]
    distance = float(np.linalg.norm(delta))
    direction = tuple(float(v) for v in delta / distance) if distance > MOVE_TOL_MM else None
    rotation = rotation_angle_deg(reference[:3, :3].T @ motion[:3, :3])
    return distance, direction, rotation


def _tuple(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in matrix)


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
