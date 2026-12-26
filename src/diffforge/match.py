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

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from diffforge.descriptors import ABS_TOL, AXIS_DEPENDENT_FIELDS, REL_TOL, Descriptors, compared_fields, unique_radii
from diffforge.model import AssemblyNode
from diffforge.store import Repo

# D1: a pair costing this much or more is reported as removed + added.
# Placeholder until Phase 2 calibration; unrelated parts in the fixtures
# cost 0.67 or more, a part moved across the whole assembly costs 0.5.
MAX_PAIR_COST = 0.6
# If another assignment costs at most this much more than the chosen one,
# the pick is not trusted and the pairs involved are reported ambiguous.
# Placeholder until Phase 2 calibration; in the fixtures, swapping two
# stacked shims that differ by 1% costs 0.0006 more or less than keeping
# them, while the same swap compared against an unchanged copy costs 0.025.
AMBIGUITY_MARGIN = 0.01
# Instances of the same PartRecord can only be told apart by position, so
# for them a pairing is ambiguous when another pairing's total world-centroid
# displacement is at most this many mm more. Compared in mm, not as a
# normalized cost: dividing by the assembly size made a 20 mm difference
# between pairings of a rail moved 1000 mm look like a tie. Placeholder
# until calibration, set to the move threshold (diff.MOVE_TOL_MM): pairings
# whose totals differ by less than the smallest reported move can't be told
# apart.
AMBIGUITY_DISPLACEMENT_MM = 1e-3
# Stands in for "never pair these" in the padded matrix; scipy needs a
# finite value.
FORBIDDEN = 1e9

W_DESCRIPTOR = 1.0
W_POSITION = 0.5
W_NAME = 0.05  # a hint: never enough to override geometry or position
# Above any dummy cost, so a part and its mirror image are never matched.
MIRROR_COST = 1.0
assert MIRROR_COST > MAX_PAIR_COST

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
    pose: tuple[tuple[float, ...], ...]  # 4x4 world pose of the canonical frame, mm
    # 4x4 world transform of the instance's definition frame, as exported.
    placement: tuple[tuple[float, ...], ...] | None = None
    material: str | None = None
    has_density: bool = False

    @property
    def position(self) -> tuple[float, float, float]:
        """World centroid, mm."""
        return tuple(row[3] for row in self.pose[:3])


@dataclass(frozen=True)
class Pair:
    before: int  # instance_id in the first commit
    after: int  # instance_id in the second commit
    cost: float
    # For an ambiguous pair: the other instances that fit nearly as well.
    other_after: tuple[int, ...] = ()
    other_before: tuple[int, ...] = ()


@dataclass(frozen=True)
class MatchResult:
    matched: tuple[Pair, ...]
    removed: tuple[int, ...]  # instance_ids in the first commit
    added: tuple[int, ...]  # instance_ids in the second commit
    ambiguous: tuple[Pair, ...] = ()


def match(before: list[Leaf], after: list[Leaf]) -> MatchResult:
    if not before or not after:
        return MatchResult((), tuple(b.instance_id for b in before), tuple(a.instance_id for a in after))
    size = assembly_size(before, after)
    identical, rest_before, rest_after = _match_identical(before, after, size)
    pairs, removed, added = _assign(rest_before, rest_after, size)
    pairs = identical + pairs
    unsure = _ambiguous(pairs, removed, added, before, after, size)
    ambiguous = [
        dataclasses.replace(p, other_after=tuple(sorted(unsure[i][0])), other_before=tuple(sorted(unsure[i][1])))
        for i, p in enumerate(pairs)
        if i in unsure
    ]
    by_before = lambda p: p.before  # noqa: E731
    return MatchResult(
        tuple(sorted((p for i, p in enumerate(pairs) if i not in unsure), key=by_before)),
        tuple(sorted(b.instance_id for b in removed)),
        tuple(sorted(a.instance_id for a in added)),
        tuple(sorted(ambiguous, key=by_before)),
    )


def _ambiguous(
    pairs: list[Pair], removed: list[Leaf], added: list[Leaf], before: list[Leaf], after: list[Leaf], size: float
) -> dict[int, tuple[set[int], set[int]]]:
    """Pairs whose pick is within a near-tie of an alternative.

    Returns {pair index: (other after-instances, other before-instances)}
    that could take the pair's place.

    Two alternatives are checked for each chosen pair (b, a):
    - swap partners with another pair (b2, a2): b-a2 and b2-a instead;
    - give a up for an unmatched part: b-a2 with a2 added, or b2-a with b2
      removed. The dummy costs are the same either way, so only the pair
      costs differ.

    When every instance in the chosen and the alternative pairs is the same
    PartRecord, the pairings are compared by total displacement in mm
    against AMBIGUITY_DISPLACEMENT_MM, as _match_identical chose them; a
    name hint must never make a pure rename of identical parts look
    ambiguous. Otherwise they are compared by pair cost against
    AMBIGUITY_MARGIN, with any leg between two instances of the same
    PartRecord costed on position only.
    """
    leaf_before = {b.instance_id: b for b in before}
    leaf_after = {a.instance_id: a for a in after}

    def cost(b: int, a: int) -> float:
        x, y = leaf_before[b], leaf_after[a]
        if x.part_ref == y.part_ref:
            return W_POSITION * min(1.0, _distance(x, y) / size)
        return pair_cost(x, y, size)

    def near_tie(chosen: list[tuple[int, int]], alternative: list[tuple[int, int]]) -> bool:
        legs = chosen + alternative
        refs = {leaf_before[b].part_ref for b, _ in legs} | {leaf_after[a].part_ref for _, a in legs}
        if len(refs) == 1:
            moved = lambda pairs: sum(_distance(leaf_before[b], leaf_after[a]) for b, a in pairs)  # noqa: E731
            return moved(alternative) - moved(chosen) <= AMBIGUITY_DISPLACEMENT_MM
        total = lambda pairs: sum(cost(b, a) for b, a in pairs)  # noqa: E731
        return total(alternative) - total(chosen) <= AMBIGUITY_MARGIN

    unsure: dict[int, tuple[set[int], set[int]]] = {}

    def flag(index: int, other_after: int | None = None, other_before: int | None = None) -> None:
        afters, befores = unsure.setdefault(index, (set(), set()))
        if other_after is not None:
            afters.add(other_after)
        if other_before is not None:
            befores.add(other_before)

    for i, p in enumerate(pairs):
        chosen = [(p.before, p.after)]
        for j in range(i + 1, len(pairs)):
            q = pairs[j]
            if near_tie(chosen + [(q.before, q.after)], [(p.before, q.after), (q.before, p.after)]):
                flag(i, other_after=q.after, other_before=q.before)
                flag(j, other_after=p.after, other_before=p.before)
        for a in added:
            if near_tie(chosen, [(p.before, a.instance_id)]):
                flag(i, other_after=a.instance_id)
        for b in removed:
            if near_tie(chosen, [(b.instance_id, p.after)]):
                flag(i, other_before=b.instance_id)
    return unsure


def _match_identical(before: list[Leaf], after: list[Leaf], size: float) -> tuple[list[Pair], list[Leaf], list[Leaf]]:
    """Pair instances of the same PartRecord by minimum total displacement.

    Identical bolts have identical descriptors, so shape can't tell them
    apart and a name hint could pair them crosswise ("bolt 3 moved 40 mm").
    Position alone decides here; whatever is left over (more bolts on one
    side) goes to the global assignment.
    """
    pairs, used_before, used_after = [], set(), set()
    for ref in sorted({b.part_ref for b in before} & {a.part_ref for a in after}):
        group_before = [b for b in before if b.part_ref == ref]
        group_after = [a for a in after if a.part_ref == ref]
        distance = [[_distance(b, a) for a in group_after] for b in group_before]
        for row, col in zip(*linear_sum_assignment(distance)):
            b, a = group_before[row], group_after[col]
            pairs.append(Pair(b.instance_id, a.instance_id, pair_cost(b, a, size)))
            used_before.add(b.instance_id)
            used_after.add(a.instance_id)
    rest_before = [b for b in before if b.instance_id not in used_before]
    rest_after = [a for a in after if a.instance_id not in used_after]
    return pairs, rest_before, rest_after


def _assign(before: list[Leaf], after: list[Leaf], size: float) -> tuple[list[Pair], list[Leaf], list[Leaf]]:
    """Minimum-cost assignment on a matrix padded with dummies (D1).

    Layout, for n parts before and m after:

        [ pair costs (n x m)        | dummy columns (n x n) ]
        [ dummy rows (m x m)        | zeros (m x n)         ]

    Row i may take its own dummy column (part i removed) and column j its
    own dummy row (part j added), each at MAX_PAIR_COST / 2. Leaving a pair
    unmatched therefore costs MAX_PAIR_COST in total, so the assignment
    keeps a real pair exactly when it costs less than that.
    """
    if not before or not after:
        return [], before, after
    cost = np.array([[pair_cost(b, a, size) for a in after] for b in before])

    pairs, matched_before, matched_after = [], set(), set()
    for row, col in padded_assignment(cost, MAX_PAIR_COST):
        pairs.append(Pair(before[row].instance_id, after[col].instance_id, float(cost[row, col])))
        matched_before.add(row)
        matched_after.add(col)
    removed = [b for i, b in enumerate(before) if i not in matched_before]
    added = [a for j, a in enumerate(after) if j not in matched_after]
    return pairs, removed, added


def padded_assignment(cost: np.ndarray, max_pair_cost: float) -> list[tuple[int, int]]:
    """(row, col) pairs of a minimum-cost assignment that may leave rows and columns unmatched.

    The n x m pair costs are padded with dummies as described in _assign,
    so a pair is kept exactly when it costs less than max_pair_cost.
    """
    n, m = cost.shape
    padded = np.full((n + m, m + n), FORBIDDEN)
    padded[:n, :m] = cost
    padded[:n, m:][np.diag_indices(n)] = max_pair_cost / 2
    padded[n:, :m][np.diag_indices(m)] = max_pair_cost / 2
    padded[n:, m:] = 0.0
    return [(int(r), int(c)) for r, c in zip(*linear_sum_assignment(padded)) if r < n and c < m]


def world_transforms(nodes: Sequence[AssemblyNode]) -> list[np.ndarray]:
    """World transform of every node (depth-first, indexed by instance_id)."""
    world: list[np.ndarray] = []
    for node in nodes:  # depth-first, so a parent's world transform is ready
        local = np.array(node.transform)
        world.append(local if node.parent is None else world[node.parent] @ local)
    return world


def leaves(repo: Repo, commit_id: str) -> list[Leaf]:
    """Leaf part instances of a commit, with world poses."""
    return node_leaves(repo, repo.read_tree(repo.read_commit(commit_id).tree).nodes)


def node_leaves(repo: Repo, nodes: Sequence[AssemblyNode]) -> list[Leaf]:
    """Leaf part instances of a tree's nodes (depth-first, indexed by instance_id), with world poses.

    Works on a tree that is not stored yet, such as a merge result.
    """
    world = world_transforms(nodes)
    parts: dict[str, Descriptors] = {}
    out = []
    for node in nodes:
        if node.part_ref is None:
            continue
        if node.part_ref not in parts:
            parts[node.part_ref] = repo.read_part(node.part_ref).descriptors
        pose = world[node.instance_id] @ np.array(node.frame)
        leaf = Leaf(
            node.instance_id,
            node.name,
            node.part_ref,
            parts[node.part_ref],
            _tuple(pose),
            _tuple(world[node.instance_id]),
            node.material,
            node.has_density,
        )
        out.append(leaf)
    return out


def descriptor_cost(a: Descriptors, b: Descriptors) -> float:
    """Shape difference in [0, 1], plus MIRROR_COST for a known mirror pair."""
    skipped = set(AXIS_DEPENDENT_FIELDS) - set(compared_fields(a, b))
    size = max(max(a.obb_dims), max(b.obb_dims))
    total = weights = 0.0
    for name, weight in FIELD_WEIGHTS.items():
        x, y = getattr(a, name), getattr(b, name)
        if name in skipped:
            continue  # depends on an arbitrary axis choice (inertia_degenerate)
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


def _tuple(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in matrix)


def _distance(a: Leaf, b: Leaf) -> float:
    return float(np.linalg.norm(np.subtract(a.position, b.position)))


def pair_cost(a: Leaf, b: Leaf, assembly_size: float) -> float:
    distance = _distance(a, b)
    names_differ = meaningful_name(a.name) and meaningful_name(b.name) and a.name != b.name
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


def meaningful_name(name: str) -> bool:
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
    a, b = unique_radii(x), unique_radii(y)
    if not a and not b:
        return 0.0
    common = sum(1 for r in a if any(np.isclose(r, s, rtol=REL_TOL, atol=ABS_TOL) for s in b))
    return 1.0 - common / (len(a) + len(b) - common)

