"""Three-way merge at the attribute level (D6).

Both branches are diffed against their merge base, and the two lists of
ChangeRecords are combined per base instance and per attribute (moved,
geometry_changed, renamed, material_changed):

- changed on one side only: applied;
- changed on both sides to the same value, within the diff's tolerances:
  applied once, from ours;
- changed on both sides to different values: a conflict;
- removed on one side and changed on the other: a conflict;
- removed on one side and untouched or removed on the other: removed.

The merged tree starts as a copy of the base. A change is applied as a
new local transform (relative to the parent, mm), so that a part moved on
one branch keeps following its subassembly if the other branch moves it.
The part_ref and canonical frame come from the side that changed the
geometry; names and materials from the side that changed them.

Instance identity across commits comes from the matcher, as in the diff:
nothing stored says which instance is which.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from diffforge.diff import Comparison, _geometry_differences, _is_move, _motion, _moved_by, compare
from diffforge.model import AssemblyNode, ChangeRecord
from diffforge.store import Repo

# The attributes a merge combines; one ChangeRecord kind each.
ATTRIBUTES = ("moved", "geometry_changed", "renamed", "material_changed")


@dataclass(frozen=True)
class Conflict:
    """One thing the two branches disagree on. No merge commit is written while any exist."""

    # An attribute from ATTRIBUTES, or "removed": removed on one side,
    # changed on the other.
    kind: str
    base_ref: int  # instance_id in the base
    ours: tuple[ChangeRecord, ...] = ()  # records of diff(base, ours) involved
    theirs: tuple[ChangeRecord, ...] = ()  # and of diff(base, theirs)


@dataclass(frozen=True)
class MergeOutcome:
    """The merged tree, or the conflicts that prevent it (then nodes and roots are empty)."""

    nodes: tuple[AssemblyNode, ...]  # indexed by instance_id, depth-first
    roots: tuple[int, ...]
    conflicts: tuple[Conflict, ...]


def three_way(repo: Repo, base: str, ours: str, theirs: str) -> MergeOutcome:
    """Merge the changes base -> ours and base -> theirs (commit ids)."""
    return _Merge(_Side(compare(repo, base, ours)), _Side(compare(repo, base, theirs))).outcome()


class _Side:
    """One branch's changes against the base, looked up by base instance."""

    def __init__(self, comparison: Comparison):
        self.c = comparison
        self.base = comparison.tree_a
        self.tree = comparison.tree_b
        self.partner = {p.before: p.after for p in comparison.matching.matched}
        self.changes: dict[int, dict[str, ChangeRecord]] = defaultdict(dict)
        self.removed: dict[int, ChangeRecord] = {}
        for r in comparison.records:
            if r.kind in ATTRIBUTES:
                self.changes[r.before_ref][r.kind] = r
            elif r.kind == "removed":
                self.removed[r.before_ref] = r
            elif r.kind in ("ambiguous", "restructured", "added"):
                raise NotImplementedError(f"merging {r.kind} records")
            if r.kind == "moved" and "subassembly" in r.detail:
                raise NotImplementedError("merging subassembly moves")

    def moved(self, n: int) -> ChangeRecord | None:
        return self.changes.get(n, {}).get("moved")

    def reference(self, n: int) -> np.ndarray:
        """World motion of the nearest base ancestor of n that this side moved; identity if none.

        Parts below a moved subassembly are reported relative to its
        motion, so this is what n's own change is on top of.
        """
        node = self.base.tree.nodes[n].parent
        while node is not None:
            record = self.moved(node)
            if record is not None:
                return np.array(record.detail["motion"])
            node = self.base.tree.nodes[node].parent
        return np.eye(4)

    def local_motion(self, n: int) -> np.ndarray:
        """n's move beyond its reference: world motion = reference @ local_motion."""
        return np.linalg.inv(self.reference(n)) @ np.array(self.moved(n).detail["motion"])


@dataclass
class _Draft:
    """A node of the merged tree while it is being built."""

    part_ref: str | None
    name: str
    transform: np.ndarray
    material: str | None
    has_density: bool
    frame: tuple | None
    children: list[int] = field(default_factory=list)


class _Merge:
    def __init__(self, ours: _Side, theirs: _Side):
        self.ours, self.theirs = ours, theirs
        self.sides = (ours, theirs)
        self.base = ours.base
        self.conflicts: list[Conflict] = []
        self.drafts = {
            n.instance_id: _Draft(
                n.part_ref, n.name, np.array(n.transform), n.material, n.has_density, n.frame, list(n.children)
            )
            for n in self.base.tree.nodes
        }
        self.dropped: set[int] = set()

    def outcome(self) -> MergeOutcome:
        for node in self.base.tree.nodes:
            if node.part_ref is not None:
                self._leaf(node.instance_id)
        if self.conflicts:
            return MergeOutcome((), (), tuple(self.conflicts))
        nodes, roots = self._freeze()
        return MergeOutcome(nodes, roots, ())

    # --- leaves -----------------------------------------------------------

    def _leaf(self, x: int) -> None:
        removed = [side for side in self.sides if x in side.removed]
        if removed:
            changed = [side for side in self.sides if side not in removed and side.changes.get(x)]
            if changed:
                # One branch deleted the part, the other edited it.
                self._conflict("removed", x, lambda side: [side.removed[x]] if x in side.removed else side.changes[x].values())
            else:
                self.dropped.add(x)
            return

        chosen: dict[str, _Side] = {}
        for kind in ATTRIBUTES:
            o, t = self.ours.changes.get(x, {}).get(kind), self.theirs.changes.get(x, {}).get(kind)
            if o and t:
                if self._same(kind, x, o, t):
                    chosen[kind] = self.ours
                else:
                    self._conflict(kind, x, lambda side, kind=kind: [side.changes[x][kind]])
            elif o or t:
                chosen[kind] = self.ours if o else self.theirs
        self._apply_leaf(x, chosen)

    def _same(self, kind: str, x: int, o: ChangeRecord, t: ChangeRecord) -> bool:
        """Whether two records of one attribute of base instance x give the same result."""
        if kind == "moved":
            return self._same_motion(self.ours.local_motion(x), self.theirs.local_motion(x), [x])
        if kind == "geometry_changed":
            a = self.ours.c.after[self.ours.partner[x]]
            b = self.theirs.c.after[self.theirs.partner[x]]
            return not _geometry_differences(a, b)
        # renamed, material_changed: the new values must be equal.
        return o.detail["after"] == t.detail["after"]

    def _same_motion(self, m1: np.ndarray, m2: np.ndarray, base_leaves: list[int]) -> bool:
        """Whether two motions put every listed base part in the same place, within the move tolerances.

        The parts keep their base shape here, so their canonical poses
        compare directly, with symmetry discounted as in the diff.
        """
        for x in base_leaves:
            leaf = self.ours.c.before[x]
            distance, _, rotation = _motion(_moved_by(m1, leaf), _moved_by(m2, leaf), reshaped=False)
            if _is_move(distance, rotation):
                return False
        return True

    def _apply_leaf(self, x: int, chosen: dict[str, _Side]) -> None:
        draft = self.drafts[x]
        geometry, moved = chosen.get("geometry_changed"), chosen.get("moved")
        if geometry is not None or moved is not None:
            # Where the definition frame goes, in base world terms: the
            # moves of enclosing subassemblies are applied by the parents.
            placement = self.base.world[x]
            if geometry is not None:
                y = geometry.partner[x]
                draft.part_ref = geometry.c.after[y].part_ref
                draft.frame = geometry.tree.tree.nodes[y].frame
                placement = np.linalg.inv(geometry.reference(x)) @ np.array(geometry.c.after[y].placement)
            if moved is not None and moved is not geometry:
                placement = moved.local_motion(x) @ placement
            draft.transform = self._local(x, placement)
        if "renamed" in chosen:
            draft.name = chosen["renamed"].changes[x]["renamed"].detail["after"]
        if "material_changed" in chosen:
            after = chosen["material_changed"].changes[x]["material_changed"].detail["after"]
            draft.material, draft.has_density = after["name"], after["has_density"]

    def _local(self, n: int, world: np.ndarray) -> np.ndarray:
        """Local transform that puts base node n at `world`, relative to its base parent."""
        parent = self.base.tree.nodes[n].parent
        return world if parent is None else np.linalg.inv(self.base.world[parent]) @ world

    # --- conflicts and output ---------------------------------------------

    def _conflict(self, kind: str, n: int, records_of) -> None:
        """Record a conflict on base node n; records_of(side) lists that side's records involved."""
        ours = tuple(records_of(self.ours)) if self._involved(self.ours, n) else ()
        theirs = tuple(records_of(self.theirs)) if self._involved(self.theirs, n) else ()
        self.conflicts.append(Conflict(kind, n, ours, theirs))

    @staticmethod
    def _involved(side: _Side, n: int) -> bool:
        return n in side.removed or bool(side.changes.get(n))

    def _freeze(self) -> tuple[tuple[AssemblyNode, ...], tuple[int, ...]]:
        """The drafts still in the tree, renumbered depth-first."""
        nodes: list[AssemblyNode | None] = []

        def visit(d: int, parent: int | None) -> int:
            draft = self.drafts[d]
            instance_id = len(nodes)
            nodes.append(None)  # reserve the depth-first slot
            children = tuple(visit(c, instance_id) for c in draft.children if c not in self.dropped)
            nodes[instance_id] = AssemblyNode(
                instance_id=instance_id,
                part_ref=draft.part_ref,
                name=draft.name,
                transform=tuple(tuple(float(v) for v in row) for row in draft.transform),
                parent=parent,
                children=children,
                material=draft.material,
                has_density=draft.has_density,
                frame=draft.frame,
            )
            return instance_id

        roots = tuple(visit(r, None) for r in self.base.tree.roots if r not in self.dropped)
        return tuple(nodes), roots
