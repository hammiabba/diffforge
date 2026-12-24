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

Parts added on both branches (D6): identical parts in the same place are
added once, identical parts in different places are both added, and a
different part added in place of the other side's addition is a conflict.

What cannot be identified cannot be merged: an ambiguous record on
either side is a conflict for every instance it lists, and so is a
restructured record for the parts it regroups (one-sided restructures
are not merged yet).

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

from diffforge.diff import Comparison, _geometry_differences, _is_move, _motion, _moved_by, _pair_records, compare
from diffforge.interference import Interference, new_interferences
from diffforge.match import Leaf, leaves, match, node_leaves
from diffforge.model import AssemblyNode, ChangeRecord
from diffforge.store import Repo

# The attributes a merge combines; one ChangeRecord kind each.
ATTRIBUTES = ("moved", "geometry_changed", "renamed", "material_changed")

# What each kind of conflict means, after the part's name.
CONFLICT_WORDS = {
    "moved": "moved differently on the two branches",
    "geometry_changed": "reshaped differently on the two branches",
    "renamed": "renamed differently on the two branches",
    "material_changed": "material changed differently on the two branches",
    "removed": "removed on one branch, changed on the other",
    "added": "added on both branches, differently",
    "ambiguous": "cannot tell which part is which",
    "restructured": "regrouped on one branch; merging a regrouping is not supported yet",
}

# Conflicts that taking one side settles. An ambiguous match, a regrouping
# or an inconsistent matching is not a choice between two versions of a
# part: which part is which is unknown, so there is no side to take.
RESOLVABLE = (*ATTRIBUTES, "removed", "added")
SIDES = ("ours", "theirs")


@dataclass(frozen=True)
class Conflict:
    """One thing the two branches disagree on. No merge commit is written while any exist."""

    # An attribute from ATTRIBUTES; "removed": removed on one side,
    # changed on the other; "added": added on both sides, differently;
    # "ambiguous" or "restructured": a record of that kind on one side;
    # "inconsistent": the diffs the merge works from contradict each other.
    kind: str
    # instance_id in the base (for restructured, the old parent's); None for
    # an addition, or a part regrouped from the top level.
    base_ref: int | None
    ours: tuple[ChangeRecord, ...] = ()  # records of diff(base, ours) involved
    theirs: tuple[ChangeRecord, ...] = ()  # and of diff(base, theirs)
    # For "added": how theirs' part differs from ours' (refs: ours' and
    # theirs' instance_ids), as diff records.
    differences: tuple[ChangeRecord, ...] = ()
    # For "inconsistent": what contradicts what, in words.
    message: str = ""


@dataclass(frozen=True)
class Take:
    """Which side wins a conflict: per part name, else the default (None: leave it unresolved)."""

    default: str | None = None  # "ours" or "theirs"
    parts: dict[str, str] = field(default_factory=dict)  # part name -> "ours" or "theirs"

    def __post_init__(self):
        for side in [self.default, *self.parts.values()]:
            if side is not None and side not in SIDES:
                raise ValueError(f"cannot take {side!r}: choose ours or theirs")

    def side_for(self, name: str) -> str | None:
        return self.parts.get(name, self.default)


@dataclass(frozen=True)
class Resolution:
    conflict: Conflict
    part: str  # the name the conflict was resolved by: the base name, ours' for an addition
    side: str  # "ours" or "theirs"


@dataclass(frozen=True)
class MergeOutcome:
    """The merged tree, or the conflicts that prevent it (then nodes and roots are empty)."""

    nodes: tuple[AssemblyNode, ...]  # indexed by instance_id, depth-first
    roots: tuple[int, ...]
    conflicts: tuple[Conflict, ...]  # left unresolved
    resolved: tuple[Resolution, ...] = ()
    # Per node: the instance it comes from in ours and in theirs (None
    # where that side does not have it; always None for subassemblies).
    origins: tuple[tuple[int | None, int | None], ...] = ()


@dataclass(frozen=True)
class MergeResult:
    # up_to_date | fast_forward | merged | conflicts
    status: str
    commit: str | None  # the current branch's tip afterwards; None with conflicts
    base: str  # the merge base
    conflicts: tuple[Conflict, ...] = ()  # left unresolved
    resolved: tuple[Resolution, ...] = ()
    # Parts that share volume in the merge but overlapped on neither branch: warnings, not conflicts.
    interferences: tuple[Interference, ...] = ()


def merge(repo: Repo, theirs: str, take: Take | None = None) -> MergeResult:
    """Merge `theirs` (a branch name or commit id prefix) into the current branch.

    - theirs is already in the current branch's history: nothing to do;
    - the current tip is in theirs' history: fast-forward to it;
    - otherwise a three-way merge from the merge base. A clean merge is
      committed with parents [current tip, theirs] and the message
      "Merge <theirs> into <current branch>"; with conflicts nothing is
      written and the conflicts are returned.

    `take` resolves conflicts by taking one side. A merge whose conflicts
    are all resolved is committed, and its message lists each resolution.
    A committed merge is checked for parts that interfere only in it.

    Refuses histories with no common ancestor, and criss-cross histories
    with several nearest ones, since the result would depend on which
    one is taken as the base.
    """
    ours_id = repo.head()
    if ours_id is None:
        raise ValueError(f"branch {repo.current_branch()} has no commits yet")
    theirs_id = repo.resolve(theirs)
    try:
        base = repo.merge_base(ours_id, theirs_id)
    except ValueError as error:
        raise ValueError(f"cannot merge {theirs}: {error}; the result would depend on which is the base") from error
    if base is None:
        raise ValueError(f"cannot merge {theirs}: no common history with {repo.current_branch()}")
    if base == theirs_id:
        return MergeResult("up_to_date", ours_id, base)
    if base == ours_id:
        return MergeResult("fast_forward", repo.fast_forward(theirs_id), base)

    outcome = three_way(repo, base, ours_id, theirs_id, take)
    if outcome.conflicts:
        return MergeResult("conflicts", None, base, outcome.conflicts, outcome.resolved)
    tree = repo.write_tree(outcome.nodes, outcome.roots)
    message = merge_message(theirs, repo.current_branch(), outcome.resolved)
    commit = repo.commit_merge(tree, theirs_id, message)
    warnings = new_interferences(
        repo,
        node_leaves(repo, outcome.nodes), outcome.origins, leaves(repo, ours_id), leaves(repo, theirs_id)
    )
    return MergeResult("merged", commit.id, base, (), outcome.resolved, tuple(warnings))


def merge_message(theirs: str, branch: str, resolved: tuple[Resolution, ...]) -> str:
    """ "Merge <theirs> into <branch>", then one line per resolved conflict, sorted."""
    message = f"Merge {theirs} into {branch}"
    if resolved:
        lines = sorted(f"  {r.part}: {CONFLICT_WORDS[r.conflict.kind]}; took {r.side}" for r in resolved)
        message += "\n\nResolved conflicts:\n" + "\n".join(lines)
    return message


def three_way(repo: Repo, base: str, ours: str, theirs: str, take: Take | None = None) -> MergeOutcome:
    """Merge the changes base -> ours and base -> theirs (commit ids), resolving conflicts per `take`."""
    return _Merge(_Side(compare(repo, base, ours)), _Side(compare(repo, base, theirs)), take or Take()).outcome()


class _Side:
    """One branch's changes against the base, looked up by base instance."""

    def __init__(self, comparison: Comparison):
        self.c = comparison
        self.base = comparison.tree_a
        self.tree = comparison.tree_b
        self.partner = {p.before: p.after for p in comparison.matching.matched}
        # Base subassembly for each matched subassembly of this side.
        self.base_of = {t: s for s, t in comparison.subassemblies.pairs.items()}
        self.changes: dict[int, dict[str, ChangeRecord]] = defaultdict(dict)
        self.removed: dict[int, ChangeRecord] = {}
        self.added: dict[int, ChangeRecord] = {}  # by this side's instance_id
        # Ambiguous and restructured records, grouped: records that list
        # the same candidates describe one tie.
        self.unidentified: dict[tuple, list[ChangeRecord]] = defaultdict(list)
        self.blocked: set[int] = set()  # base instances those records touch
        self.blocked_after: set[int] = set()  # and this side's instances
        for r in comparison.records:
            if r.kind in ATTRIBUTES:
                self.changes[r.before_ref][r.kind] = r
            elif r.kind == "removed":
                self.removed[r.before_ref] = r
            elif r.kind == "added":
                self.added[r.after_ref] = r
            elif r.kind == "ambiguous":
                before, after = r.detail["candidates_before"], r.detail["candidates_after"]
                self.unidentified[("ambiguous", tuple(before), tuple(after))].append(r)
                self.blocked.update(before)
                self.blocked_after.update(after)
                if "subassembly" in r.detail:
                    # A subassembly tie: the parts it holds are matched, but
                    # not which subassembly holds them.
                    self.blocked.update(r.detail["subassembly"]["parts_before"])
                    self.blocked_after.update(r.detail["subassembly"]["parts_after"])
            elif r.kind == "restructured":
                self.unidentified[("restructured", r.before_ref, r.after_ref)].append(r)
                self.blocked.update(r.detail["parts_before"])
                self.blocked_after.update(r.detail["parts_after"])

    def records(self, n: int) -> list[ChangeRecord]:
        """This side's attribute records for base node n."""
        return list(self.changes.get(n, {}).values())

    def moved(self, n: int) -> ChangeRecord | None:
        return self.changes.get(n, {}).get("moved")

    def reference(self, n: int) -> np.ndarray:
        """World motion of the nearest base ancestor of n that this side moved; identity if none.

        Parts below a moved subassembly are reported relative to its
        motion, so this is what n's own change is on top of.
        """
        return self.motion_at(self.base.tree.nodes[n].parent)

    def motion_at(self, node: int | None) -> np.ndarray:
        """World motion this side gave base node `node`: its own move, else its nearest moved ancestor's."""
        while node is not None:
            record = self.moved(node)
            if record is not None:
                return np.array(record.detail["motion"])
            node = self.base.tree.nodes[node].parent
        return np.eye(4)

    def anchor(self, y: int) -> tuple[int | None, list[int]]:
        """Where this side's added node y hangs in the base.

        Returns the nearest ancestor of y that matches a base subassembly
        (as a base instance_id, None if there is none) and this side's
        subassemblies between it and y, top first: new ones, to be
        created along with y.
        """
        chain = []
        node = self.tree.tree.nodes[y].parent
        while node is not None and node not in self.base_of:
            chain.append(node)
            node = self.tree.tree.nodes[node].parent
        return (None if node is None else self.base_of[node]), chain[::-1]

    def in_base_terms(self, y: int) -> Leaf:
        """Added leaf y with this side's moves of the subassemblies around it taken out.

        Additions on the two sides are compared like this, since a
        subassembly one side moved is placed by the merge, not by the
        addition.
        """
        anchor, _ = self.anchor(y)
        return _moved_by(np.linalg.inv(self.motion_at(anchor)), self.c.after[y])

    def local_motion(self, n: int) -> np.ndarray:
        """n's move beyond its reference: world motion = reference @ local_motion."""
        return np.linalg.inv(self.reference(n)) @ np.array(self.moved(n).detail["motion"])


def _coincident(ours: dict[int, Leaf], theirs: dict[int, Leaf]) -> list[tuple[int, int]]:
    """(ours, theirs) additions of identical parts in the same place, in base terms.

    The same place means the canonical poses agree within the move
    tolerances, with symmetry discounted, as for two moves of one part.
    Only a pair that coincides with nothing else is taken; two identical
    parts in one place on one side are left to the matcher.
    """
    hits = [
        (o, t)
        for o, a in ours.items()
        for t, b in theirs.items()
        if not _geometry_differences(a, b) and _same_place(a, b)
    ]
    count_o = defaultdict(int)
    count_t = defaultdict(int)
    for o, t in hits:
        count_o[o] += 1
        count_t[t] += 1
    return [(o, t) for o, t in hits if count_o[o] == 1 and count_t[t] == 1]


def _same_place(a: Leaf, b: Leaf) -> bool:
    """Whether two parts of one shape sit in the same place: canonical poses, symmetry discounted."""
    distance, _, rotation = _motion(a, b, reshaped=False)
    return not _is_move(distance, rotation)


def _inconsistencies(ours: _Side, theirs: _Side) -> list[Conflict]:
    """Contradictions in or between the two diffs, as "inconsistent" conflicts.

    Both diffs must start from the same base parts. Within each, every
    base part has exactly one fate (matched, removed or ambiguous), every
    part on that side exactly one claim (matched, added or ambiguous), and
    each attribute record points at the part the matching paired it with.
    The diff builds these from one matching, so a failure means a bug or
    tampered input, which must stop the merge rather than spread into it.
    """
    problems = []
    if {x: leaf.part_ref for x, leaf in ours.c.before.items()} != {x: leaf.part_ref for x, leaf in theirs.c.before.items()}:
        problems.append(Conflict("inconsistent", None, message="the two diffs do not start from the same base parts"))
    for label, side in (("ours", ours), ("theirs", theirs)):
        problems += _side_inconsistencies(label, side)
    return problems


def _side_inconsistencies(label: str, side: _Side) -> list[Conflict]:
    c = side.c
    fates: dict[int, list[str]] = defaultdict(list)  # base part -> what this diff says became of it
    claims: dict[int, list[str]] = defaultdict(list)  # this side's part -> what this diff says it is
    partner = {}
    for p in c.matching.matched:
        fates[p.before].append(f"matched to {c.tree_b.name(p.after)}")
        claims[p.after].append(f"matched to base {c.tree_a.name(p.before)}")
        partner[p.before] = p.after
    for r in c.records:
        if r.kind == "removed":
            fates[r.before_ref].append("removed")
        elif r.kind == "added":
            claims[r.after_ref].append("added")
    # The diff gives one ambiguous record per untrusted pair of a tie;
    # side.unidentified holds each tie once.
    for (kind, *_), records in side.unidentified.items():
        if kind == "ambiguous" and "subassembly" not in records[0].detail:
            for x in records[0].detail["candidates_before"]:
                fates[x].append("ambiguous")
            for y in records[0].detail["candidates_after"]:
                claims[y].append("ambiguous")

    problems = []
    for x in sorted(c.before):
        if len(fates[x]) != 1:
            what = " and ".join(fates[x]) or "neither matched, removed nor ambiguous"
            problems.append(Conflict("inconsistent", x, message=f"{label}: base part {c.tree_a.name(x)} is {what}"))
    for y in sorted(c.after):
        if len(claims[y]) != 1:
            what = " and ".join(claims[y]) or "neither matched, added nor ambiguous"
            problems.append(Conflict("inconsistent", None, message=f"{label}: {c.tree_b.name(y)} is {what}"))
    for r in c.records:
        if r.kind in ATTRIBUTES:
            pairs = c.subassemblies.pairs if "subassembly" in r.detail else partner
            if pairs.get(r.before_ref) != r.after_ref:
                message = f"{label}: the {r.kind} record for base {c.tree_a.name(r.before_ref)} points at another part than its match"
                problems.append(Conflict("inconsistent", r.before_ref, message=message))
    return problems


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
    # A leaf's instance in ours and in theirs, for the interference check.
    origin: tuple[int | None, int | None] = (None, None)


class _Merge:
    def __init__(self, ours: _Side, theirs: _Side, take: Take):
        self.ours, self.theirs = ours, theirs
        self.sides = (ours, theirs)
        self.base = ours.base
        self.take = take
        self.conflicts: list[Conflict] = []
        self.resolved: list[Resolution] = []
        # The parts each name resolved conflicts for, to refuse a name that is not unique.
        self.resolved_parts: dict[str, set] = defaultdict(set)
        # Base leaves kept by a resolution although one side removed them.
        self.kept: set[int] = set()
        self.drafts = {
            n.instance_id: _Draft(
                n.part_ref, n.name, np.array(n.transform), n.material, n.has_density, n.frame, list(n.children)
            )
            for n in self.base.tree.nodes
        }
        for n in self.base.tree.nodes:
            if n.part_ref is not None:
                self.drafts[n.instance_id].origin = (ours.partner.get(n.instance_id), theirs.partner.get(n.instance_id))
        self.dropped: set[int] = set()
        self.new_roots: list[int] = []
        # Merged node per (side, that side's instance_id) for added nodes, so
        # two parts added into one new subassembly share it.
        self.created: dict[tuple[str, int], int] = {}

    def outcome(self) -> MergeOutcome:
        # Everything below trusts the two matchings; if they contradict
        # each other, no result built from them can be trusted either.
        problems = _inconsistencies(self.ours, self.theirs)
        if problems:
            return MergeOutcome((), (), tuple(problems))
        for side in self.sides:
            for (kind, *_), records in side.unidentified.items():
                ours, theirs = (records, []) if side is self.ours else ([], records)
                self._conflict(kind, records[0].before_ref, ours, theirs)
        blocked = self.ours.blocked | self.theirs.blocked
        for node in self.base.tree.nodes:
            if node.instance_id in blocked:
                continue  # already a conflict
            if node.part_ref is not None:
                self._leaf(node.instance_id)
            else:
                self._subassembly(node.instance_id)
        self._additions()
        self._check_take()
        if self.conflicts:
            return MergeOutcome((), (), tuple(self.conflicts), tuple(self.resolved))
        self._prune()
        nodes, roots, origins = self._freeze()
        return MergeOutcome(nodes, roots, (), tuple(self.resolved), origins)

    # --- leaves -----------------------------------------------------------

    def _leaf(self, x: int) -> None:
        removed = [side for side in self.sides if x in side.removed]
        if removed and x not in self.kept:
            if any(side not in removed and side.changes.get(x) for side in self.sides):
                # One branch deleted the part, the other edited it.
                winner = self._conflict("removed", x, *(self._leaf_records(side, x) for side in self.sides))
                if winner is None or winner in removed:
                    self.dropped.add(x)
                    return
                # The editing side wins; the removing side has no records
                # for x, so only the edits apply below.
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
                    winner = self._conflict(kind, x, [o], [t])
                    if winner is not None:
                        chosen[kind] = winner
            elif o or t:
                chosen[kind] = self.ours if o else self.theirs
        self._apply_leaf(x, chosen)

    def _leaf_records(self, side: _Side, x: int) -> list[ChangeRecord]:
        """What a side did to base part x: its removed record, or its attribute records."""
        return [side.removed[x]] if x in side.removed else side.records(x)

    # --- subassemblies ------------------------------------------------------

    def _subassembly(self, s: int) -> None:
        """Moves and renames of a subassembly apply at the subassembly node; its children follow a move.

        Geometry and materials are leaf attributes in the diff, so a
        subassembly can only have moved or been renamed.
        """
        parts = sorted(self.base.leaves_under[s])
        removed_by = [side for side in self.sides if parts and all(x in side.removed for x in parts)]
        changed_by = [side for side in self.sides if side not in removed_by and side.records(s)]
        if removed_by and changed_by:
            # One branch removed the whole subassembly, the other moved or renamed it.
            records = {
                side: [side.removed[x] for x in parts] if side in removed_by else side.records(s)
                for side in self.sides
            }
            winner = self._conflict("removed", s, records[self.ours], records[self.theirs])
            if winner is None or winner in removed_by:
                return  # the parts are removed one by one as leaves
            # The changing side wins: keep the parts the other side removed.
            self.kept.update(parts)

        o, t = self.ours.moved(s), self.theirs.moved(s)
        mover = self.ours if o else self.theirs if t else None
        if o and t and not self._same_motion(self.ours.local_motion(s), self.theirs.local_motion(s), parts):
            mover = self._conflict("moved", s, [o], [t])
        if mover is not None:
            world = mover.local_motion(s) @ self.base.world[s]
            self.drafts[s].transform = self._local(s, world)

        o, t = self.ours.changes.get(s, {}).get("renamed"), self.theirs.changes.get(s, {}).get("renamed")
        renamer = self.ours if o else self.theirs if t else None
        if o and t and o.detail["after"] != t.detail["after"]:
            renamer = self._conflict("renamed", s, [o], [t])
        if renamer is not None:
            self.drafts[s].name = renamer.changes[s]["renamed"].detail["after"]

    # --- comparing values ---------------------------------------------------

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
        return all(_same_place(_moved_by(m1, self.ours.c.before[x]), _moved_by(m2, self.ours.c.before[x])) for x in base_leaves)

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

    # --- additions ----------------------------------------------------------

    def _additions(self) -> None:
        """Parts added on both branches: one part when they are the same addition, else both.

        Identical parts are the same addition only when they sit in the
        same place: the same bolt in two different holes is two bolts. The
        remaining additions are matched with the step 5 matcher; a pair of
        different shapes is the same addition made differently, a conflict.
        """
        # An addition that is a candidate of an ambiguous match is already
        # part of that conflict.
        ours = {y: self.ours.in_base_terms(y) for y in sorted(self.ours.added) if y not in self.ours.blocked_after}
        theirs = {y: self.theirs.in_base_terms(y) for y in sorted(self.theirs.added) if y not in self.theirs.blocked_after}
        coincident = _coincident(ours, theirs)
        for o, t in coincident:
            self._added_pair(o, t, _pair_records(ours[o], theirs[t]), ambiguous=False)
        for o, _ in coincident:
            del ours[o]
        for _, t in coincident:
            del theirs[t]

        result = match(list(ours.values()), list(theirs.values()))
        for pair in result.matched + result.ambiguous:
            a, b = ours[pair.before], theirs[pair.after]
            if not _geometry_differences(a, b):
                # Identical parts in different places (the coincident ones
                # were paired above): two parts, whichever pick the matcher made.
                self._place(self.ours, "ours", pair.before)
                self._place(self.theirs, "theirs", pair.after)
            else:
                # An ambiguous pick is still a pairing of two additions: if
                # it is not clean, it conflicts like any other.
                self._added_pair(pair.before, pair.after, _pair_records(a, b), pair in result.ambiguous)
        for y in result.removed:  # added on ours only
            self._place(self.ours, "ours", y)
        for y in result.added:  # added on theirs only
            self._place(self.theirs, "theirs", y)

    def _added_pair(self, o: int, t: int, differences: list[ChangeRecord], ambiguous: bool) -> None:
        """Ours' addition o and theirs' t taken as one part: added once if they agree, else a conflict."""
        if not differences and not ambiguous:
            self._place(self.ours, "ours", o, other=t)
            return
        conflict = Conflict("added", None, (self.ours.added[o],), (self.theirs.added[t],), tuple(differences))
        winner = self._decide(conflict)
        if winner is self.ours:
            self._place(self.ours, "ours", o)
        elif winner is self.theirs:
            self._place(self.theirs, "theirs", t)

    def _place(self, side: _Side, label: str, y: int, other: int | None = None) -> None:
        """Add side's new leaf y, and any new subassemblies around it, to the merged tree.

        `other` is the other side's instance of the same addition, if it has one.

        The node hung on the base subassembly gets a local transform that
        puts it where the side has it, with the side's moves of that
        subassembly taken out: the merged subassembly applies whatever
        move it ends up with. Nodes below that keep the side's own local
        transforms.
        """
        anchor, chain = side.anchor(y)
        parent = anchor
        for depth, n in enumerate([*chain, y]):
            key = (label, n)
            if key not in self.created:
                node = side.tree.tree.nodes[n]
                if depth == 0:
                    world = np.linalg.inv(side.motion_at(anchor)) @ side.tree.world[n]
                    transform = world if anchor is None else np.linalg.inv(self.base.world[anchor]) @ world
                else:
                    transform = np.array(node.transform)
                new_id = len(self.drafts)
                self.drafts[new_id] = _Draft(
                    node.part_ref, node.name, transform, node.material, node.has_density, node.frame
                )
                if n == y:
                    self.drafts[new_id].origin = (y, other) if side is self.ours else (other, y)
                if parent is None:
                    self.new_roots.append(new_id)
                else:
                    self.drafts[parent].children.append(new_id)
                self.created[key] = new_id
            parent = self.created[key]

    # --- conflicts and output ---------------------------------------------

    def _conflict(self, kind: str, n: int, ours: list[ChangeRecord], theirs: list[ChangeRecord]) -> _Side | None:
        return self._decide(Conflict(kind, n, tuple(ours), tuple(theirs)))

    def _decide(self, conflict: Conflict) -> _Side | None:
        """The side `take` picks for a conflict, recorded as a resolution; None leaves it a conflict."""
        name = self._part_name(conflict)
        side = self.take.side_for(name) if conflict.kind in RESOLVABLE else None
        if side is None:
            self.conflicts.append(conflict)
            return None
        self.resolved.append(Resolution(conflict, name, side))
        # A base part by its base instance, an addition by ours' instance.
        self.resolved_parts[name].add(conflict.base_ref if conflict.kind != "added" else ("added", conflict.ours[0].after_ref))
        return self.ours if side == "ours" else self.theirs

    def _part_name(self, conflict: Conflict) -> str:
        """The name a conflict is resolved by: the base name, or ours' name for an addition."""
        if conflict.kind == "added":
            return conflict.ours[0].detail["name"]
        if conflict.base_ref is None:
            return ""
        return self.base.tree.nodes[conflict.base_ref].name

    def _check_take(self) -> None:
        """Refuse part names that resolved nothing, or more than one part."""
        unused = sorted(set(self.take.parts) - {r.part for r in self.resolved})
        if unused:
            raise ValueError(f"no conflict to resolve on {', '.join(unused)}")
        for name in sorted(self.take.parts):
            if len(self.resolved_parts[name]) > 1:
                raise ValueError(f"several conflicting parts are named {name}; resolve them with --take")

    def _prune(self) -> None:
        """Drop subassemblies left with no children, as both branches' trees would not have them."""
        # Depth-first order puts children after their parent, so walking it
        # backwards settles every child before its parent.
        for node in reversed(self.base.tree.nodes):
            draft = self.drafts[node.instance_id]
            if node.part_ref is None and node.children and all(c in self.dropped for c in draft.children):
                self.dropped.add(node.instance_id)

    def _freeze(self) -> tuple[tuple[AssemblyNode, ...], tuple[int, ...], tuple]:
        """The drafts still in the tree, renumbered depth-first, and each one's origin."""
        nodes: list[AssemblyNode | None] = []
        origins: list[tuple[int | None, int | None]] = []

        def visit(d: int, parent: int | None) -> int:
            draft = self.drafts[d]
            instance_id = len(nodes)
            nodes.append(None)  # reserve the depth-first slot
            origins.append(draft.origin)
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

        roots = tuple(visit(r, None) for r in [*self.base.tree.roots, *self.new_roots] if r not in self.dropped)
        return tuple(nodes), roots, tuple(origins)
