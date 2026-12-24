"""One change kind per instance, for coloring a visual diff.

A diff is a list of per-attribute ChangeRecords (D6). A viewer paints one
color per instance, so this folds the records touching each instance
into the set of their kinds and picks one to color by. Nothing here
decides what changed; it only reads the records.
"""

from __future__ import annotations

from collections import defaultdict

from diffforge.model import ChangeRecord, Tree

# The color kind is the first of these an instance has. Ambiguous first:
# the matcher's pick is untrusted, so nothing else said about the part
# can be trusted either. A shape change outranks a move, since a reshaped
# part also tends to have moved its centroid. Restructured is not a color
# kind: regrouping changes no part in the world. It stays in `changes`.
COLOR_ORDER = ("ambiguous", "added", "removed", "geometry_changed", "moved", "material_changed", "renamed")
UNCHANGED = "unchanged"


def instance_changes(records: list[ChangeRecord], tree_a: Tree, tree_b: Tree) -> tuple[dict[int, set[str]], dict[int, set[str]]]:
    """Kinds of the records touching each instance, before (in A) and after (in B)."""
    before: dict[int, set[str]] = defaultdict(set)
    after: dict[int, set[str]] = defaultdict(set)
    for record in records:
        touched_before, touched_after = touched(record, tree_a, tree_b)
        for i in touched_before:
            before[i].add(record.kind)
        for i in touched_after:
            after[i].add(record.kind)
    return dict(before), dict(after)


def touched(record: ChangeRecord, tree_a: Tree, tree_b: Tree) -> tuple[set[int], set[int]]:
    """The instances one record touches in A and in B.

    - A record touches its before_ref in A and its after_ref in B.
    - A moved subassembly moves everything below it, which gets no record
      of its own (D4 roll-up), so its descendants on each side are moved too.
    - An ambiguous record touches every candidate on each side, not only
      the matcher's pick.
    - A restructured record touches both parents and the regrouped parts.
    """
    touched_before = {record.before_ref} - {None}
    touched_after = {record.after_ref} - {None}
    if record.kind == "moved" and "subassembly" in record.detail:
        touched_before |= _descendants(tree_a, record.before_ref)
        touched_after |= _descendants(tree_b, record.after_ref)
    elif record.kind == "ambiguous":
        touched_before |= set(record.detail["candidates_before"])
        touched_after |= set(record.detail["candidates_after"])
    elif record.kind == "restructured":
        touched_before |= set(record.detail["parts_before"])
        touched_after |= set(record.detail["parts_after"])
    return touched_before, touched_after


def color_kind(changes: set[str]) -> str:
    """The one kind an instance is colored by: the first of COLOR_ORDER it has, else unchanged."""
    return next((kind for kind in COLOR_ORDER if kind in changes), UNCHANGED)


def _descendants(tree: Tree, instance_id: int) -> set[int]:
    """Every node below `instance_id`, not counting itself."""
    out: set[int] = set()
    stack = list(tree.nodes[instance_id].children)
    while stack:
        node = stack.pop()
        out.add(node)
        stack.extend(tree.nodes[node].children)
    return out
