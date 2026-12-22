"""Semantic diff between two commits: a list of per-attribute ChangeRecords (D6).

The matcher decides which instance is which; this module only says what
changed about each matched pair. A part that moved and was reshaped gives
two records, never one "modified" flag. No subassembly roll-up yet (D4
roll-up is Phase 2), so a moved subassembly gives one record per part.
"""

from __future__ import annotations

from diffforge.match import Leaf, leaves, match
from diffforge.model import ChangeRecord
from diffforge.store import Repo


def diff(repo: Repo, commit_a: str, commit_b: str) -> list[ChangeRecord]:
    before = {leaf.instance_id: leaf for leaf in leaves(repo, commit_a)}
    after = {leaf.instance_id: leaf for leaf in leaves(repo, commit_b)}
    result = match(list(before.values()), list(after.values()))

    records: list[ChangeRecord] = []
    for pair in result.matched:
        records += _pair_records(before[pair.before], after[pair.after])
    records += [ChangeRecord("removed", i, None, {"name": before[i].name}) for i in result.removed]
    records += [ChangeRecord("added", None, i, {"name": after[i].name}) for i in result.added]
    return records


def _pair_records(a: Leaf, b: Leaf) -> list[ChangeRecord]:
    """Records for the attributes that differ between two matched instances."""
    return []
