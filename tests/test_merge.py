"""Three-way merge (Phase 3): fixtures, the merge engine, history cases, consistency."""

import dataclasses
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fixtures.make_interference_cases import FILES as HOLES
from fixtures.make_interference_cases import PLATE_SIZE, SHAFT_RADIUS
from fixtures.make_match_cases import FILES as CASES
from fixtures.make_merge_cases import (
    ADDED_BOLT,
    ADDED_BOLT_AT,
    ADDED_BOLT_ELSEWHERE,
    BRACKET_AT,
    BRACKET_MOVE,
    BRACKET_MOVE_ONTO_BOLT,
    FILES,
    VARIANTS,
)
from fixtures.make_subassembly_cases import FILES as SUB
from fixtures.make_subassembly_cases import MOUNT, MOUNT_PARTS, MOUNT_RENAMED, WRAPPER

import diffforge.merge
from diffforge.diff import compare, diff
from diffforge.match import leaves
from diffforge.merge import Take, merge, three_way
from diffforge.model import ChangeRecord
from diffforge.report import render_conflicts
from diffforge.store import Repo

# The record each fixture change gives in a diff from the base: (kind, part name).
EXPECTED_RECORD = {
    "bracket_moved": ("moved", "bracket"),
    "bracket_moved_other": ("moved", "bracket"),
    "bracket_reshaped": ("geometry_changed", "bracket"),
    "plate_renamed": ("renamed", "deck"),
    "pin_longer": ("geometry_changed", "pin"),
    "pin_aluminium": ("material_changed", "pin"),
    "washer_removed": ("removed", "washer"),
    "washer_moved": ("moved", "washer"),
    "bolt_added": ("added", "bolt_3"),
    "bolt_added_elsewhere": ("added", "bolt_3"),
    "bolt_added_other_name": ("added", "bolt_4"),
    "bracket_moved_onto_bolt": ("moved", "bracket"),
}


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())


def _named(repo, a: str, b: str) -> list[tuple[str, str]]:
    """(kind, part name) per record of diff(a, b): the name before for removed, after otherwise."""
    names_a = {leaf.instance_id: leaf.name for leaf in leaves(repo, a)}
    names_b = {leaf.instance_id: leaf.name for leaf in leaves(repo, b)}
    out = []
    for r in diff(repo, a, b):
        out.append((r.kind, names_a[r.before_ref] if r.kind == "removed" else names_b[r.after_ref]))
    return sorted(out)


def _changes(repo, a: str, b: str) -> list[tuple]:
    """diff(a, b) as (kind, part name, the values that changed), rounded so two diffs can be compared."""
    names_a = {leaf.instance_id: leaf.name for leaf in leaves(repo, a)}
    names_b = {leaf.instance_id: leaf.name for leaf in leaves(repo, b)}
    out = []
    for r in diff(repo, a, b):
        name = names_a[r.before_ref] if r.kind == "removed" else names_b[r.after_ref]
        d = r.detail
        if r.kind == "moved":
            direction = None if d["direction"] is None else tuple(round(v, 6) for v in d["direction"])
            values = (round(d["distance_mm"], 6), direction, round(d["rotation_deg"] or 0.0, 4))
        elif r.kind == "geometry_changed":
            values = (tuple(sorted(d["fields"])), round(d["volume_delta"], 3), round(d["area_delta"], 3))
        elif r.kind in ("renamed", "material_changed"):
            values = (str(d["before"]), str(d["after"]))
        else:
            values = ()
        out.append((r.kind, name, values))
    return sorted(out)


# --- fixtures -----------------------------------------------------------------


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_each_variant_differs_from_the_base_by_exactly_its_changes(repo, variant):
    base = repo.commit(FILES["base"], "base").id
    other = repo.commit(FILES[variant], variant).id
    assert _named(repo, base, other) == sorted(EXPECTED_RECORD[c] for c in VARIANTS[variant])


# --- helpers --------------------------------------------------------------------


def _fork(repo, ours: str, theirs: str, files=FILES, base="base") -> tuple[str, str, str]:
    """main: base - ours, branch theirs: base - theirs (fixture variants). Returns the three ids."""
    base = repo.commit(files[base], "base").id
    repo.branch("theirs")
    ours_id = repo.commit(files[ours], ours).id
    repo.switch("theirs")
    theirs_id = repo.commit(files[theirs], theirs).id
    repo.switch("main")
    return base, ours_id, theirs_id


def _expected(repo, variant: str, files=FILES) -> str:
    """Commit a variant on a side branch off the base, as the result a merge should match."""
    repo.branch(f"expected_{variant}", at=repo.log()[-1].id)
    repo.switch(f"expected_{variant}")
    commit_id = repo.commit(files[variant], f"expected {variant}").id
    repo.switch("main")
    return commit_id


def _merge_commit(repo, ours: str, theirs: str, files=FILES, base="base") -> tuple[str, str, str, str]:
    """Fork, merge clean, commit the merged tree on main. Returns base, ours, theirs, merged ids."""
    base, ours_id, theirs_id = _fork(repo, ours, theirs, files, base)
    outcome = three_way(repo, base, ours_id, theirs_id)
    assert outcome.conflicts == ()
    merged = repo.commit_merge(repo.write_tree(outcome.nodes, outcome.roots), theirs_id, "merge").id
    return base, ours_id, theirs_id, merged


# --- leaf attributes --------------------------------------------------------------


@pytest.mark.parametrize("ours, theirs", [("bracket_moved", "bracket_reshaped"), ("bracket_reshaped", "bracket_moved")])
def test_moved_on_one_branch_and_reshaped_on_the_other_merges_to_both(repo, ours, theirs):
    base, _, _, merged = _merge_commit(repo, ours, theirs)
    assert _named(repo, base, merged) == [("geometry_changed", "bracket"), ("moved", "bracket")]
    assert diff(repo, merged, _expected(repo, "bracket_moved_reshaped")) == []


def test_the_same_move_on_both_branches_is_applied_once(repo):
    base, _, _, merged = _merge_commit(repo, "bracket_moved", "bracket_moved_pin_longer")
    (moved,) = [r for r in diff(repo, base, merged) if r.kind == "moved"]
    assert moved.detail["distance_mm"] == pytest.approx(sum(v * v for v in BRACKET_MOVE) ** 0.5)
    assert diff(repo, merged, _expected(repo, "bracket_moved_pin_longer")) == []


def test_different_moves_of_one_part_are_one_conflict(repo):
    base, ours_id, theirs_id = _fork(repo, "bracket_moved", "bracket_moved_other")
    outcome = three_way(repo, base, ours_id, theirs_id)
    (conflict,) = outcome.conflicts
    assert conflict.kind == "moved"
    assert {leaf.instance_id: leaf.name for leaf in leaves(repo, base)}[conflict.base_ref] == "bracket"
    assert [r.kind for r in conflict.ours] == ["moved"]
    assert [r.kind for r in conflict.theirs] == ["moved"]
    assert outcome.nodes == () and outcome.roots == ()


@pytest.mark.parametrize("ours, theirs", [("washer_removed", "washer_moved"), ("washer_moved", "washer_removed")])
def test_removed_on_one_branch_and_moved_on_the_other_is_a_conflict(repo, ours, theirs):
    base, ours_id, theirs_id = _fork(repo, ours, theirs)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "removed"
    assert {leaf.instance_id: leaf.name for leaf in leaves(repo, base)}[conflict.base_ref] == "washer"
    removed, moved = (conflict.ours, conflict.theirs) if ours == "washer_removed" else (conflict.theirs, conflict.ours)
    assert [r.kind for r in removed] == ["removed"]
    assert [r.kind for r in moved] == ["moved"]


def test_removed_on_one_branch_and_untouched_on_the_other_is_removed(repo):
    base, _, _, merged = _merge_commit(repo, "washer_removed", "bracket_moved")
    assert _named(repo, base, merged) == [("moved", "bracket"), ("removed", "washer")]


def test_merging_the_same_changes_from_both_sides_gives_that_result(repo):
    base, ours_id, _ = _fork(repo, "bracket_moved", "base")
    outcome = three_way(repo, base, ours_id, ours_id)
    assert outcome.conflicts == ()
    merged = repo.commit_merge(repo.write_tree(outcome.nodes, outcome.roots), ours_id, "merge").id
    assert diff(repo, ours_id, merged) == []


# --- subassemblies --------------------------------------------------------------


def _base_names(repo, commit_id) -> dict[int, str]:
    """Name per instance id, subassemblies included."""
    return {n.instance_id: n.name for n in repo.read_tree(repo.read_commit(commit_id).tree).nodes}


@pytest.mark.parametrize("ours, theirs", [("mount_moved", "bracket_moved"), ("bracket_moved", "mount_moved")])
def test_subassembly_moved_on_one_branch_and_a_part_inside_it_on_the_other(repo, ours, theirs):
    # The bracket's move is relative to the mount, so it follows the
    # mount's move from the other branch.
    _, _, _, merged = _merge_commit(repo, ours, theirs, SUB)
    assert diff(repo, merged, _expected(repo, "mount_and_bracket_moved", SUB)) == []


def test_the_same_subassembly_move_on_both_branches_is_applied_once(repo):
    _, _, _, merged = _merge_commit(repo, "mount_moved", "mount_and_bracket_moved", SUB)
    assert diff(repo, merged, _expected(repo, "mount_and_bracket_moved", SUB)) == []


def test_different_moves_of_one_subassembly_are_one_conflict(repo):
    base, ours_id, theirs_id = _fork(repo, "mount_moved", "mount_moved_other", SUB)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "moved"
    assert _base_names(repo, base)[conflict.base_ref] == MOUNT
    assert all("subassembly" in r.detail for r in conflict.ours + conflict.theirs)


def test_subassembly_removed_on_one_branch_and_moved_on_the_other_is_one_conflict(repo):
    base, ours_id, theirs_id = _fork(repo, "mount_removed", "mount_moved", SUB)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "removed"
    assert _base_names(repo, base)[conflict.base_ref] == MOUNT
    assert sorted(r.kind for r in conflict.ours) == ["removed", "removed"]
    assert [r.kind for r in conflict.theirs] == ["moved"]


def test_a_subassembly_whose_parts_are_all_removed_is_dropped(repo):
    _, _, _, merged = _merge_commit(repo, "mount_removed", "base", SUB)
    assert MOUNT not in _base_names(repo, merged).values()
    assert diff(repo, merged, _expected(repo, "mount_removed", SUB)) == []


@pytest.mark.parametrize("ours, theirs", [("mount_renamed", "bracket_moved"), ("bracket_moved", "mount_renamed")])
def test_a_subassembly_renamed_on_one_branch_keeps_its_new_name(repo, ours, theirs):
    _, _, _, merged = _merge_commit(repo, ours, theirs, SUB)
    names = _base_names(repo, merged).values()
    assert MOUNT_RENAMED in names and MOUNT not in names
    assert diff(repo, merged, _expected(repo, "mount_renamed_bracket_moved", SUB)) == []


def test_the_same_subassembly_rename_on_both_branches_is_applied_once(repo):
    _, _, _, merged = _merge_commit(repo, "mount_renamed", "mount_renamed_bracket_moved", SUB)
    assert diff(repo, merged, _expected(repo, "mount_renamed_bracket_moved", SUB)) == []


def test_different_renames_of_one_subassembly_are_one_conflict(repo):
    base, ours_id, theirs_id = _fork(repo, "mount_renamed", "mount_renamed_other", SUB)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "renamed"
    assert _base_names(repo, base)[conflict.base_ref] == MOUNT
    assert [r.kind for r in conflict.ours] == [r.kind for r in conflict.theirs] == ["renamed"]


def test_subassembly_removed_on_one_branch_and_renamed_on_the_other_is_one_conflict(repo):
    base, ours_id, theirs_id = _fork(repo, "mount_removed", "mount_renamed", SUB)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "removed"
    assert _base_names(repo, base)[conflict.base_ref] == MOUNT
    assert [r.kind for r in conflict.theirs] == ["renamed"]


# --- additions ------------------------------------------------------------------


def test_the_same_bolt_added_on_both_branches_is_added_once(repo):
    base, _, _, merged = _merge_commit(repo, "bolt_added", "bolt_added_pin_longer")
    assert _named(repo, base, merged) == [("added", "bolt_3"), ("geometry_changed", "pin")]
    assert diff(repo, merged, _expected(repo, "bolt_added_pin_longer")) == []


def test_disjoint_changes_merge_cleanly_and_each_side_sees_the_other(repo):
    base, ours_id, theirs_id, merged = _merge_commit(repo, "ours_disjoint", "theirs_disjoint")
    # From ours, the merge adds exactly theirs' changes, and the other way round.
    assert _changes(repo, ours_id, merged) == _changes(repo, base, theirs_id)
    assert _changes(repo, theirs_id, merged) == _changes(repo, base, ours_id)
    assert diff(repo, merged, _expected(repo, "disjoint_merged")) == []


def test_the_same_bolt_added_in_two_different_holes_is_two_bolts(repo):
    base, ours_id, theirs_id, merged = _merge_commit(repo, "bolt_added", "bolt_added_elsewhere")
    assert _named(repo, base, merged) == [("added", "bolt_3"), ("added", "bolt_3")]
    # From each side, the merge adds exactly the other side's bolt, where it put it.
    assert _changes(repo, ours_id, merged) == _changes(repo, base, theirs_id)
    assert _changes(repo, theirs_id, merged) == _changes(repo, base, ours_id)
    holes = sorted(tuple(round(row[3]) for row in leaf.placement[:3]) for leaf in leaves(repo, merged) if leaf.name == ADDED_BOLT)
    assert holes == sorted([ADDED_BOLT_AT, ADDED_BOLT_ELSEWHERE])


def test_an_added_subassembly_is_added_with_its_parts(repo):
    # The base has no motor mount; ours adds it, bracket and motor inside.
    _, _, _, merged = _merge_commit(repo, "base", "mount_removed", SUB, base="mount_removed")
    assert MOUNT in _base_names(repo, merged).values()
    assert diff(repo, merged, _expected(repo, "base", SUB)) == []


# --- what cannot be identified ----------------------------------------------------


def test_an_ambiguous_match_on_one_branch_is_a_conflict(repo):
    # Ours swaps two near-identical stacked shims: the diff cannot tell a
    # swap from two 1% reshapes. Theirs renames the bolts, which merges.
    base, ours_id, theirs_id = _fork(repo, "shims_swapped", "bolts_reordered", CASES)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "ambiguous"
    assert conflict.theirs == ()
    # The diff gives one record per untrusted pair; they describe one tie.
    assert [r.kind for r in conflict.ours] == ["ambiguous", "ambiguous"]
    names = {leaf.instance_id: leaf.name for leaf in leaves(repo, base)}
    assert [names[i] for i in conflict.ours[0].detail["candidates_before"]] == ["shim", "shim"]


def test_a_restructure_on_one_branch_is_a_conflict_for_its_parts(repo):
    # Ours flattens the mount; theirs moves the bracket inside it. The
    # bracket's move is not reported separately: its grouping is the conflict.
    base, ours_id, theirs_id = _fork(repo, "flattened", "bracket_moved", SUB)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "restructured"
    assert _base_names(repo, base)[conflict.base_ref] == MOUNT
    (record,) = conflict.ours
    assert sorted(_base_names(repo, base)[i] for i in record.detail["parts_before"]) == MOUNT_PARTS


def test_a_subassembly_tie_is_a_conflict(repo):
    # Ours wraps the mount in a carrier that holds nothing else, so which
    # of the two is the old mount cannot be told.
    base, ours_id, theirs_id = _fork(repo, "wrapped", "bracket_moved", SUB)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "ambiguous"
    (record,) = conflict.ours
    assert [_base_names(repo, ours_id)[i] for i in record.detail["candidates_after"]] == [WRAPPER, MOUNT]


# --- matching consistency -----------------------------------------------------------


def _tamper(monkeypatch, commit_id: str, change) -> None:
    """Make the merge's diff from the base to `commit_id` go through `change` first."""

    def tampered(repo, a, b):
        comparison = compare(repo, a, b)
        return change(comparison) if b == commit_id else comparison

    monkeypatch.setattr(diffforge.merge, "compare", tampered)


def _claim_pin_as_added(c):
    """The diff also calls the base pin's partner an addition: matched and added at once."""
    (y,) = [p.after for p in c.matching.matched if c.after[p.after].name == "pin"]
    return dataclasses.replace(c, records=[*c.records, ChangeRecord("added", None, y, {"name": "pin"})])


def _lose_the_washer(c):
    """The diff drops its removed record: the base washer has no fate at all."""
    return dataclasses.replace(c, records=[r for r in c.records if r.kind != "removed"])


def test_a_part_claimed_as_both_matched_and_added_is_a_conflict(repo, monkeypatch):
    base, ours_id, theirs_id = _fork(repo, "bracket_moved", "bolt_added")
    _tamper(monkeypatch, theirs_id, _claim_pin_as_added)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "inconsistent"
    assert conflict.message == "theirs: pin is matched to base pin and added"


def test_a_base_part_with_no_fate_is_a_conflict(repo, monkeypatch):
    base, ours_id, theirs_id = _fork(repo, "washer_removed", "bolt_added")
    _tamper(monkeypatch, ours_id, _lose_the_washer)
    (conflict,) = three_way(repo, base, ours_id, theirs_id).conflicts
    assert conflict.kind == "inconsistent"
    assert conflict.message == "ours: base part washer is neither matched, removed nor ambiguous"


def test_an_inconsistent_matching_writes_no_commit(repo, monkeypatch):
    _, ours_id, theirs_id = _fork(repo, "bracket_moved", "bolt_added")
    _tamper(monkeypatch, theirs_id, _claim_pin_as_added)
    objects = _objects(repo)
    result = merge(repo, "theirs")
    assert (result.status, result.commit) == ("conflicts", None)
    assert [c.kind for c in result.conflicts] == ["inconsistent"]
    assert repo.head() == ours_id
    assert _objects(repo) == objects


def test_report_shows_an_inconsistent_matching(repo, monkeypatch):
    base, ours_id, theirs_id = _fork(repo, "bracket_moved", "bolt_added")
    _tamper(monkeypatch, theirs_id, _claim_pin_as_added)
    conflicts = list(three_way(repo, base, ours_id, theirs_id).conflicts)
    text = render_conflicts(conflicts, leaves(repo, base), leaves(repo, ours_id), leaves(repo, theirs_id), _base_names(repo, base))
    assert text == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  matching is inconsistent: theirs: pin is matched to base pin and added\n"
    )


# --- merge(): history cases and the merge commit -------------------------------


def _objects(repo) -> set[str]:
    return {p.name for p in repo.objects.iterdir()}


def test_a_clean_merge_is_committed_with_ours_then_theirs_as_parents(repo):
    base, ours_id, theirs_id = _fork(repo, "bracket_moved", "bracket_reshaped")
    result = merge(repo, "theirs")
    assert (result.status, result.base, result.conflicts) == ("merged", base, ())
    commit = repo.read_commit(result.commit)
    assert commit.parents == (ours_id, theirs_id)
    assert commit.message == "Merge theirs into main"
    assert repo.head() == result.commit
    assert repo.resolve("theirs") == theirs_id
    # log follows first parents: the merge, then main's own history.
    assert [c.message for c in repo.log()] == ["Merge theirs into main", "bracket_moved", "base"]
    assert diff(repo, result.commit, _expected(repo, "bracket_moved_reshaped")) == []


def test_a_merge_with_conflicts_writes_nothing(repo):
    _, ours_id, _ = _fork(repo, "bracket_moved", "bracket_moved_other")
    objects = _objects(repo)
    result = merge(repo, "theirs")
    assert (result.status, result.commit) == ("conflicts", None)
    assert [c.kind for c in result.conflicts] == ["moved"]
    assert repo.head() == ours_id
    assert _objects(repo) == objects


def test_merging_an_ancestor_is_already_up_to_date(repo):
    base, ours_id, _ = _fork(repo, "bracket_moved", "bracket_reshaped")
    repo.branch("old", at=base)
    objects = _objects(repo)
    result = merge(repo, "old")
    assert (result.status, result.commit) == ("up_to_date", ours_id)
    assert merge(repo, "main").status == "up_to_date"
    assert repo.head() == ours_id
    assert _objects(repo) == objects


def test_merging_a_descendant_fast_forwards(repo):
    base, ours_id, _ = _fork(repo, "bracket_moved", "bracket_reshaped")
    repo.branch("behind", at=base)
    repo.switch("behind")
    objects = _objects(repo)
    result = merge(repo, "main")
    assert (result.status, result.commit, result.base) == ("fast_forward", ours_id, base)
    assert repo.head() == ours_id
    assert _objects(repo) == objects  # no merge commit


def test_a_merge_with_two_nearest_bases_is_refused(repo):
    _, ours_id, theirs_id = _fork(repo, "bracket_moved", "bracket_reshaped")
    # Each branch merges the other's tip (criss-cross): ours and theirs are
    # both nearest common ancestors of the two merges.
    x = repo._write_commit(repo.read_commit(ours_id).tree, [ours_id, theirs_id], "x")
    y = repo._write_commit(repo.read_commit(theirs_id).tree, [theirs_id, ours_id], "y")
    repo.branch("x", at=x.id)
    repo.branch("y", at=y.id)
    repo.switch("x")
    objects = _objects(repo)
    with pytest.raises(ValueError, match="cannot merge y: several merge bases"):
        merge(repo, "y")
    assert repo.head() == x.id
    assert _objects(repo) == objects


def test_unrelated_histories_are_refused(repo):
    base = repo.commit(FILES["base"], "base")
    lone = repo._write_commit(base.tree, [], "second root")
    repo.branch("lone", at=lone.id)
    with pytest.raises(ValueError, match="no common history"):
        merge(repo, "lone")


def test_a_branch_with_no_commits_cannot_merge(repo):
    with pytest.raises(ValueError, match="no commits"):
        merge(repo, "main")


# --- resolving conflicts ------------------------------------------------------------


@pytest.mark.parametrize(
    "take, winner",
    [(Take("ours"), "ours"), (Take("theirs"), "theirs"), (Take(parts={"bracket": "theirs"}), "theirs")],
)
def test_taking_a_side_resolves_different_moves(repo, take, winner):
    _, ours_id, theirs_id = _fork(repo, "bracket_moved", "bracket_moved_other")
    result = merge(repo, "theirs", take)
    assert (result.status, result.conflicts) == ("merged", ())
    assert diff(repo, result.commit, ours_id if winner == "ours" else theirs_id) == []
    assert repo.read_commit(result.commit).message == (
        "Merge theirs into main\n"
        "\n"
        "Resolved conflicts:\n"
        f"  bracket: moved differently on the two branches; took {winner}"
    )
    assert repo.read_commit(result.commit).parents == (ours_id, theirs_id)


@pytest.mark.parametrize("winner", ["ours", "theirs"])
def test_taking_a_side_resolves_a_removal_against_a_move(repo, winner):
    # Ours removed the washer, theirs moved it.
    _, ours_id, theirs_id = _fork(repo, "washer_removed", "washer_moved")
    result = merge(repo, "theirs", Take(winner))
    assert result.status == "merged"
    assert diff(repo, result.commit, ours_id if winner == "ours" else theirs_id) == []


@pytest.mark.parametrize("winner", ["ours", "theirs"])
def test_taking_a_side_resolves_two_different_additions(repo, winner):
    _, ours_id, theirs_id = _fork(repo, "bolt_added", "bolt_added_other_name")
    result = merge(repo, "theirs", Take(parts={"bolt_3": winner}))
    assert result.status == "merged"
    assert diff(repo, result.commit, ours_id if winner == "ours" else theirs_id) == []


@pytest.mark.parametrize("winner", ["ours", "theirs"])
def test_taking_a_side_resolves_a_removed_subassembly_against_its_move(repo, winner):
    # Ours removed the mount with its parts, theirs moved it.
    _, ours_id, theirs_id = _fork(repo, "mount_removed", "mount_moved", SUB)
    result = merge(repo, "theirs", Take(parts={MOUNT: winner}))
    assert result.status == "merged"
    assert diff(repo, result.commit, ours_id if winner == "ours" else theirs_id) == []


def test_conflicts_no_side_can_settle_stay_unresolved(repo):
    # An ambiguous match is not a choice between two versions of a part.
    _, ours_id, _ = _fork(repo, "shims_swapped", "bolts_reordered", CASES)
    objects = _objects(repo)
    result = merge(repo, "theirs", Take("ours"))
    assert (result.status, result.commit, result.resolved) == ("conflicts", None, ())
    assert [c.kind for c in result.conflicts] == ["ambiguous"]
    assert repo.head() == ours_id
    assert _objects(repo) == objects


def test_taking_a_side_for_a_part_with_no_conflict_is_refused(repo):
    _, ours_id, _ = _fork(repo, "bracket_moved", "bracket_moved_other")
    objects = _objects(repo)
    with pytest.raises(ValueError, match="no conflict to resolve on pin"):
        merge(repo, "theirs", Take(parts={"bracket": "ours", "pin": "theirs"}))
    assert repo.head() == ours_id
    assert _objects(repo) == objects


def test_a_side_must_be_ours_or_theirs():
    with pytest.raises(ValueError, match="choose ours or theirs"):
        Take(parts={"bracket": "mine"})


# --- interference -----------------------------------------------------------------


def _bolt_head_under_bracket_mm3() -> float:
    """Volume bolt_3's head shares with the bracket moved onto it, from the fixture's geometry.

    The head is a disc of radius 5, 4 mm tall, centred at y = -35 (the
    bolt at ADDED_BOLT_AT). The bracket, 12 mm deep in Y and centred at
    y = BRACKET_AT + BRACKET_MOVE_ONTO_BOLT = -38, covers the head up to
    y = -32, so the disc loses the segment beyond a chord 3 mm from its
    centre. The bracket's hole is higher up and misses the head.
    """
    radius, height = 5.0, 4.0
    bracket_edge = BRACKET_AT[1] + BRACKET_MOVE_ONTO_BOLT[1] + 12 / 2
    d = bracket_edge - ADDED_BOLT_AT[1]
    segment = radius**2 * np.arccos(d / radius) - d * np.sqrt(radius**2 - d**2)
    return height * (np.pi * radius**2 - segment)


def test_a_bracket_moved_onto_a_bolt_added_on_the_other_branch_is_one_warning(repo):
    _fork(repo, "bracket_moved_onto_bolt", "bolt_added")
    result = merge(repo, "theirs")
    assert (result.status, result.conflicts) == ("merged", ())
    assert [i.parts for i in result.interferences] == [("bolt_3", "bracket")]
    assert result.interferences[0].volume_mm3 == pytest.approx(_bolt_head_under_bracket_mm3(), rel=1e-6)


@pytest.mark.parametrize(
    "ours, theirs",
    [("ours_disjoint", "theirs_disjoint"), ("bolt_added", "bolt_added_elsewhere"), ("bracket_moved", "bracket_reshaped")],
)
def test_merges_that_put_nothing_into_anything_have_no_warnings(repo, ours, theirs):
    # The bolts pass through the plate and the bracket's box dips into it
    # on both branches already, so those overlaps are not the merge's doing.
    _fork(repo, ours, theirs)
    result = merge(repo, "theirs")
    assert (result.status, result.interferences) == ("merged", ())


def test_a_resolved_merge_is_checked_too(repo):
    # The two moves of the bracket conflict; theirs also adds the bolt.
    # Taking ours puts the bracket on theirs' bolt.
    _fork(repo, "bracket_moved_onto_bolt", "bracket_moved_other_bolt_added")
    result = merge(repo, "theirs", Take("ours"))
    assert (result.status, [r.part for r in result.resolved]) == ("merged", ["bracket"])
    assert [i.parts for i in result.interferences] == [("bolt_3", "bracket")]


def test_a_bolt_the_merge_pushes_out_of_its_hole_into_the_plate_is_one_warning(repo):
    # Ours moves bolt_1 into the empty middle hole; theirs fills that hole.
    # Both bolts sit in clearance holes on every branch, so their boxes
    # overlap the plate's while they share no volume with it. Only bolt_1
    # ends up in solid plate, and only in the merge; bolt_2 is untouched.
    _fork(repo, "bolt_moved", "hole_filled", files=HOLES)
    result = merge(repo, "theirs")
    assert (result.status, result.conflicts) == ("merged", ())
    assert [i.parts for i in result.interferences] == [("bolt_1", "plate")]
    shaft_in_plate = np.pi * SHAFT_RADIUS**2 * PLATE_SIZE[2]
    assert result.interferences[0].volume_mm3 == pytest.approx(shaft_in_plate, rel=1e-6)
    assert result.interferences[0].branch_volume_mm3 == 0.0


def test_bolts_left_in_their_holes_give_no_warning(repo):
    # Theirs fills the empty middle hole and ours renames bolt_2: each
    # bolt's box still overlaps the plate's in the merge, but neither
    # bolt shares volume with it.
    _fork(repo, "bolt_renamed", "hole_filled", files=HOLES)
    result = merge(repo, "theirs")
    assert (result.status, result.interferences) == ("merged", ())


# --- conflict report --------------------------------------------------------------


def _report(repo, ours: str, theirs: str, files=FILES) -> str:
    base, ours_id, theirs_id = _fork(repo, ours, theirs, files)
    conflicts = three_way(repo, base, ours_id, theirs_id).conflicts
    names = _base_names(repo, base)
    return render_conflicts(list(conflicts), leaves(repo, base), leaves(repo, ours_id), leaves(repo, theirs_id), names)


def test_report_shows_both_moves_of_a_part(repo):
    assert _report(repo, "bracket_moved", "bracket_moved_other") == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  bracket: moved differently on the two branches\n"
        "    ours:   moved 5.0 mm +X\n"
        "    theirs: moved 6.0 mm +Y\n"
    )


def test_report_shows_a_removal_against_a_change(repo):
    assert _report(repo, "washer_removed", "washer_moved") == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  washer: removed on one branch, changed on the other\n"
        "    ours:   removed\n"
        "    theirs: moved 10.0 mm -Y\n"
    )


def test_report_shows_two_additions_that_differ_by_name(repo):
    assert _report(repo, "bolt_added", "bolt_added_other_name") == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  bolt_3: added on both branches, differently\n"
        "    ours:   added\n"
        "    theirs: added\n"
        "    theirs differs from ours: renamed from bolt_3\n"
    )


def test_report_shows_a_removed_subassembly_against_its_move(repo):
    assert _report(repo, "mount_removed", "mount_moved", SUB) == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  motor_mount (subassembly): removed on one branch, changed on the other\n"
        "    ours:   removed, with all its parts (bracket, motor)\n"
        "    theirs: moved 12.0 mm +Y\n"
    )


def test_report_shows_two_renames_of_a_subassembly(repo):
    assert _report(repo, "mount_renamed", "mount_renamed_other", SUB) == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  motor_mount (subassembly): renamed differently on the two branches\n"
        "    ours:   renamed to drive_mount\n"
        "    theirs: renamed to motor_carrier\n"
    )


def test_report_shows_a_regrouping(repo):
    assert _report(repo, "flattened", "bracket_moved", SUB) == (
        "1 conflict; no merge commit written.\n"
        "\n"
        "  bracket, motor: regrouped on one branch; merging a regrouping is not supported yet\n"
        "    ours:   regrouped from motor_mount into rig\n"
    )


def test_report_shows_an_ambiguous_match_like_the_changelog(repo):
    # Duplicate names carry instance ids, which differ between platforms,
    # so only the wording is checked here.
    lines = _report(repo, "shims_swapped", "bolts_reordered", CASES).splitlines()
    assert lines[0] == "1 conflict; no merge commit written."
    assert lines[2].endswith(": cannot tell which part is which")
    assert lines[3].startswith("    ours:   shim #")
    assert lines[3].endswith(": cannot tell which is which; not reported as changed")
    assert len(lines) == 4
