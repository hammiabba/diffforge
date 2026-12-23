"""Three-way merge (Phase 3, part A): fixtures, the merge engine, history cases."""

from datetime import datetime, timedelta, timezone

import pytest
from fixtures.make_merge_cases import BRACKET_MOVE, FILES, VARIANTS

from diffforge.diff import diff
from diffforge.match import leaves
from diffforge.merge import three_way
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


# --- fixtures -----------------------------------------------------------------


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_each_variant_differs_from_the_base_by_exactly_its_changes(repo, variant):
    base = repo.commit(FILES["base"], "base").id
    other = repo.commit(FILES[variant], variant).id
    assert _named(repo, base, other) == sorted(EXPECTED_RECORD[c] for c in VARIANTS[variant])


# --- helpers --------------------------------------------------------------------


def _fork(repo, ours: str, theirs: str) -> tuple[str, str, str]:
    """main: base - ours, branch theirs: base - theirs (fixture variants). Returns the three ids."""
    base = repo.commit(FILES["base"], "base").id
    repo.branch("theirs")
    ours_id = repo.commit(FILES[ours], ours).id
    repo.switch("theirs")
    theirs_id = repo.commit(FILES[theirs], theirs).id
    repo.switch("main")
    return base, ours_id, theirs_id


def _expected(repo, variant: str) -> str:
    """Commit a variant on a side branch off the base, as the result a merge should match."""
    repo.branch(f"expected_{variant}", at=repo.log()[-1].id)
    repo.switch(f"expected_{variant}")
    commit_id = repo.commit(FILES[variant], f"expected {variant}").id
    repo.switch("main")
    return commit_id


def _merge_commit(repo, ours: str, theirs: str) -> tuple[str, str, str, str]:
    """Fork, merge clean, commit the merged tree on main. Returns base, ours, theirs, merged ids."""
    base, ours_id, theirs_id = _fork(repo, ours, theirs)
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
