"""Subassembly roll-up (D4): fixtures, subassembly matching, moved roll-up, restructured."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fixtures.make_subassembly_cases import BRACKET_MOVE, FILES, MOUNT, MOUNT_MOVE, MOUNT_PARTS, MOUNT_TURN_DEG, ROOT

from diffforge.diff import diff, hierarchy, match_subassemblies
from diffforge.ingest import load_assembly
from diffforge.match import leaves, match
from diffforge.report import render
from diffforge.store import Repo

SNAPSHOTS = Path(__file__).parent / "snapshots"


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())


def _commits(repo, before, after):
    return repo.commit(FILES[before], before).id, repo.commit(FILES[after], after).id


def _names(repo, commit_id) -> dict[int, str]:
    """Name per instance id, subassemblies included."""
    return {n.instance_id: n.name for n in repo.read_tree(repo.read_commit(commit_id).tree).nodes}


def _kinds(records) -> list[str]:
    return sorted(r.kind for r in records)


def _world(path) -> dict[str, np.ndarray]:
    return {i.name: i.world_transform for i in load_assembly(path).leaves()}


# --- fixtures -----------------------------------------------------------------


def test_grouped_fixture_has_the_mount_subassembly():
    assembly = load_assembly(FILES["base"])
    (mount,) = assembly.by_name(MOUNT)
    assert sorted(assembly.instances[c].name for c in mount.children) == MOUNT_PARTS
    assert assembly.instances[mount.parent].name == ROOT


def test_flattened_fixture_has_the_same_leaves_at_the_same_world_placements():
    flat = load_assembly(FILES["flattened"])
    assert flat.by_name(MOUNT) == []
    assert all(flat.instances[leaf.parent].name == ROOT for leaf in flat.leaves())
    grouped, flattened = _world(FILES["base"]), _world(FILES["flattened"])
    assert grouped.keys() == flattened.keys()
    for name in grouped:
        np.testing.assert_allclose(flattened[name], grouped[name], atol=1e-9)


# --- subassembly matching -----------------------------------------------------


def _subassembly_matching(repo, a, b) -> dict[str, str]:
    result = match(leaves(repo, a), leaves(repo, b))
    pairs = {p.before: p.after for p in result.matched}
    tree = lambda c: hierarchy(repo.read_tree(repo.read_commit(c).tree))  # noqa: E731
    names_a, names_b = _names(repo, a), _names(repo, b)
    return {names_a[x]: names_b[y] for x, y in match_subassemblies(tree(a), tree(b), pairs).items()}


def test_subassemblies_match_by_their_leaves(repo):
    a, b = _commits(repo, "base", "mount_and_bracket_moved")
    assert _subassembly_matching(repo, a, b) == {ROOT: ROOT, MOUNT: MOUNT}


def test_a_dissolved_subassembly_matches_nothing(repo):
    # The mount's two parts are 2 of the flat root's 5: not a majority.
    a, b = _commits(repo, "base", "flattened")
    assert _subassembly_matching(repo, a, b) == {ROOT: ROOT}


# --- restructured ---------------------------------------------------------------


def test_flattened_export_is_one_restructured_record_and_nothing_else(repo):
    a, b = _commits(repo, "base", "flattened")
    records = diff(repo, a, b)
    assert _kinds(records) == ["restructured"]
    (record,) = records
    names_a, names_b = _names(repo, a), _names(repo, b)
    assert (names_a[record.before_ref], names_b[record.after_ref]) == (MOUNT, ROOT)
    assert record.detail["parent_before"] == MOUNT
    assert record.detail["parent_after"] == ROOT
    assert sorted(names_a[i] for i in record.detail["parts_before"]) == MOUNT_PARTS
    assert sorted(names_b[i] for i in record.detail["parts_after"]) == MOUNT_PARTS


def test_grouping_a_flat_export_is_one_restructured_record(repo):
    a, b = _commits(repo, "flattened", "base")
    (record,) = diff(repo, a, b)
    assert record.kind == "restructured"
    assert (record.detail["parent_before"], record.detail["parent_after"]) == (ROOT, MOUNT)
    assert sorted(_names(repo, b)[i] for i in record.detail["parts_after"]) == MOUNT_PARTS


def test_same_grouping_is_not_restructured(repo):
    a, b = _commits(repo, "base", "mount_and_bracket_moved")
    assert "restructured" not in _kinds(diff(repo, a, b))


# --- moved roll-up ----------------------------------------------------------------


def _unit(v) -> tuple:
    v = np.asarray(v, dtype=float)
    return tuple(v / np.linalg.norm(v))


def test_subassembly_moved_as_a_whole_is_exactly_one_moved_record(repo):
    a, b = _commits(repo, "base", "mount_moved")
    (record,) = diff(repo, a, b)
    assert record.kind == "moved"
    names_a = _names(repo, a)
    assert names_a[record.before_ref] == MOUNT
    detail = record.detail
    assert detail["subassembly"]["name"] == MOUNT
    assert sorted(names_a[i] for i in detail["subassembly"]["parts_before"]) == MOUNT_PARTS
    assert detail["distance_mm"] == pytest.approx(np.linalg.norm(MOUNT_MOVE))
    assert detail["direction"] == pytest.approx(_unit(MOUNT_MOVE))
    assert detail["rotation_deg"] == pytest.approx(0.0, abs=1e-6)
    assert detail["basis"] == "parts"
    assert detail["relative_to"] is None


def test_moving_a_subassembly_back_is_one_record_the_other_way(repo):
    a, b = _commits(repo, "mount_moved", "base")
    (record,) = diff(repo, a, b)
    assert record.detail["subassembly"]["name"] == MOUNT
    assert record.detail["direction"] == pytest.approx(tuple(-v for v in _unit(MOUNT_MOVE)))


def test_subassembly_moved_and_one_child_moved_inside_it_is_two_records(repo):
    a, b = _commits(repo, "base", "mount_and_bracket_moved")
    records = diff(repo, a, b)
    assert _kinds(records) == ["moved", "moved"]
    (mount,) = [r for r in records if "subassembly" in r.detail]
    (child,) = [r for r in records if "subassembly" not in r.detail]

    assert mount.detail["subassembly"]["name"] == MOUNT
    assert mount.detail["distance_mm"] == pytest.approx(np.linalg.norm(MOUNT_MOVE))
    assert mount.detail["direction"] == pytest.approx(_unit(MOUNT_MOVE))
    # The parts disagree, so the move is the mount's own placement change.
    assert mount.detail["basis"] == "subassembly_frame"

    assert _names(repo, b)[child.after_ref] == "bracket"
    assert child.detail["distance_mm"] == pytest.approx(np.linalg.norm(BRACKET_MOVE))
    # In the mount's axes, the bracket moved along its X, even though the
    # mount is turned in the world.
    assert child.detail["direction"] == pytest.approx(_unit(BRACKET_MOVE), abs=1e-9)
    assert child.detail["relative_to"] == {"before": mount.before_ref, "after": mount.after_ref, "name": MOUNT}


def test_child_moved_inside_a_still_subassembly_is_a_world_move(repo):
    a, b = _commits(repo, "base", "bracket_moved")
    (record,) = diff(repo, a, b)
    assert _names(repo, b)[record.after_ref] == "bracket"
    assert record.detail["relative_to"] is None
    turn = np.radians(MOUNT_TURN_DEG)
    world = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]) @ BRACKET_MOVE
    assert record.detail["direction"] == pytest.approx(_unit(world), abs=1e-9)


def test_flattened_export_has_no_moved_or_geometry_records(repo):
    a, b = _commits(repo, "base", "flattened")
    assert not {"moved", "geometry_changed"} & set(_kinds(diff(repo, a, b)))


# --- changelog snapshots ----------------------------------------------------------


@pytest.mark.parametrize("before, after", [("base", "flattened"), ("base", "mount_moved"), ("base", "mount_and_bracket_moved")])
def test_changelog_matches_snapshot(repo, before, after):
    a, b = _commits(repo, before, after)
    text = render(diff(repo, a, b), leaves(repo, a), leaves(repo, b))
    assert text == (SNAPSHOTS / f"sub_{after}_changelog.txt").read_text()
