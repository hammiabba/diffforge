"""Subassembly roll-up (D4): fixtures, subassembly matching, moved roll-up, restructured."""

import dataclasses
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fixtures.make_subassembly_cases import (
    BRACKET_MOVE,
    FILES,
    MOUNT,
    MOUNT_MOVE,
    MOUNT_PARTS,
    MOUNT_RENAMED,
    MOUNT_RENAMED_OTHER,
    MOUNT_TURN_DEG,
    ROOT,
    WRAPPER,
)

from diffforge.diff import diff, hierarchy, match_subassemblies
from diffforge.ingest import load_assembly
from diffforge.match import leaves, match
from diffforge.model import Tree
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


@pytest.mark.parametrize("variant, name", [("mount_renamed", MOUNT_RENAMED), ("mount_renamed_other", MOUNT_RENAMED_OTHER)])
def test_renamed_fixtures_differ_from_the_base_only_in_the_mount_name(variant, name):
    renamed = load_assembly(FILES[variant])
    assert renamed.by_name(MOUNT) == []
    (mount,) = renamed.by_name(name)
    assert sorted(renamed.instances[c].name for c in mount.children) == MOUNT_PARTS
    base, other = _world(FILES["base"]), _world(FILES[variant])
    assert base.keys() == other.keys()
    for part in base:
        np.testing.assert_allclose(other[part], base[part], atol=1e-9)


# --- subassembly matching -----------------------------------------------------


def _subassembly_matching(repo, a, b) -> dict[str, str]:
    result = match(leaves(repo, a), leaves(repo, b))
    pairs = {p.before: p.after for p in result.matched}
    tree = lambda c: hierarchy(repo.read_tree(repo.read_commit(c).tree))  # noqa: E731
    names_a, names_b = _names(repo, a), _names(repo, b)
    return {names_a[x]: names_b[y] for x, y in match_subassemblies(tree(a), tree(b), pairs).pairs.items()}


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


# --- subassembly ties ------------------------------------------------------------


def test_wrapped_subassembly_is_one_ambiguous_record_and_nothing_else(repo):
    a, b = _commits(repo, "base", "wrapped")
    records = diff(repo, a, b)
    assert _kinds(records) == ["ambiguous"]
    (record,) = records
    names_a, names_b = _names(repo, a), _names(repo, b)
    assert [names_a[i] for i in record.detail["candidates_before"]] == [MOUNT]
    # Both candidates, outermost first.
    assert [names_b[i] for i in record.detail["candidates_after"]] == [WRAPPER, MOUNT]
    assert sorted(names_b[i] for i in record.detail["subassembly"]["parts_after"]) == MOUNT_PARTS

    text = render(records, leaves(repo, a), leaves(repo, b))
    assert text.splitlines()[0] == "5 parts before, 5 after: 3 unchanged, 1 ambiguous"
    assert (
        f"  subassemblies {MOUNT} -> {WRAPPER}, {MOUNT} (holding bracket, motor):"
        " cannot tell which is which; not reported as restructured\n" in text
    )


def test_unwrapping_a_subassembly_is_one_ambiguous_record(repo):
    a, b = _commits(repo, "wrapped", "base")
    (record,) = diff(repo, a, b)
    assert record.kind == "ambiguous"
    assert [_names(repo, a)[i] for i in record.detail["candidates_before"]] == [WRAPPER, MOUNT]


def test_same_wrapped_file_twice_has_no_changes(repo):
    # Equal chains pair outermost to outermost: no tie, no records.
    a, b = _commits(repo, "wrapped", "wrapped")
    assert diff(repo, a, b) == []


def _reordered(tree: Tree) -> tuple[Tree, dict[int, int]]:
    """The same tree with every child list reversed and ids renumbered depth-first.

    Stands in for another platform, where node hashes sort differently
    and so the same file gets other instance ids.
    """
    nodes, new_id = [], {}

    def visit(old: int, parent: int | None) -> int:
        nid = len(nodes)
        new_id[old] = nid
        nodes.append(None)
        children = tuple(visit(c, nid) for c in reversed(tree.nodes[old].children))
        nodes[nid] = dataclasses.replace(tree.nodes[old], instance_id=nid, parent=parent, children=children)
        return nid

    roots = tuple(visit(r, None) for r in reversed(tree.roots))
    return Tree(tree.hash, tuple(nodes), roots), new_id


def test_wrapper_tie_does_not_depend_on_instance_order(repo):
    a, b = _commits(repo, "base", "wrapped")
    pairs = {p.before: p.after for p in match(leaves(repo, a), leaves(repo, b)).matched}
    tree_a = repo.read_tree(repo.read_commit(a).tree)
    tree_b = repo.read_tree(repo.read_commit(b).tree)
    shuffled_a, ids_a = _reordered(tree_a)
    shuffled_b, ids_b = _reordered(tree_b)
    assert ids_a != {i: i for i in ids_a} and ids_b != {i: i for i in ids_b}

    def by_name(ta: Tree, tb: Tree, pairs: dict[int, int]):
        grouping = match_subassemblies(hierarchy(ta), hierarchy(tb), pairs)
        name_a = lambda i: ta.nodes[i].name  # noqa: E731
        name_b = lambda i: tb.nodes[i].name  # noqa: E731
        matched = sorted((name_a(s), name_b(t)) for s, t in grouping.pairs.items())
        ties = [
            ([name_a(s) for s in tie.before], [name_b(t) for t in tie.after], sorted(map(name_b, tie.parts_after)))
            for tie in grouping.ambiguous
        ]
        return matched, ties

    original = by_name(tree_a, tree_b, pairs)
    shuffled = by_name(shuffled_a, shuffled_b, {ids_a[x]: ids_b[y] for x, y in pairs.items()})
    assert original == shuffled == ([(ROOT, ROOT)], [([MOUNT], [WRAPPER, MOUNT], MOUNT_PARTS)])


# --- moved roll-up ----------------------------------------------------------------


def _unit(v) -> tuple:
    v = np.asarray(v, dtype=float)
    return tuple(v / np.linalg.norm(v))


def test_renamed_subassembly_is_one_renamed_record(repo):
    a, b = _commits(repo, "base", "mount_renamed")
    (record,) = diff(repo, a, b)
    assert record.kind == "renamed"
    assert (_names(repo, a)[record.before_ref], _names(repo, b)[record.after_ref]) == (MOUNT, MOUNT_RENAMED)
    assert (record.detail["before"], record.detail["after"]) == (MOUNT, MOUNT_RENAMED)
    sub = record.detail["subassembly"]
    assert sub["name"] == MOUNT_RENAMED
    assert sorted(_names(repo, a)[x] for x in sub["parts_before"]) == MOUNT_PARTS
    assert sorted(_names(repo, b)[y] for y in sub["parts_after"]) == MOUNT_PARTS


def test_renamed_subassembly_with_a_part_moved_inside_it(repo):
    a, b = _commits(repo, "base", "mount_renamed_bracket_moved")
    assert _kinds(diff(repo, a, b)) == ["moved", "renamed"]


def test_changelog_shows_a_subassembly_rename_on_one_line(repo):
    a, b = _commits(repo, "base", "mount_renamed")
    assert render(diff(repo, a, b), leaves(repo, a), leaves(repo, b)) == (
        "5 parts before, 5 after: 5 unchanged, 1 renamed\n"
        "\n"
        "Renamed\n"
        f"  {MOUNT_RENAMED} (subassembly, 2 parts): renamed from {MOUNT}\n"
    )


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
    expected = np.eye(4)
    expected[:3, 3] = MOUNT_MOVE
    np.testing.assert_allclose(detail["motion"], expected, atol=1e-9)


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
