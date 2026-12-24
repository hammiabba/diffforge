"""One change kind per instance, folded from the diff's records, for coloring."""

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fixtures.make_match_cases import FILES as MATCH
from fixtures.make_subassembly_cases import FILES as SUB
from fixtures.make_subassembly_cases import MOUNT, MOUNT_PARTS

from diffforge.diff import diff
from diffforge.model import ChangeRecord
from diffforge.store import Repo
from diffforge.view import COLOR_ORDER, color_kind, instance_changes, touched

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=lambda: datetime(2026, 12, 24, tzinfo=timezone.utc))


def _changes_by_name(repo: Repo, a: Path, b: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """instance_changes for a diff of two files, keyed by instance name on each side.

    Every instance is listed, those no record touches with an empty set.
    """
    ia, ib = repo.commit(a, "a").id, repo.commit(b, "b").id
    tree_a = repo.read_tree(repo.read_commit(ia).tree)
    tree_b = repo.read_tree(repo.read_commit(ib).tree)
    before, after = instance_changes(diff(repo, ia, ib), tree_a, tree_b)
    by_name = lambda tree, found: {n.name: found.get(n.instance_id, set()) for n in tree.nodes}  # noqa: E731
    return by_name(tree_a, before), by_name(tree_b, after)


def test_demo_pair(repo):
    # The run_demo.py ground truth: the plate's hole grows, the bolt moves
    # 5 mm, the washer is swapped for a nut, and three parts are renamed.
    before, after = _changes_by_name(repo, FIXTURES / "demo_a.step", FIXTURES / "demo_b.step")
    assert before["mount_plate"] == after["plate"] == {"geometry_changed", "renamed"}
    assert before["bolt"] == after["bolt_m5"] == {"moved", "renamed"}
    assert before["base"] == after["base_block"] == {"renamed"}
    assert (before["washer"], after["nut"]) == ({"removed"}, {"added"})
    assert color_kind(before["mount_plate"]) == "geometry_changed"
    assert color_kind(before["bolt"]) == "moved"
    assert color_kind(before["base"]) == "renamed"


def test_a_moved_subassembly_moves_everything_below_it(repo):
    # The roll-up gives one record for the mount and none for its parts.
    before, after = _changes_by_name(repo, SUB["base"], SUB["mount_moved"])
    for side in (before, after):
        assert {name for name, kinds in side.items() if kinds} == {MOUNT, *MOUNT_PARTS}
        assert all(kinds == {"moved"} for kinds in side.values() if kinds)


def test_ambiguous_marks_every_candidate(repo):
    # Two nearly equal stacked shims, swapped: no pick is trusted.
    ia, ib = repo.commit(MATCH["base"], "a").id, repo.commit(MATCH["shims_swapped"], "b").id
    records = diff(repo, ia, ib)
    tree_a = repo.read_tree(repo.read_commit(ia).tree)
    tree_b = repo.read_tree(repo.read_commit(ib).tree)
    before, after = instance_changes(records, tree_a, tree_b)
    ambiguous = [r for r in records if r.kind == "ambiguous"]
    assert ambiguous
    for r in ambiguous:
        assert all("ambiguous" in before[i] for i in r.detail["candidates_before"])
        assert all("ambiguous" in after[i] for i in r.detail["candidates_after"])
    shims = [n.instance_id for n in tree_a.nodes if n.name == "shim"]
    assert len(shims) == 2 and all(color_kind(before[i]) == "ambiguous" for i in shims)


def test_a_regrouped_part_is_restructured_but_colored_unchanged(repo):
    # Flattening the mount moves no part in the world.
    before, after = _changes_by_name(repo, SUB["base"], SUB["flattened"])
    for name in MOUNT_PARTS:
        assert before[name] == after[name] == {"restructured"}
        assert color_kind(before[name]) == "unchanged"
    assert before[MOUNT] == {"restructured"}


def test_color_kind_takes_the_first_in_order():
    assert color_kind(set()) == "unchanged"
    assert color_kind({"restructured"}) == "unchanged"
    assert color_kind({"renamed", "moved", "geometry_changed"}) == "geometry_changed"
    assert color_kind({"moved", "ambiguous"}) == "ambiguous"
    for kind in COLOR_ORDER:
        assert color_kind({kind}) == kind


def test_records_touch_only_their_own_side():
    # A removed part has no after_ref; nothing on the after side is touched.
    # Trees are only read for moved subassemblies, so none are needed here.
    before, after = instance_changes([ChangeRecord("removed", 3, None, {"name": "x"})], None, None)
    assert (before, after) == ({3: {"removed"}}, {})


def test_a_subassembly_move_touches_the_subassembly_and_its_parts(repo):
    # One record, so the changelog line for it can point at every part it moved.
    ia, ib = repo.commit(SUB["base"], "a").id, repo.commit(SUB["mount_moved"], "b").id
    tree_a = repo.read_tree(repo.read_commit(ia).tree)
    tree_b = repo.read_tree(repo.read_commit(ib).tree)
    (record,) = diff(repo, ia, ib)
    before, after = touched(record, tree_a, tree_b)
    assert {tree_a.nodes[i].name for i in before} == {MOUNT, *MOUNT_PARTS}
    assert {tree_b.nodes[i].name for i in after} == {MOUNT, *MOUNT_PARTS}
