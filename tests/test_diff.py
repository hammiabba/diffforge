"""Semantic diff (spec step 5, part B): one ChangeRecord per changed attribute."""

import dataclasses
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from eval.make_cases import BASES, build
from fixtures.make_drive_plate import INCH_FILE, MM_FILE, export
from fixtures.make_diff_cases import (
    BLOCK_MOVE,
    BLOCK_RESHAPED,
    BLOCK_SIZE,
    BOLT_NAME_SWAP,
    BRACKET_TURN_DEG,
    DEMO_BOLT_MOVE,
    DEMO_HOLE_AFTER,
    DEMO_HOLE_BEFORE,
    DEMO_RENAMES,
    PLATE_MATERIAL,
    PLATE_MATERIAL_SWAPPED,
)
from fixtures.make_diff_cases import FILES as DIFF
from fixtures.make_match_cases import FILES as CASES
from fixtures.make_parts import FILES

from diffforge.descriptors import describe
from diffforge.diff import compare, diff
from diffforge.ingest import load_assembly
from diffforge.match import leaves
from diffforge.store import Repo


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())


def _diff(repo, before_path, after_path):
    a = repo.commit(before_path, "before")
    b = repo.commit(after_path, "after")
    return diff(repo, a.id, b.id)


def _kinds(records):
    return sorted((r.kind, r.detail.get("name")) for r in records if r.kind in ("added", "removed"))


def test_commit_against_itself_has_no_changes(repo):
    commit = repo.commit(CASES["base"], "base")
    assert diff(repo, commit.id, commit.id) == []


def test_mm_against_inch_export_has_no_changes(repo):
    assert _diff(repo, MM_FILE, INCH_FILE) == []


def test_square_bars_in_an_inch_export_have_no_geometry_changes(repo, tmp_path):
    # The 400 x 30 x 30 rails and 30 x 170 x 30 cross bars of the eval
    # frame have two tied moments, so their boxes depend on an arbitrary
    # axis choice and differ between the mm and inch files.
    frame = BASES["frame"]()
    export(build(frame), tmp_path / "frame_mm.step", "MM")
    export(build(frame), tmp_path / "frame_inch.step", "INCH")
    bars = {"rail_1", "rail_2", "cross_1", "cross_2"}
    for path in (tmp_path / "frame_mm.step", tmp_path / "frame_inch.step"):
        for leaf in load_assembly(path).leaves():
            if leaf.name in bars:
                assert describe(leaf).inertia_degenerate, leaf.name

    records = _diff(repo, tmp_path / "frame_mm.step", tmp_path / "frame_inch.step")
    assert [r for r in records if r.kind == "geometry_changed"] == []
    assert records == []


def test_deleted_and_unrelated_added_part(repo):
    records = _diff(repo, CASES["base"], CASES["part_replaced"])
    assert _kinds(records) == [("added", "clamp_block"), ("removed", "spacer")]
    assert [r.kind for r in records if r.kind not in ("added", "removed")] == []


# --- moved ----------------------------------------------------------------


def _by_kind(records, kind):
    return [r for r in records if r.kind == kind]


def test_part_rotated_in_place_is_moved_with_rotation_and_no_distance(repo):
    records = _diff(repo, DIFF["base"], DIFF["rotated"])
    (moved,) = records
    assert moved.kind == "moved"
    assert moved.detail["rotation_deg"] == pytest.approx(BRACKET_TURN_DEG, abs=1e-6)
    assert moved.detail["distance_mm"] == pytest.approx(0.0, abs=1e-6)
    assert moved.detail["direction"] is None
    assert moved.detail["basis"] == "canonical_pose"


def test_cylinder_spun_about_its_own_axis_has_no_changes(repo):
    assert _diff(repo, DIFF["base"], DIFF["spun"]) == []


def test_moved_record_reports_distance_and_direction(repo):
    (moved,) = _by_kind(_diff(repo, DIFF["base"], DIFF["moved_reshaped"]), "moved")
    assert moved.detail["distance_mm"] == pytest.approx(np.linalg.norm(BLOCK_MOVE))
    assert moved.detail["direction"] == pytest.approx(tuple(np.array(BLOCK_MOVE) / np.linalg.norm(BLOCK_MOVE)))
    # The block grew taller, which reorders its principal axes; the
    # placement, not the shape-derived frame, shows it was not turned.
    assert moved.detail["rotation_deg"] == pytest.approx(0.0, abs=1e-6)
    assert moved.detail["basis"] == "definition_frame"


@pytest.mark.parametrize("variant, frame", [("moved_reshaped", "placement"), ("rotated", "pose")])
def test_moved_record_carries_the_world_motion_on_its_basis(repo, variant, frame):
    # Reshaped: definition frames are compared, so the motion maps
    # placements. Same shape: canonical poses.
    a = repo.commit(DIFF["base"], "base")
    b = repo.commit(DIFF[variant], variant)
    (moved,) = _by_kind(diff(repo, a.id, b.id), "moved")
    before = {leaf.instance_id: leaf for leaf in leaves(repo, a.id)}[moved.before_ref]
    after = {leaf.instance_id: leaf for leaf in leaves(repo, b.id)}[moved.after_ref]
    motion = np.array(moved.detail["motion"])
    np.testing.assert_allclose(motion @ np.array(getattr(before, frame)), getattr(after, frame), atol=1e-9)
    if variant == "moved_reshaped":
        # The block moved without turning: the motion is the translation alone.
        expected = np.eye(4)
        expected[:3, 3] = BLOCK_MOVE
        np.testing.assert_allclose(motion, expected, atol=1e-9)


# --- geometry_changed -------------------------------------------------------


def test_part_moved_and_reshaped_gives_two_records(repo):
    records = _diff(repo, DIFF["base"], DIFF["moved_reshaped"])
    assert sorted(r.kind for r in records) == ["geometry_changed", "moved"]
    assert len({(r.before_ref, r.after_ref) for r in records}) == 1  # one part

    (changed,) = _by_kind(records, "geometry_changed")
    (x, y, z), (_, _, z2) = BLOCK_SIZE, BLOCK_RESHAPED
    assert changed.detail["volume_delta"] == pytest.approx(x * y * (z2 - z))
    assert changed.detail["area_delta"] == pytest.approx(2 * (x + y) * (z2 - z))
    assert changed.detail["cylinder_radii"] == {"removed": [], "added": []}
    assert "volume" in changed.detail["fields"]


def test_face_and_edge_counts_alone_never_change_geometry():
    from diffforge.diff import _geometry_differences
    from diffforge.match import Leaf

    d = describe(load_assembly(FILES["l_bracket"]).instances[0])
    pose = tuple(map(tuple, np.eye(4)))
    a = Leaf(0, "x", "p", d, pose, pose)
    b = Leaf(1, "x", "q", dataclasses.replace(d, face_count=d.face_count + 2, edge_count=d.edge_count + 4), pose, pose)
    assert _geometry_differences(a, b) == []


# --- renamed ----------------------------------------------------------------


def test_identical_bolts_with_swapped_names_are_only_renamed(repo):
    records = _diff(repo, DIFF["base"], DIFF["bolt_names_swapped"])
    assert {r.kind for r in records} == {"renamed"}
    renames = {r.detail["before"]: r.detail["after"] for r in records}
    assert renames == BOLT_NAME_SWAP


def test_numeric_or_empty_names_are_never_a_rename():
    from diffforge.diff import _pair_records
    from diffforge.match import Leaf

    d = describe(load_assembly(FILES["l_bracket"]).instances[0])
    pose = tuple(map(tuple, np.eye(4)))
    for before, after in (("8", "16"), ("", "bracket"), ("bracket", "")):
        assert _pair_records(Leaf(0, before, "p", d, pose, pose), Leaf(1, after, "p", d, pose, pose)) == []


# --- material_changed -------------------------------------------------------


def test_material_swap_alone_gives_one_material_record(repo):
    (record,) = _diff(repo, DIFF["base"], DIFF["material_swapped"])
    assert record.kind == "material_changed"
    assert record.detail == {
        "before": {"name": PLATE_MATERIAL, "has_density": True},
        "after": {"name": PLATE_MATERIAL_SWAPPED, "has_density": True},
    }


# --- ambiguous --------------------------------------------------------------


def test_swapped_near_duplicates_are_listed_with_both_candidates(repo):
    a = repo.commit(CASES["base"], "base")
    b = repo.commit(CASES["shims_swapped"], "shims swapped")
    records = diff(repo, a.id, b.id)
    assert [r.kind for r in records] == ["ambiguous", "ambiguous"]

    shims_before = sorted(leaf.instance_id for leaf in leaves(repo, a.id) if leaf.name == "shim")
    shims_after = sorted(leaf.instance_id for leaf in leaves(repo, b.id) if leaf.name == "shim")
    for record in records:
        assert record.detail == {"candidates_before": shims_before, "candidates_after": shims_after}


def test_one_of_two_identical_rails_moved_far_is_one_move(repo, tmp_path):
    # The eval sweep trial that came out as two ambiguous records.
    frame = BASES["frame"]()
    rail = frame.part("rail_2")
    direction = np.array([-0.0506, 0.9201, -0.3885])
    motion = np.eye(4)
    motion[:3, 3] = 1000.0 * direction / np.linalg.norm(direction)
    moved = frame.replace("rail_2", loc=tuple(map(tuple, motion @ np.array(rail.loc))))
    export(build(frame), tmp_path / "frame.step", "MM")
    export(build(moved), tmp_path / "frame_rail_moved.step", "MM")

    (record,) = _diff(repo, tmp_path / "frame.step", tmp_path / "frame_rail_moved.step")
    assert record.kind == "moved"
    assert record.detail["distance_mm"] == pytest.approx(1000.0, abs=1e-6)
    by_id = {leaf.instance_id: leaf.name for leaf in leaves(repo, repo.head())}
    assert by_id[record.after_ref] == "rail_2"


# --- the spec's ground-truth demo pair --------------------------------------


def test_demo_pair_gives_exactly_the_ground_truth_changes(repo):
    a = repo.commit(DIFF["demo_a"], "demo a")
    b = repo.commit(DIFF["demo_b"], "demo b")
    names_a = {leaf.instance_id: leaf.name for leaf in leaves(repo, a.id)}
    names_b = {leaf.instance_id: leaf.name for leaf in leaves(repo, b.id)}
    records = diff(repo, a.id, b.id)

    def key(r):
        return (r.kind, names_a.get(r.before_ref), names_b.get(r.after_ref))

    expected = {
        ("geometry_changed", "mount_plate", DEMO_RENAMES["mount_plate"]),
        ("moved", "bolt", DEMO_RENAMES["bolt"]),
        ("removed", "washer", None),
        ("added", None, "nut"),
        *(("renamed", old, new) for old, new in DEMO_RENAMES.items()),
    }
    assert sorted(map(key, records)) == sorted(expected)

    (changed,) = _by_kind(records, "geometry_changed")
    assert changed.detail["cylinder_radii"] == {
        "removed": [pytest.approx(DEMO_HOLE_BEFORE / 2)],
        "added": [pytest.approx(DEMO_HOLE_AFTER / 2)],
    }
    (moved,) = _by_kind(records, "moved")
    assert moved.detail["distance_mm"] == pytest.approx(np.linalg.norm(DEMO_BOLT_MOVE))
    assert moved.detail["direction"] == pytest.approx(tuple(np.array(DEMO_BOLT_MOVE) / np.linalg.norm(DEMO_BOLT_MOVE)))
    assert moved.detail["basis"] == "canonical_pose"


# --- compare: the records and what they came from ----------------------------


def test_compare_returns_the_diff_records_with_their_matching(repo):
    a = repo.commit(DIFF["demo_a"], "a")
    b = repo.commit(DIFF["demo_b"], "b")
    result = compare(repo, a.id, b.id)
    assert result.records == diff(repo, a.id, b.id)
    assert set(result.before) == {leaf.instance_id for leaf in leaves(repo, a.id)}
    assert set(result.after) == {leaf.instance_id for leaf in leaves(repo, b.id)}
    removed = [r.before_ref for r in result.records if r.kind == "removed"]
    added = [r.after_ref for r in result.records if r.kind == "added"]
    assert list(result.matching.removed) == removed
    assert list(result.matching.added) == added
    # Both roots hold the matched parts, so they pair up.
    assert result.subassemblies.pairs == {result.tree_a.tree.roots[0]: result.tree_b.tree.roots[0]}
