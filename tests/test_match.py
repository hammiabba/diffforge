"""Matcher (spec step 5, part A): pair cost, assignment, identical instances, ambiguity."""

import dataclasses
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fixtures.make_drive_plate import BOLTS, INCH_FILE, MM_FILE, PLACEMENTS
from fixtures.make_match_cases import BOLT_POSITIONS, BOLT_RENAMES
from fixtures.make_match_cases import FILES as CASES
from fixtures.make_parts import FILES

from diffforge.descriptors import describe
from diffforge.ingest import load_assembly
from diffforge.match import (
    MAX_PAIR_COST,
    MIRROR_COST,
    W_NAME,
    W_POSITION,
    Leaf,
    MatchResult,
    _radii_distance,
    assembly_size,
    descriptor_cost,
    leaves,
    match,
    pair_cost,
)
from diffforge.pose import rotation_deg
from diffforge.store import Repo

FUSION_PART = Path(__file__).parent / "fixtures" / "test-part-fusion.step"


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())


def _shape(path):
    return describe(load_assembly(path).instances[0])


def _leaf(name="part", position=(0.0, 0.0, 0.0), descriptors=None, part_ref="p", instance_id=0) -> Leaf:
    pose = np.eye(4)
    pose[:3, 3] = position
    return Leaf(instance_id, name, part_ref, descriptors or _shape(FILES["l_bracket"]), tuple(map(tuple, pose)))


# --- cost ---------------------------------------------------------------


def test_reexport_of_the_same_part_costs_nothing():
    assert descriptor_cost(_shape(FUSION_PART), _shape(FILES["fusion_rebuild"])) == 0.0


def test_unrelated_parts_cost_a_lot():
    assert descriptor_cost(_shape(FUSION_PART), _shape(FILES["cylinder"])) > 0.3


def test_known_mirror_pair_costs_the_mirror_penalty():
    left, right = _shape(FILES["l_bracket"]), _shape(FILES["l_bracket_mirror"])
    assert descriptor_cost(left, right) == pytest.approx(MIRROR_COST, abs=1e-9)


def test_unknown_handedness_never_counts():
    left, right = _shape(FILES["l_bracket"]), _shape(FILES["l_bracket_mirror"])
    unknown = dataclasses.replace(right, handedness=None, handedness_weak=True)
    assert descriptor_cost(left, unknown) == pytest.approx(0.0, abs=1e-9)


def test_cylinder_radii_compare_as_sets():
    assert _radii_distance((3.0, 3.0), (3.0,)) == 0.0  # one face or two half faces
    assert _radii_distance((3.0,), (4.0,)) == 1.0
    assert _radii_distance((3.0, 4.0), (3.0,)) == pytest.approx(0.5)
    assert _radii_distance((), ()) == 0.0


def test_position_term_is_normalized_by_assembly_size():
    a, b = _leaf(position=(0, 0, 0)), _leaf(position=(10, 0, 0))
    assert pair_cost(a, b, assembly_size=100) == pytest.approx(W_POSITION * 0.1)
    assert pair_cost(a, _leaf(position=(1000, 0, 0)), assembly_size=100) == pytest.approx(W_POSITION)


def test_name_is_a_small_hint_and_numeric_names_carry_no_weight():
    assert pair_cost(_leaf("bracket"), _leaf("bracket"), 100) == 0.0
    assert pair_cost(_leaf("bracket"), _leaf("bolt"), 100) == pytest.approx(W_NAME)
    assert pair_cost(_leaf("8"), _leaf("16"), 100) == 0.0
    assert pair_cost(_leaf(""), _leaf("bracket"), 100) == 0.0


def test_assembly_size_of_one_part_is_its_largest_dimension():
    part = _leaf()
    assert assembly_size([part], [part]) == pytest.approx(max(part.descriptors.obb_dims))


def test_leaves_carry_world_centroids(repo):
    commit = repo.commit(MM_FILE, "drive plate")
    found = {leaf.name: leaf for leaf in leaves(repo, commit.id)}
    assert set(found) == set(PLACEMENTS) - {"motor_mount"}
    for name in BOLTS:
        # Round, unrotated bolts: the world centroid's x, y is the placement's.
        assert found[name].position[:2] == pytest.approx(PLACEMENTS[name][1][:2], abs=1e-9)
    assert len({found[name].part_ref for name in BOLTS}) == 1


# --- fixtures -----------------------------------------------------------


def test_match_fixtures_carry_the_intended_names():
    shims = load_assembly(CASES["base"]).by_name("shim")
    assert len(shims) == 2 and shims[0].definition != shims[1].definition
    reordered = load_assembly(CASES["bolts_reordered"])
    for base_name, new_name in BOLT_RENAMES.items():
        (bolt,) = reordered.by_name(new_name)
        assert bolt.transform[:3, 3] == pytest.approx(BOLT_POSITIONS[base_name])


# --- assignment ---------------------------------------------------------


def _match_files(repo, before_path, after_path):
    before = leaves(repo, repo.commit(before_path, "before").id)
    after = leaves(repo, repo.commit(after_path, "after").id)
    names_before = {leaf.instance_id: leaf.name for leaf in before}
    names_after = {leaf.instance_id: leaf.name for leaf in after}
    return match(before, after), names_before, names_after, before, after


def test_cost_just_below_the_maximum_is_matched(monkeypatch):
    import diffforge.match as m

    for cost, expected_pairs in ((MAX_PAIR_COST - 1e-6, 1), (MAX_PAIR_COST + 1e-6, 0)):
        monkeypatch.setattr(m, "pair_cost", lambda a, b, size, c=cost: c)
        result = match([_leaf(part_ref="p", instance_id=0)], [_leaf(part_ref="q", instance_id=5)])
        assert len(result.matched) == expected_pairs
        assert len(result.removed) == len(result.added) == 1 - expected_pairs


def test_commit_against_itself_matches_everything(repo):
    commit = repo.commit(CASES["base"], "base")
    parts = leaves(repo, commit.id)
    result = match(parts, parts)
    assert len(result.matched) == len(parts)
    assert all(p.before == p.after for p in result.matched)
    assert result.removed == result.added == result.ambiguous == ()


def test_inch_export_matches_mm_export(repo):
    result, before, after, *_ = _match_files(repo, MM_FILE, INCH_FILE)
    assert result.removed == result.added == ()
    assert all(before[p.before] == after[p.after] for p in result.matched)
    assert len(result.matched) == len(before)


def test_deleted_part_and_unrelated_added_part_are_never_paired(repo):
    result, before, after, *_ = _match_files(repo, CASES["base"], CASES["part_replaced"])
    assert [before[i] for i in result.removed] == ["spacer"]
    assert [after[i] for i in result.added] == ["clamp_block"]
    assert all(before[p.before] == after[p.after] for p in result.matched)


def test_left_bracket_is_not_matched_to_right_bracket(repo):
    result, before, after, *_ = _match_files(repo, CASES["base"], CASES["bracket_mirrored"])
    assert [before[i] for i in result.removed] == ["bracket"]
    assert [after[i] for i in result.added] == ["bracket"]
    assert "bracket" not in {before[p.before] for p in result.matched}


def test_empty_side_is_all_added_or_all_removed():
    part = _leaf(instance_id=3)
    assert match([], [part]) == MatchResult((), (), (3,))
    assert match([part], []) == MatchResult((), (3,), ())


# --- identical instances --------------------------------------------------


def test_reordered_and_renamed_bolts_pair_by_position(repo):
    result, before, after, *_ = _match_files(repo, CASES["base"], CASES["bolts_reordered"])
    assert result.removed == result.added == ()
    pairs = {before[p.before]: after[p.after] for p in result.matched}
    for base_name, new_name in BOLT_RENAMES.items():
        assert pairs[base_name] == new_name


def test_identical_instances_pair_by_displacement_not_by_name():
    # Two identical parts 1 mm apart whose names were swapped. The name hint
    # (0.05 per pair) outweighs a 1 mm move in the global cost, which on its
    # own would pair them crosswise. Identical instances are paired, and
    # checked for ambiguity, by displacement only: a pure rename.
    shape = _shape(FILES["l_bracket"])
    before = [_leaf("left", (0, 0, 0), shape, "same", 0), _leaf("right", (1, 0, 0), shape, "same", 1)]
    after = [_leaf("right", (0, 0, 0), shape, "same", 10), _leaf("left", (1, 0, 0), shape, "same", 11)]
    result = match(before, after)
    assert {(p.before, p.after) for p in result.matched} == {(0, 10), (1, 11)}
    assert result.ambiguous == ()


def test_extra_identical_instance_is_added(repo):
    shape = _shape(FILES["l_bracket"])
    before = [_leaf("a", (0, 0, 0), shape, "same", 0)]
    after = [_leaf("a", (100, 0, 0), shape, "same", 10), _leaf("b", (0, 0, 0), shape, "same", 11)]
    result = match(before, after)
    assert [(p.before, p.after) for p in result.matched] == [(0, 11)]
    assert result.added == (10,)


# --- ambiguity ------------------------------------------------------------


def test_swapped_near_duplicate_shims_are_ambiguous(repo):
    result, before, after, *_ = _match_files(repo, CASES["base"], CASES["shims_swapped"])
    assert [before[p.before] for p in result.ambiguous] == ["shim", "shim"]
    assert "shim" not in {before[p.before] for p in result.matched}
    assert result.removed == result.added == ()


def test_two_equally_good_candidates_are_ambiguous():
    # One part before; after, two parts of the same shape at equal distance.
    # Whichever the assignment picks, the other one is an equally good match.
    shape = _shape(FILES["l_bracket"])
    before = [_leaf("part", (0, 0, 0), shape, "p", 0)]
    after = [_leaf("part", (1, 0, 0), shape, "q", 10), _leaf("part", (-1, 0, 0), shape, "r", 11)]
    result = match(before, after)
    assert result.matched == ()
    assert len(result.ambiguous) == 1 and len(result.added) == 1


def test_large_move_of_one_identical_instance_is_not_ambiguous():
    # Two identical rails 200 mm apart; one moves 1000 mm (the eval sweep
    # trial that came out ambiguous). Pairing it the other way round moves
    # the parts about 1019.8 mm in total instead of 1000 mm: a 20 mm
    # difference, which the normalized cost had shrunk below its margin.
    shape = _shape(FILES["l_bracket"])
    direction = np.array([-0.0506, 0.9201, -0.3885])
    moved = np.array([0.0, -100.0, 0.0]) + 1000.0 * direction / np.linalg.norm(direction)
    before = [_leaf("rail_1", (0, 100, 0), shape, "rail", 0), _leaf("rail_2", (0, -100, 0), shape, "rail", 1)]
    after = [_leaf("rail_1", (0, 100, 0), shape, "rail", 10), _leaf("rail_2", tuple(moved), shape, "rail", 11)]
    result = match(before, after)
    assert {(p.before, p.after) for p in result.matched} == {(0, 10), (1, 11)}
    assert result.ambiguous == ()


def test_identical_instances_with_equal_total_displacement_are_ambiguous():
    # Two identical parts turned 90 degrees about their midpoint: either
    # pairing moves them the same total distance, so neither is trusted.
    shape = _shape(FILES["l_bracket"])
    before = [_leaf("a", (10, 0, 0), shape, "same", 0), _leaf("b", (-10, 0, 0), shape, "same", 1)]
    after = [_leaf("a", (0, 10, 0), shape, "same", 10), _leaf("b", (0, -10, 0), shape, "same", 11)]
    result = match(before, after)
    assert result.matched == ()
    assert len(result.ambiguous) == 2
    for p in result.ambiguous:
        assert len(p.other_after) == 1 and len(p.other_before) == 1


def test_clear_pick_is_not_ambiguous(repo):
    result, *_ = _match_files(repo, CASES["base"], CASES["bolts_reordered"])
    assert result.ambiguous == ()


# --- world pose -----------------------------------------------------------


def test_fusion_part_and_rebuild_drawn_along_other_axes_share_a_world_pose(repo):
    (fusion,) = leaves(repo, repo.commit(FUSION_PART, "fusion").id)
    (rebuild,) = leaves(repo, repo.commit(CASES["fusion_rebuild_placed"], "rebuild, placed").id)
    assert fusion.part_ref == rebuild.part_ref
    assert rebuild.position == pytest.approx(fusion.position, abs=1e-6)
    # The block is symmetric along every axis, so its frame may differ by a
    # 180 degree flip; rotation_deg discounts that.
    assert rotation_deg(fusion.pose, rebuild.pose, fusion.descriptors) == pytest.approx(0.0, abs=1e-6)


def test_rotation_between_poses_of_a_chiral_part(repo):
    (original,) = leaves(repo, repo.commit(FILES["l_bracket"], "bracket").id)
    (turned,) = leaves(repo, repo.commit(FILES["l_bracket_rot45"], "bracket, turned 45").id)
    assert rotation_deg(original.pose, turned.pose, original.descriptors) == pytest.approx(45.0, abs=1e-6)


def test_spin_about_a_cylinders_own_axis_is_invisible(repo):
    # The fixture cylinder's axis is world Z through the origin.
    (cylinder,) = leaves(repo, repo.commit(FILES["cylinder"], "cylinder").id)
    c, s = np.cos(np.radians(40)), np.sin(np.radians(40))
    spin = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    spun = spin @ np.array(cylinder.pose)
    assert rotation_deg(cylinder.pose, spun, cylinder.descriptors) == pytest.approx(0.0, abs=1e-6)
