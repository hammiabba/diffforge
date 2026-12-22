"""Matcher (spec step 5, part A): pair cost, assignment, identical instances, ambiguity."""

import dataclasses
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fixtures.make_drive_plate import BOLTS, MM_FILE, PLACEMENTS
from fixtures.make_match_cases import BOLT_POSITIONS, BOLT_RENAMES
from fixtures.make_match_cases import FILES as CASES
from fixtures.make_parts import FILES

from diffforge.descriptors import describe
from diffforge.ingest import load_assembly
from diffforge.match import (
    MIRROR_COST,
    W_NAME,
    W_POSITION,
    Leaf,
    _radii_distance,
    assembly_size,
    descriptor_cost,
    leaves,
    pair_cost,
)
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
    return Leaf(instance_id, name, part_ref, descriptors or _shape(FILES["l_bracket"]), position)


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
