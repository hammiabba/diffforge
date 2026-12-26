"""Synthetic case generator: deterministic, and its expected changes follow from the mutation."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from eval.make_cases import (
    BASES,
    CATEGORY_NAMES,
    MATERIAL_KEPT,
    SHAPES,
    SWEEP_MM,
    SWEEP_TRIALS,
    _cq_location,
    build,
    centroid_local,
    leaf_names,
    plan,
    sweep_plans,
    world,
    write,
)
from fixtures.make_drive_plate import export

from diffforge.evaluate import load_case
from diffforge.ingest import load_assembly
from diffforge.pose import rotation_angle_deg

FULL_RUN = 200
ZERO_CHANGE = {"symmetric", "reexport_inch", "reexport_ap242", "reexport_order"}


def _plans_of(category, count=6, seed=0):
    i = CATEGORY_NAMES.index(category)
    return [plan(i + k * len(CATEGORY_NAMES), seed) for k in range(count)]


def _world_centroid(model, part):
    return (world(model, part) @ np.append(centroid_local(part), 1))[:3]


def test_same_seed_gives_the_same_cases_and_another_seed_other_ones():
    assert [plan(k, 0).expected() for k in range(20)] == [plan(k, 0).expected() for k in range(20)]
    moves = [plan(0, seed).expected()["description"] for seed in (0, 1)]
    assert moves[0] != moves[1]


def test_categories_take_turns_so_any_run_of_sixteen_covers_all_of_them():
    assert {plan(k, 0).category for k in range(len(CATEGORY_NAMES))} == set(CATEGORY_NAMES)
    assert {plan(k, 5).category for k in range(4, 4 + len(CATEGORY_NAMES))} == set(CATEGORY_NAMES)


def test_every_planned_case_has_unique_names_and_pairs_that_exist():
    for k in range(FULL_RUN):
        p = plan(k, 0)  # plan() raises on repeated names
        a, b = set(leaf_names(p.a)), set(leaf_names(p.mutation.b))
        for before, after in p.expected()["pairs"]:
            assert before in a and after in b, p.id


def test_the_generator_does_not_use_the_code_it_measures():
    tree = ast.parse((Path(__file__).parent / "make_cases.py").read_text())
    modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in modules if m.split(".")[0] == "diffforge"]


@pytest.mark.parametrize("category", ["move", "small_move", "subassembly_move"])
def test_expected_move_distance_is_the_parts_world_displacement(category):
    for p in _plans_of(category):
        (change,) = p.mutation.changes
        distance = change["detail"]["distance_mm"]["value"]
        b = p.mutation.b
        # A subassembly move displaces every part in it by the same amount.
        names = [q.name for q in p.a.parts if q.parent == change["before"]] or [change["before"]]
        for name in names:
            moved = np.linalg.norm(_world_centroid(b, b.part(name)) - _world_centroid(p.a, p.a.part(name)))
            assert moved == pytest.approx(distance, rel=1e-9, abs=1e-12), p.id
        if category == "small_move":
            assert 1e-3 < distance < 2.1e-2


def test_rotate_keeps_the_centroid_and_turns_by_the_expected_angle():
    for p in _plans_of("rotate"):
        (change,) = p.mutation.changes
        name = change["before"]
        before, after = p.a.part(name), p.mutation.b.part(name)
        assert np.linalg.norm(_world_centroid(p.mutation.b, after) - _world_centroid(p.a, before)) < 1e-9
        ra, rb = world(p.a, before)[:3, :3], world(p.mutation.b, after)[:3, :3]
        assert rotation_angle_deg(ra.T @ rb) == pytest.approx(change["detail"]["rotation_deg"]["value"], abs=1e-9)


def test_symmetric_turn_maps_the_part_onto_itself():
    for p in _plans_of("symmetric"):
        assert p.mutation.changes == []
        (name,) = [q.name for q in p.a.parts if q.loc != p.mutation.b.part(q.name).loc]
        shape_a = _placed(p.a, p.a.part(name))
        shape_b = _placed(p.mutation.b, p.mutation.b.part(name))
        # Same solid in the same place: nothing is left over either way.
        assert shape_a.cut(shape_b).Volume() < 1e-6 * shape_a.Volume(), p.id
        assert shape_b.cut(shape_a).Volume() < 1e-6 * shape_a.Volume(), p.id


def _placed(model, part):
    return SHAPES[part.shape](*part.params).val().moved(_cq_location(world(model, part)))


def test_hole_change_expects_the_old_and_new_radius():
    for p in _plans_of("hole_radius"):
        (change,) = p.mutation.changes
        name = change["before"]
        d_before, d_after = p.a.part(name).params[3], p.mutation.b.part(name).params[3]
        assert change["detail"]["radii_removed"]["value"] == [d_before / 2]
        assert change["detail"]["radii_added"]["value"] == [d_after / 2]
        assert abs(d_after - d_before) >= 0.5


def test_mirror_swap_puts_the_mirror_image_in_the_same_place_and_unpairs_it():
    for p in _plans_of("mirror_swap", count=3):
        name = p.mutation.changes[0]["before"]
        assert [c["kind"] for c in p.mutation.changes] == ["removed", "added"]
        a, b = p.a.part(name), p.mutation.b.part(name)
        assert b.shape == "l_bracket_mirror"
        assert np.allclose(_world_centroid(p.a, a), _world_centroid(p.mutation.b, b), atol=1e-9)
        assert name not in {x for x, _ in p.expected()["pairs"]}


def test_identical_reordered_keeps_geometry_and_follows_names_by_position():
    for p in _plans_of("identical_reordered"):
        b = p.mutation.b
        assert [q.name for q in p.a.parts] != [q.name for q in b.parts] or p.mutation.renames
        by_place = {q.loc: q.name for q in b.parts}
        for before, after in p.expected()["pairs"]:
            assert by_place[p.a.part(before).loc] == after, p.id
        assert {(c["before"], c["after"]) for c in p.mutation.changes} == set(p.mutation.renames.items())


@pytest.mark.parametrize("category", sorted(ZERO_CHANGE))
def test_zero_change_categories_expect_nothing_and_pair_every_part(category):
    for p in _plans_of(category, count=3):
        expected = p.expected()
        assert expected["changes"] == []
        assert expected["pairs"] == [[n, n] for n in leaf_names(p.a)]


@pytest.mark.parametrize("base", sorted(BASES))
def test_materials_in_the_bases_survive_the_step_round_trip(base, tmp_path):
    model = BASES[base]()
    path = tmp_path / f"{base}.step"
    export(build(model), path, "MM")
    read = {i.name: i.material for i in load_assembly(path).instances}
    for part in model.parts:
        assert read[part.name] == part.material, part.name
        if part.material is not None:
            assert part.shape in MATERIAL_KEPT


def test_written_case_loads_and_a_second_write_is_a_cache_hit(tmp_path):
    p = plan(0, 0)
    folder = write(p, tmp_path)
    case = load_case(folder)
    assert case.id == p.id and case.category == "move"
    assert json.loads((folder / "expected.json").read_text())["changes"] == p.mutation.changes
    names = {i.name for i in load_assembly(case.b).instances}
    assert set(leaf_names(p.mutation.b)) <= names
    stamp = (folder / "a.step").stat().st_mtime_ns
    write(p, tmp_path)
    assert (folder / "a.step").stat().st_mtime_ns == stamp


def test_sweep_moves_one_part_by_each_distance_in_several_trials():
    plans = sweep_plans(0)
    assert len(plans) == len(SWEEP_MM) * SWEEP_TRIALS
    assert len({p.id for p in plans}) == len(plans)
    for p in plans:
        (change,) = p.mutation.changes
        assert change["detail"]["distance_mm"]["value"] == p.info["sweep_mm"]
        name = change["before"]
        moved = _world_centroid(p.mutation.b, p.mutation.b.part(name)) - _world_centroid(p.a, p.a.part(name))
        assert np.linalg.norm(moved) == pytest.approx(p.info["sweep_mm"], rel=1e-6)
    assert min(SWEEP_MM) < 1e-3 < max(SWEEP_MM)  # spans the move threshold
    assert [p.expected() for p in sweep_plans(0)] == [p.expected() for p in plans]
