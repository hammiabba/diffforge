"""Interference: oriented boxes around placed parts, the overlap test, and exact shared volume."""

from datetime import datetime, timezone

import numpy as np
import pytest
from fixtures.make_merge_cases import FILES
from OCP.BRep import BRep_Tool
from OCP.TopAbs import TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from diffforge.interference import (
    INTERFERENCE_MIN_VOLUME_MM3,
    Box,
    boxes_overlap,
    common_volume,
    overlapping_pairs,
    placed_shape,
    world_box,
)
from diffforge.match import leaves
from diffforge.store import Repo


def _box(centre, half, turn_deg: float = 0.0) -> Box:
    """A box turned about Z."""
    t = np.radians(turn_deg)
    axes = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    return Box(np.array(centre, dtype=float), axes, np.array(half, dtype=float))


def test_boxes_apart_do_not_overlap():
    assert not boxes_overlap(_box((0, 0, 0), (1, 1, 1)), _box((5, 0, 0), (1, 1, 1)))


def test_boxes_that_share_space_overlap():
    assert boxes_overlap(_box((0, 0, 0), (1, 1, 1)), _box((1.5, 0.5, 0), (1, 1, 1)))


def test_faces_that_touch_are_not_interference():
    assert not boxes_overlap(_box((0, 0, 0), (1, 1, 1)), _box((2, 0, 0), (1, 1, 1)))


def test_turned_boxes_apart_only_along_a_turned_axis_do_not_overlap():
    # Their axis-aligned boxes overlap; the turned box's own face separates them.
    a = _box((0, 0, 0), (1, 1, 1))
    b = _box((2.3, 2.3, 0), (2, 0.2, 1), turn_deg=-45)
    assert not boxes_overlap(a, b)
    assert boxes_overlap(a, _box((0.9, 0.9, 0), (2, 0.2, 1), turn_deg=-45))


@pytest.fixture
def base_leaves(tmp_path):
    repo = Repo.init(tmp_path, author="Test <test@example.com>", clock=lambda: datetime(2026, 12, 24, tzinfo=timezone.utc))
    commit = repo.commit(FILES["base"], "base").id
    return repo, leaves(repo, commit)


def _vertices(repo, leaf) -> np.ndarray:
    """World coordinates of every B-rep vertex of a placed part."""
    shape = repo.read_shape(repo.read_part(leaf.part_ref).source_ref)
    points = []
    explorer = TopExp_Explorer(shape, TopAbs_VERTEX)
    while explorer.More():
        p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(explorer.Current()))
        points.append((p.X(), p.Y(), p.Z(), 1.0))
        explorer.Next()
    return (np.array(leaf.placement) @ np.array(points).T).T[:, :3]


def test_each_part_lies_inside_its_world_box(base_leaves):
    # Bracket with an off-centre hole, a cylinder pin (tied inertia), a
    # washer, the plate and identical bolts.
    repo, parts = base_leaves
    for leaf in parts:
        box = world_box(leaf)
        local = (_vertices(repo, leaf) - box.centre) @ box.axes
        assert np.all(np.abs(local) <= box.half + 1e-6), leaf.name


def test_box_overlaps_in_the_base_assembly(base_leaves):
    _, parts = base_leaves
    names = {leaf.instance_id: leaf.name for leaf in parts}
    pairs = {tuple(sorted((names[p], names[q]))) for p, q in overlapping_pairs(parts)}
    # The bolts pass through the plate (its holes are not modelled). The
    # pin and washer stand on it and only touch. The bracket's off-centre
    # hole tilts its principal axes by 0.8 deg, so its box dips into the
    # plate it stands on: boxes overlap where parts merely touch, which is
    # why a merge reports only overlaps that neither branch had.
    assert pairs == {("base_plate", "bolt_1"), ("base_plate", "bolt_2"), ("base_plate", "bracket")}


def test_shared_volume_tells_parts_that_touch_from_parts_that_pass_through(base_leaves):
    # Both pairs overlap as boxes. The bracket stands on the plate and
    # shares nothing; a bolt shaft (radius 3) passes through the 8 mm
    # plate, whose holes are not modelled.
    repo, parts = base_leaves
    by_name = {leaf.name: leaf for leaf in parts}
    plate = placed_shape(repo, by_name["base_plate"])
    assert common_volume(plate, placed_shape(repo, by_name["bracket"])) <= INTERFERENCE_MIN_VOLUME_MM3
    assert common_volume(plate, placed_shape(repo, by_name["bolt_1"])) == pytest.approx(np.pi * 3**2 * 8, rel=1e-6)
