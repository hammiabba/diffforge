"""Descriptors: invariant to placement and drawing axis, sensitive to mirroring (spec step 3, D3)."""

import math
from pathlib import Path

import cadquery as cq
import numpy as np
import pytest
from fixtures.make_drive_plate import INCH_FILE, MM_FILE
from fixtures.make_parts import FILES, OFFSET, ROTATION_AXIS, ROTATION_DEG
from OCP.BRep import BRep_Tool
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from diffforge.descriptors import (
    SKEW_AMBIGUOUS,
    SKEW_STRONG,
    Descriptors,
    _third_moments,
    describe,
    describe_shape,
    describe_with_frame,
    mismatches,
    principal_frame,
)
from diffforge.ingest import _trsf_to_matrix, load_assembly

FUSION_PART = Path(__file__).parent / "fixtures" / "test-part-fusion.step"


def _part(path) -> Descriptors:
    assembly = load_assembly(path)
    assert len(assembly.instances) == 1
    return describe(assembly.instances[0])


@pytest.fixture(scope="module")
def parts() -> dict[str, Descriptors]:
    found = {name: _part(path) for name, path in FILES.items()}
    found["fusion"] = _part(FUSION_PART)
    return found


def test_fusion_part_matches_cadquery_rebuild(parts):
    # Regression for the Dec 22 measurement: Fusion drew the part 30 x 50,
    # CadQuery 50 x 30. In the principal frame the two agree.
    assert mismatches(parts["fusion"], parts["fusion_rebuild"]) == []
    assert parts["fusion"].obb_dims == pytest.approx((50, 30, 10), rel=1e-9)


def test_fusion_part_matches_closed_form_values(parts):
    # 50 x 30 x 10 block minus a 6 mm hole through the 10 mm side.
    r, h = 3.0, 10.0
    box, hole = 50 * 30 * 10, math.pi * r**2 * h
    hole_across = hole * (3 * r**2 + h**2) / 12  # cylinder about a diameter
    expected = [
        box * (30**2 + 10**2) / 12 - hole_across,
        box * (50**2 + 10**2) / 12 - hole_across,
        box * (50**2 + 30**2) / 12 - hole * r**2 / 2,
    ]
    d = parts["fusion"]
    assert d.volume == pytest.approx(box - hole, rel=1e-9)
    assert d.inertia_eigenvalues == pytest.approx(expected, rel=1e-9)
    assert d.cylinder_radii == pytest.approx((3.0,), rel=1e-9)


def test_rotated_copy_matches(parts):
    assert mismatches(parts["fusion_rebuild"], parts["fusion_rebuild_rot45"]) == []


def test_rotated_chiral_part_keeps_handedness(parts):
    original, turned = parts["l_bracket"], parts["l_bracket_rot45"]
    assert original.handedness is not None
    assert mismatches(original, turned) == []
    assert turned.handedness == original.handedness


def test_mirror_pair_differs_only_in_handedness(parts):
    left, right = parts["l_bracket"], parts["l_bracket_mirror"]
    assert not left.axes_ambiguous and not right.axes_ambiguous
    assert {left.handedness, right.handedness} == {1, -1}
    assert mismatches(left, right) == ["handedness"]


def test_cylinder_axes_are_ambiguous(parts):
    d = parts["cylinder"]
    assert d.inertia_degenerate
    assert d.axes_ambiguous
    assert d.handedness is None
    assert d.obb_dims == pytest.approx((40, 20, 20), rel=1e-9)
    assert d.cylinder_radii == pytest.approx((10.0,), rel=1e-9)


def test_symmetric_part_has_unknown_handedness(parts):
    # Distinct eigenvalues, but the block is symmetric along every axis, so
    # no axis sign can be fixed. Such a part is its own mirror image.
    d = parts["fusion"]
    assert not d.inertia_degenerate
    assert d.axes_ambiguous
    assert d.handedness is None


def test_weakly_chiral_part_has_unknown_handedness(parts):
    # The block's small corner bump puts every skew inside the dead band:
    # signs are set, but too close to noise to call a mirror swap on.
    skew = principal_frame(load_assembly(FILES["weak_chiral_block"]).instances[0].shape).skew
    assert np.all((skew >= SKEW_AMBIGUOUS) & (skew < SKEW_STRONG))
    d = parts["weak_chiral_block"]
    assert not d.axes_ambiguous
    assert d.handedness_weak
    assert d.handedness is None


def test_strongly_chiral_part_has_known_handedness(parts):
    d = parts["l_bracket"]
    assert not d.axes_ambiguous and not d.handedness_weak
    assert d.handedness in (1, -1)


def test_skew_is_dimensionless():
    bracket = load_assembly(FILES["l_bracket"]).instances[0].shape
    scaled = cq.Shape.cast(bracket).scale(10).wrapped
    np.testing.assert_allclose(principal_frame(scaled).skew, principal_frame(bracket).skew, rtol=1e-6)


def test_unknown_handedness_is_not_a_mismatch(parts):
    known = parts["l_bracket"]
    unknown = Descriptors(**{**known.__dict__, "handedness": None, "axes_ambiguous": True})
    assert mismatches(known, unknown) == []


def test_box_and_centroid_are_not_compared_for_degenerate_inertia():
    # A square bar's box depends on where the axes land in its tied plane:
    # 35.57 mm across in one export, 42.12 mm in another.
    bar = describe_shape(cq.Workplane().box(400, 30, 30).val().wrapped)
    assert bar.inertia_degenerate
    turned = Descriptors(**{**bar.__dict__, "obb_dims": (400.0, 42.12, 42.12), "centroid": (0.0, 1.0, -1.0)})
    assert mismatches(bar, turned) == []
    assert mismatches(turned, bar) == []


def test_box_and_centroid_are_compared_when_inertia_is_not_degenerate(parts):
    d = parts["l_bracket"]
    assert not d.inertia_degenerate
    wider = Descriptors(**{**d.__dict__, "obb_dims": tuple(v * 1.01 for v in d.obb_dims)})
    shifted = Descriptors(**{**d.__dict__, "centroid": tuple(v + 0.5 for v in d.centroid)})
    assert mismatches(d, wider) == ["obb_dims"]
    assert mismatches(d, shifted) == ["centroid"]


def test_inch_export_matches_mm_export_per_part():
    mm, inch = load_assembly(MM_FILE), load_assembly(INCH_FILE)
    for a, b in zip(mm.leaves(), inch.leaves()):
        assert a.name == b.name
        assert mismatches(describe(a), describe(b)) == [], a.name


def test_third_moment_of_a_cone():
    # Apex at the origin, axis +Z: the density along z is proportional to
    # z**2, which gives a central third moment of -V * h**3 / 160.
    radius, height = 10.0, 30.0
    cone = cq.Solid.makeCone(radius, 0, height).mirror("XY").translate((0, 0, height)).wrapped
    volume = math.pi * radius**2 * height / 3
    centroid = np.array([0, 0, 3 * height / 4])
    moments = _third_moments(cone, centroid, np.eye(3), deflection=0.03)
    assert moments[2] == pytest.approx(-volume * height**3 / 160, rel=5e-3)
    assert moments[:2] == pytest.approx([0, 0], abs=1e-6 * volume * height**3)


def test_describe_does_not_mesh_the_callers_shape():
    shape = cq.Workplane().box(10, 20, 30).val().wrapped
    describe_shape(shape)
    face = TopoDS.Face_s(TopExp_Explorer(shape, TopAbs_FACE).Current())
    assert BRep_Tool.Triangulation_s(face, TopLoc_Location()) is None


def test_non_solid_is_rejected():
    face = cq.Workplane().rect(10, 10).extrude(1).faces(">Z").val().wrapped
    with pytest.raises(ValueError):
        describe_shape(face)


def test_axis_sign_flags(parts):
    assert parts["l_bracket"].axis_sign_ambiguous == (False, False, False)
    assert parts["fusion"].axis_sign_ambiguous == (True, True, True)
    assert parts["weak_chiral_block"].axis_sign_ambiguous == (True, True, True)


def test_canonical_frame_is_rigid_and_sits_at_the_centroid():
    shape = load_assembly(FILES["l_bracket"]).instances[0].shape
    _, frame = describe_with_frame(shape)
    rotation = frame[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(frame[:3, 3], principal_frame(shape).centroid)


def test_canonical_frame_follows_the_part_when_it_is_moved():
    # The rotated fixture is the bracket rotated about ROTATION_AXIS, then
    # translated by OFFSET: its frame must be that motion applied to the
    # original frame.
    _, original = describe_with_frame(load_assembly(FILES["l_bracket"]).instances[0].shape)
    _, moved = describe_with_frame(load_assembly(FILES["l_bracket_rot45"]).instances[0].shape)
    location = cq.Location(OFFSET) * cq.Location((0, 0, 0), ROTATION_AXIS, ROTATION_DEG)
    motion = _trsf_to_matrix(location.wrapped.Transformation())
    np.testing.assert_allclose(moved, motion @ original, atol=1e-6)


def test_mirrored_part_gets_a_proper_frame():
    _, frame = describe_with_frame(load_assembly(FILES["l_bracket_mirror"]).instances[0].shape)
    assert np.linalg.det(frame[:3, :3]) == pytest.approx(1.0)
