"""Ingestion: assembly tree, names, transforms, instancing and units (spec step 2, D2)."""

from pathlib import Path

import numpy as np
import pytest
from fixtures.make_drive_plate import (
    BOLTS,
    INCH_FILE,
    MATERIALS,
    MM_FILE,
    PLACEMENTS,
    ROOT,
    expected_transform,
)
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.Interface import Interface_Static

from diffforge.ingest import Assembly, Instance, load_assembly

FUSION_PART = Path(__file__).parent / "fixtures" / "test-part-fusion.step"


@pytest.fixture(scope="module")
def mm() -> Assembly:
    return load_assembly(MM_FILE)


@pytest.fixture(scope="module")
def inch() -> Assembly:
    return load_assembly(INCH_FILE)


def _one(assembly: Assembly, name: str) -> Instance:
    found = assembly.by_name(name)
    assert len(found) == 1, f"expected one instance named {name!r}, got {len(found)}"
    return found[0]


def _geometry(shape):
    volume, surface = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, volume)
    BRepGProp.SurfaceProperties_s(shape, surface)
    c = volume.CentreOfMass()
    return volume.Mass(), surface.Mass(), np.array([c.X(), c.Y(), c.Z()])


def test_tree_names_and_parents(mm):
    assert len(mm.roots) == 1
    root = mm.instances[mm.roots[0]]
    assert root.name == ROOT
    assert root.parent is None

    names = [i.name for i in mm.instances if i is not root]
    assert names == list(PLACEMENTS)

    for name, (parent, *_) in PLACEMENTS.items():
        instance = _one(mm, name)
        assert mm.instances[instance.parent].name == parent
        assert instance.instance_id in mm.instances[instance.parent].children


def test_subassembly_is_an_inner_node(mm):
    mount = _one(mm, "motor_mount")
    assert not mount.is_leaf
    assert [mm.instances[c].name for c in mount.children] == ["bracket", "motor"]
    assert {i.name for i in mm.leaves()} == set(PLACEMENTS) - {"motor_mount"}


def test_transforms_relative_to_parent(mm):
    for name in PLACEMENTS:
        np.testing.assert_allclose(_one(mm, name).transform, expected_transform(name), atol=1e-9)


def test_world_transform_composes_parents(mm):
    for name in ["bracket", "motor"]:
        expected = expected_transform("motor_mount") @ expected_transform(name)
        np.testing.assert_allclose(_one(mm, name).world_transform, expected, atol=1e-9)


def test_world_shape_sits_at_placement(mm):
    # Bolts are round and unrotated, so the placed centroid's x, y must be
    # the placement's x, y.
    for name in BOLTS:
        _, _, centroid = _geometry(_one(mm, name).world_shape())
        np.testing.assert_allclose(centroid[:2], PLACEMENTS[name][1][:2], atol=1e-6)


def test_identical_parts_share_one_definition(mm):
    bolts = [_one(mm, name) for name in BOLTS]
    assert len({b.definition for b in bolts}) == 1
    assert all(b.shape.IsSame(bolts[0].shape) for b in bolts)
    # plate, bolt, bracket, motor: four unique parts behind seven leaves
    assert len({leaf.definition for leaf in mm.leaves()}) == 4


def test_material_survives_round_trip(mm):
    for leaf in mm.leaves():
        assert leaf.material == MATERIALS.get(leaf.name)
        # CadQuery writes its default density (7.85 g/cm^3) with every material.
        assert leaf.has_density == (leaf.name in MATERIALS)


def test_inch_export_matches_mm_export(mm, inch):
    assert len(inch.instances) == len(mm.instances)
    for a, b in zip(mm.instances, inch.instances):
        assert (a.name, a.parent, a.children) == (b.name, b.parent, b.children)
        np.testing.assert_allclose(b.transform, a.transform, atol=1e-6)
        np.testing.assert_allclose(b.world_transform, a.world_transform, atol=1e-6)

    for a, b in zip(mm.leaves(), inch.leaves()):
        vol_a, area_a, c_a = _geometry(a.world_shape())
        vol_b, area_b, c_b = _geometry(b.world_shape())
        assert vol_b == pytest.approx(vol_a, rel=1e-9)
        assert area_b == pytest.approx(area_a, rel=1e-9)
        np.testing.assert_allclose(c_b, c_a, atol=1e-6)

    groups_a = [[i.definition == j.definition for j in mm.leaves()] for i in mm.leaves()]
    groups_b = [[i.definition == j.definition for j in inch.leaves()] for i in inch.leaves()]
    assert groups_a == groups_b


def test_units_do_not_depend_on_global_reader_setting():
    # CadQuery's exporter and other code change this process-wide setting;
    # loading must still give mm.
    previous = Interface_Static.CVal_s("xstep.cascade.unit")
    Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
    try:
        bolt = _one(load_assembly(MM_FILE), "bolt_1")
    finally:
        Interface_Static.SetCVal_s("xstep.cascade.unit", previous)
    np.testing.assert_allclose(bolt.transform[:3, 3], PLACEMENTS["bolt_1"][1], atol=1e-9)


def test_fusion_part_loads_as_one_instance():
    assembly = load_assembly(FUSION_PART)
    assert len(assembly.instances) == 1
    part = assembly.instances[0]
    assert part.parent is None and part.is_leaf
    np.testing.assert_allclose(part.world_transform, np.eye(4))

    # 50 x 30 x 10 mm block with a centred 6 mm hole, measured Dec 22, 2026.
    assert part.material == "Steel" and part.has_density

    volume, area, _ = _geometry(part.shape)
    assert volume == pytest.approx(14717.2567, abs=1e-3)
    assert area == pytest.approx(4731.9469, abs=1e-3)

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(part.shape, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    dims = sorted([xmax - xmin, ymax - ymin, zmax - zmin])
    assert dims == pytest.approx([10, 30, 50], abs=1e-6)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_assembly(tmp_path / "missing.step")
