"""Smoke tests: the geometry stack installs and reads STEP the way the spec requires."""

from pathlib import Path

import cadquery as cq
import pytest
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_SOLID
from OCP.XCAFDoc import XCAFDoc_DocumentTool

FIXTURES = Path(__file__).parent / "fixtures"


def _volume(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


def test_package_imports():
    import diffforge  # noqa: F401


def test_cadquery_builds_box():
    box = cq.Workplane("XY").box(50, 30, 10).val()
    assert box.isValid()
    assert box.Volume() == pytest.approx(50 * 30 * 10)


def test_read_fusion_part_with_xcaf():
    # XCAF, not STEPControl_Reader: the basic reader flattens the assembly
    # tree and drops names and instance transforms.
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)

    assert reader.ReadFile(str(FIXTURES / "test-part-fusion.step")) == IFSelect_RetDone
    assert reader.Transfer(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    assert labels.Length() == 1

    label = labels.Value(1)
    assert not shape_tool.IsAssembly_s(label)
    shape = shape_tool.GetShape_s(label)
    assert shape.ShapeType() == TopAbs_SOLID

    # 50 x 30 x 10 mm block with a centred 6 mm hole, measured Dec 22, 2026.
    assert _volume(shape) == pytest.approx(14717.2567, abs=1e-3)
