"""Generate the built-in calibration set: five parts, each exported several ways.

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_calibration_set

Files are named <part>-<source>.step, the layout `diffforge calibrate`
reads. Every source is the same physical part, so any descriptor
difference within a part is export noise. All of it is OCC writing and OCC
reading, so this measures OCC-only noise; Fusion and Onshape exports are
what will set the thresholds.

placements.json maps a file stem to the 4x4 world motion (mm) applied to
the part in that file, relative to the reference export. Files not listed
are not moved. It is ground truth from the numbers below, not measured.
"""

import json
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.UnitsMethods import UnitsMethods_LengthUnit_Millimeter
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

from fixtures.make_drive_plate import export
from fixtures.step_header import AP242, write_shape

HERE = Path(__file__).parent / "calibration"
PLACEMENTS_FILE = HERE / "placements.json"

# Sources, in the order they are written. "cadquery" is the reference.
SOURCES = [
    "cadquery",
    "cadquery_inch",
    "cadquery_ap242",
    "cadquery_rotated",
    "cadquery_moved",
    "cadquery_roundtrip",
]

# cadquery_rotated: the geometry itself is rotated and moved before export,
# about an axis that is not a principal axis of any part.
ROTATED = ((12, -7, 31), (1, 2, 3), 37)  # translation mm, axis, degrees
# cadquery_moved: the geometry is unchanged and placed by an assembly
# transform, so the motion lives in the STEP placement instead.
MOVED = ((-150, 80, 25), (3, -1, 2), 120)


def bracket() -> cq.Shape:
    # Unequal legs, a filleted inner corner and holes in both legs, placed
    # so that no mirror plane survives.
    profile = [(0, 0), (60, 0), (60, 6), (6, 6), (6, 40), (0, 40)]
    body = cq.Workplane("XY").polyline(profile).close().extrude(30)
    body = body.edges("|Z").edges(cq.selectors.NearestToPointSelector((6, 6, 15))).fillet(5)
    hole = cq.Workplane("XZ").center(40, 12).circle(3.3).extrude(-10)
    slot = cq.Workplane("YZ").center(26, 20).circle(2.75).extrude(10)
    return body.cut(hole).cut(slot.translate((-2, 0, 0))).val()


def shaft() -> cq.Shape:
    # 20 mm shaft, 120 long, chamfered ends, a 6 mm keyway 3.5 deep near
    # one end.
    body = cq.Workplane().circle(10).extrude(120).faces(">Z or <Z").chamfer(1)
    keyway = cq.Workplane().box(7, 6, 30).translate((10, 0, 95))
    return body.cut(keyway).val()


def pulley() -> cq.Shape:
    # Revolved profile in (radius, height): 12 mm bore, 60 mm rim, 20 wide,
    # with a V groove. Fully axisymmetric.
    profile = [(6, 0), (30, 0), (30, 6), (24, 10), (30, 14), (30, 20), (6, 20)]
    return cq.Workplane("XZ").polyline(profile).close().revolve(360, (0, 0, 0), (0, 1, 0)).val()


def washer() -> cq.Shape:
    # ISO 7089 M5: 5.3 bore, 10 outside, 1 thick.
    return cq.Workplane().circle(5).circle(2.65).extrude(1).val()


def housing() -> cq.Shape:
    # 300 x 200 x 100 open box, 4 mm walls, rounded vertical edges, a boss
    # on one side wall and a cable hole in another, off centre.
    box = cq.Workplane().box(300, 200, 100).edges("|Z").fillet(10).faces(">Z").shell(-4)
    boss = cq.Workplane("XZ").center(80, 10).circle(15).extrude(10).translate((0, -100, 0))
    cable = cq.Workplane("YZ").center(-40, -20).circle(10).extrude(20).translate((140, 0, 0))
    return box.union(boss).cut(cable).val()


PARTS = {
    "bracket": bracket,
    "shaft": shaft,
    "pulley": pulley,
    "washer": washer,
    "housing": housing,
}


def motion(spec) -> np.ndarray:
    """4x4 matrix for (translation, axis, degrees): rotate about the origin, then translate."""
    translation, axis, degrees = spec
    location = cq.Location(cq.Vector(*translation), cq.Vector(*axis), degrees)
    trsf = location.wrapped.Transformation()
    m = np.eye(4)
    for row in range(3):
        for col in range(4):
            m[row, col] = trsf.Value(row + 1, col + 1)
    return m


def read_shape(path: Path) -> cq.Shape:
    """The single free shape of a STEP file, read in mm through XCAF."""
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, 1.0, UnitsMethods_LengthUnit_Millimeter)
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise RuntimeError(f"cannot read {path}")
    free = TDF_LabelSequence()
    XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()).GetFreeShapes(free)
    if free.Length() != 1:
        raise RuntimeError(f"expected one shape in {path}, found {free.Length()}")
    return cq.Shape.cast(XCAFDoc_ShapeTool.GetShape_s(free.Value(1)))


def write(part: str, source: str, shape: cq.Shape) -> None:
    path = HERE / f"{part}-{source}.step"
    if source == "cadquery_inch":
        write_shape(shape, path, unit="INCH")
    elif source == "cadquery_ap242":
        write_shape(shape, path, schema=AP242)
    elif source == "cadquery_rotated":
        translation, axis, degrees = ROTATED
        write_shape(shape.rotate(cq.Vector(0, 0, 0), cq.Vector(*axis), degrees).translate(translation), path)
    elif source == "cadquery_moved":
        translation, axis, degrees = MOVED
        placed = cq.Assembly(name=f"{part}_placed").add(
            cq.Workplane().add(shape), name=part, loc=cq.Location(cq.Vector(*translation), cq.Vector(*axis), degrees)
        )
        export(placed, path, "MM")
    elif source == "cadquery_roundtrip":
        # Read the reference export back and write it again.
        write_shape(read_shape(HERE / f"{part}-cadquery.step"), path)
    else:
        write_shape(shape, path)


def placements() -> dict[str, list[list[float]]]:
    out = {}
    for part in PARTS:
        out[f"{part}-cadquery_rotated"] = motion(ROTATED).tolist()
        out[f"{part}-cadquery_moved"] = motion(MOVED).tolist()
    return out


def main() -> None:
    HERE.mkdir(exist_ok=True)
    for part, build in PARTS.items():
        shape = build()
        for source in SOURCES:
            write(part, source, shape)
    PLACEMENTS_FILE.write_text(json.dumps(placements(), indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(PARTS) * len(SOURCES)} STEP files and {PLACEMENTS_FILE.name} in {HERE}")


if __name__ == "__main__":
    main()
