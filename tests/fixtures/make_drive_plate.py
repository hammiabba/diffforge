"""Generate the drive_plate test assembly as STEP, once in mm and once in inches.

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_drive_plate

The STEP files are committed. Rerunning this script reproduces them byte
for byte (fixed header, fixed write order); tests/test_fixtures.py checks
that. Tests import PLACEMENTS, MATERIALS and expected_transform()
from here, so the ground truth comes from the same numbers that built the
model.
"""

from pathlib import Path

import cadquery as cq
import numpy as np
from cadquery.occ_impl.assembly import toCAF
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

from fixtures.step_header import AP214, pin_header, set_schema

HERE = Path(__file__).parent
MM_FILE = HERE / "drive_plate_mm.step"
INCH_FILE = HERE / "drive_plate_inch.step"

ROOT = "drive_plate"

# name: (parent, translation in mm, rotation axis, rotation in degrees)
# Order matches the order components are added, which is the order XCAF
# reads them back in.
PLACEMENTS = {
    "base_plate": (ROOT, (0, 0, 0), (0, 0, 1), 0),
    "bolt_1": (ROOT, (50, 30, -12), (0, 0, 1), 0),
    "bolt_2": (ROOT, (-50, 30, -12), (0, 0, 1), 0),
    "bolt_3": (ROOT, (-50, -30, -12), (0, 0, 1), 0),
    "bolt_4": (ROOT, (50, -30, -12), (0, 0, 1), 0),
    "motor_mount": (ROOT, (20, 0, 4), (0, 0, 1), 30),
    "bracket": ("motor_mount", (0, 0, 25), (0, 0, 1), 0),
    "motor": ("motor_mount", (0, -5, 35), (1, 0, 0), 90),
}

BOLTS = ["bolt_1", "bolt_2", "bolt_3", "bolt_4"]
MATERIALS = {"motor": "steel"}


def expected_transform(name: str) -> np.ndarray:
    """4x4 transform of `name` relative to its parent, built without OCC."""
    _, translation, axis, degrees = PLACEMENTS[name]
    k = np.array(axis, dtype=float)
    k /= np.linalg.norm(k)
    theta = np.radians(degrees)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    rotation = np.eye(3) + np.sin(theta) * cross + (1 - np.cos(theta)) * cross @ cross
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation
    return m


def _location(name: str) -> cq.Location:
    _, translation, axis, degrees = PLACEMENTS[name]
    return cq.Location(translation, axis, degrees)


def build() -> cq.Assembly:
    plate = cq.Workplane().box(120, 80, 8)
    # Shaft from z=0 to 16, head on top; placed at z=-12 the head sits on the plate.
    bolt = cq.Workplane().circle(3).extrude(16).faces(">Z").workplane().circle(5).extrude(4)
    bracket = cq.Workplane().box(40, 10, 50)
    motor = cq.Workplane().circle(15).extrude(40)

    mount = (
        cq.Assembly(name="motor_mount")
        .add(bracket, name="bracket", loc=_location("bracket"))
        .add(motor, name="motor", loc=_location("motor"), material=cq.Material(MATERIALS["motor"]))
    )
    assembly = cq.Assembly(name=ROOT).add(plate, name="base_plate", loc=_location("base_plate"))
    # The same Workplane object for every bolt, so the export writes one
    # shared definition with four instances.
    for name in BOLTS:
        assembly.add(bolt, name=name, loc=_location(name))
    assembly.add(mount, name="motor_mount", loc=_location("motor_mount"))
    return assembly


def _name_unnamed_components(doc) -> None:
    # CadQuery leaves the subassembly's instance label unnamed, so the STEP
    # usage occurrence is written with an empty name and OCC reads its entity
    # id ("8") back as the name. Give it the subassembly's name instead.
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    labels = TDF_LabelSequence()
    tool.GetShapes(labels)
    for i in range(1, labels.Length() + 1):
        components = TDF_LabelSequence()
        XCAFDoc_ShapeTool.GetComponents_s(labels.Value(i), components)
        for j in range(1, components.Length() + 1):
            component = components.Value(j)
            if component.IsAttribute(TDataStd_Name.GetID_s()):
                continue
            referred = TDF_Label()
            XCAFDoc_ShapeTool.GetReferredShape_s(component, referred)
            name = TDataStd_Name()
            referred.FindAttribute(TDataStd_Name.GetID_s(), name)
            TDataStd_Name.Set_s(component, TCollection_ExtendedString(name.Get().ToExtString()))


def _rename_components(doc, rename: dict[str, str]) -> None:
    # cq.Assembly needs unique names, but real exports often repeat one
    # (stacked shims all called "shim"), so instance names are changed here.
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    labels = TDF_LabelSequence()
    tool.GetShapes(labels)
    for i in range(1, labels.Length() + 1):
        components = TDF_LabelSequence()
        XCAFDoc_ShapeTool.GetComponents_s(labels.Value(i), components)
        for j in range(1, components.Length() + 1):
            component = components.Value(j)
            name = TDataStd_Name()
            if component.FindAttribute(TDataStd_Name.GetID_s(), name) and name.Get().ToExtString() in rename:
                new = rename[name.Get().ToExtString()]
                TDataStd_Name.Set_s(component, TCollection_ExtendedString(new))


def export(
    assembly: cq.Assembly, path: Path, unit: str, rename: dict[str, str] | None = None, schema: str = AP214
) -> None:
    """Write STEP with lengths converted from mm into `unit` ("MM" or "INCH").

    rename maps instance names in the assembly to the names written to STEP.
    """
    _, doc = toCAF(assembly, True)
    _name_unnamed_components(doc)
    _rename_components(doc, rename or {})

    writer = STEPCAFControl_Writer()
    set_schema(schema)
    writer.SetNameMode(True)
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    Interface_Static.SetCVal_s("write.step.unit", unit)
    if not writer.Transfer(doc, STEPControl_AsIs):
        raise RuntimeError(f"STEP transfer failed: {path}")
    pin_header(writer.ChangeWriter().Model())
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP export failed: {path}")


def main() -> None:
    assembly = build()
    export(assembly, MM_FILE, "MM")
    export(assembly, INCH_FILE, "INCH")
    print(f"wrote {MM_FILE.name} and {INCH_FILE.name}")


if __name__ == "__main__":
    main()
