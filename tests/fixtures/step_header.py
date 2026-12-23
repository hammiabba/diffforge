"""Fixed STEP header fields, so regenerating a fixture reproduces it byte for byte.

OCC stamps FILE_NAME with the current time when a writer's model is
created. Every generator calls pin_header() on the model after Transfer
and before Write. The other header fields (preprocessor and system
names) come from the pinned OCC version.
"""

from pathlib import Path

import cadquery as cq
from OCP.APIHeaderSection import APIHeaderSection_MakeHeader
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_HAsciiString

# Platform the committed fixtures were written on, as "<system> <machine>".
# Rerunning a generator there reproduces the files byte for byte. Elsewhere
# the C math library can round sin, cos and boolean results differently in
# the last bit, which shows as values like 2.8E-17 instead of 0.
GENERATED_ON = "Darwin arm64"

TIMESTAMP = "2026-01-01T00:00:00"
AUTHOR = "diffforge fixtures"
ORGANIZATION = "diffforge"


def pin_header(model) -> None:
    header = APIHeaderSection_MakeHeader(model)
    header.SetTimeStamp(TCollection_HAsciiString(TIMESTAMP))
    header.SetAuthorValue(1, TCollection_HAsciiString(AUTHOR))
    header.SetOrganizationValue(1, TCollection_HAsciiString(ORGANIZATION))
    header.Apply(model)


def write_shape(shape: cq.Shape, path: Path, unit: str = "MM") -> None:
    """Write one shape as a plain (non-assembly) STEP file in `unit`.

    Same settings as CadQuery's Shape.exportStep defaults, plus the pinned header.
    """
    writer = STEPControl_Writer()
    Interface_Static.SetIVal_s("write.surfacecurve.mode", 1)
    Interface_Static.SetIVal_s("write.precision.mode", 0)
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    Interface_Static.SetCVal_s("write.step.unit", unit)
    writer.Transfer(shape.wrapped, STEPControl_AsIs)
    pin_header(writer.Model())
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP export failed: {path}")
