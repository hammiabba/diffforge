"""Read a STEP assembly into a tree of instances, with all lengths in mm."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from OCP.gp import gp_Trsf
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name, TDataStd_TreeNode
from OCP.TDF import TDF_AttributeIterator, TDF_Label, TDF_LabelSequence, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape
from OCP.UnitsMethods import UnitsMethods_LengthUnit_Millimeter
from OCP.XCAFDoc import (
    XCAFDoc,
    XCAFDoc_DocumentTool,
    XCAFDoc_LengthUnit,
    XCAFDoc_Material,
    XCAFDoc_ShapeTool,
)


@dataclass
class Instance:
    """One placed occurrence of a part or subassembly."""

    instance_id: int  # stable within one load only
    name: str
    transform: np.ndarray  # 4x4, relative to parent, mm
    world_transform: np.ndarray  # 4x4, derived: parent world @ transform
    parent: int | None
    shape: TopoDS_Shape  # the definition, in its own frame
    definition: str  # XCAF label entry; identical instances share it
    material: str | None = None
    has_density: bool = False  # the file gives a density for the material
    children: list[int] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def world_shape(self) -> TopoDS_Shape:
        """The shape placed where it sits in the assembly."""
        return self.shape.Moved(TopLoc_Location(_matrix_to_trsf(self.world_transform)))


@dataclass
class Assembly:
    instances: list[Instance]  # indexed by instance_id, depth-first order
    roots: list[int]

    def leaves(self) -> list[Instance]:
        return [i for i in self.instances if i.is_leaf]

    def by_name(self, name: str) -> list[Instance]:
        return [i for i in self.instances if i.name == name]


def load_assembly(path: str | Path) -> Assembly:
    doc = _read_step(Path(path))
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    assembly = Assembly(instances=[], roots=[])
    free = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        # A free shape is a top-level definition, not a placed component, so
        # it has no parent to be relative to.
        root_id = _add(assembly, free.Value(i), None, np.eye(4))
        assembly.roots.append(root_id)
    return assembly


def _read_step(path: Path) -> TDocStd_Document:
    if not path.is_file():
        raise FileNotFoundError(path)

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    # D2: the reader converts the file's units into the document's unit.
    # Setting it on the document makes mm explicit instead of relying on the
    # process-wide xstep.cascade.unit default, which other code can change.
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, 1.0, UnitsMethods_LengthUnit_Millimeter)

    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetMatMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"cannot read STEP file: {path}")
    if not reader.Transfer(doc):
        raise ValueError(f"cannot transfer STEP file into XCAF: {path}")

    unit = XCAFDoc_LengthUnit()
    if not doc.Main().Root().FindAttribute(XCAFDoc_LengthUnit.GetID_s(), unit) or not np.isclose(
        unit.GetUnitValue(), 0.001
    ):
        raise ValueError(f"document length unit is not mm after reading {path}")
    return doc


def _add(assembly: Assembly, label: TDF_Label, parent: Instance | None, transform: np.ndarray) -> int:
    definition = TDF_Label()
    if not XCAFDoc_ShapeTool.GetReferredShape_s(label, definition):
        definition = label

    world = transform if parent is None else parent.world_transform @ transform
    material, has_density = _material(label) or _material(definition) or (None, False)
    instance = Instance(
        instance_id=len(assembly.instances),
        name=_name(label) or _name(definition) or "",
        transform=transform,
        world_transform=world,
        parent=None if parent is None else parent.instance_id,
        shape=XCAFDoc_ShapeTool.GetShape_s(definition),
        definition=_entry(definition),
        material=material,
        has_density=has_density,
    )
    assembly.instances.append(instance)

    if XCAFDoc_ShapeTool.IsAssembly_s(definition):
        components = TDF_LabelSequence()
        XCAFDoc_ShapeTool.GetComponents_s(definition, components)
        for i in range(1, components.Length() + 1):
            component = components.Value(i)
            local = _trsf_to_matrix(XCAFDoc_ShapeTool.GetLocation_s(component).Transformation())
            instance.children.append(_add(assembly, component, instance, local))
    return instance.instance_id


def _name(label: TDF_Label) -> str | None:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return None


def _entry(label: TDF_Label) -> str:
    entry = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, entry)
    return entry.ToCString()


def _material(label: TDF_Label) -> tuple[str, bool] | None:
    """(material name, whether a density is given), or None."""
    # XCAF links a shape to its material through a tree node whose father is
    # the material label. Label.FindAttribute with a TDataStd_TreeNode
    # crashes in OCP 7.9, so walk the label's attributes instead.
    ref_id = XCAFDoc.MaterialRefGUID_s()
    it = TDF_AttributeIterator(label)
    while it.More():
        attr = it.Value()
        if attr.ID().IsSame(ref_id) and isinstance(attr, TDataStd_TreeNode) and attr.HasFather():
            material = XCAFDoc_Material()
            if attr.Father().Label().FindAttribute(XCAFDoc_Material.GetID_s(), material):
                return material.GetName().ToCString(), material.GetDensity() > 0
        it.Next()
    return None


def _trsf_to_matrix(trsf: gp_Trsf) -> np.ndarray:
    m = np.eye(4)
    for row in range(3):
        for col in range(4):
            m[row, col] = trsf.Value(row + 1, col + 1)
    return m


def _matrix_to_trsf(m: np.ndarray) -> gp_Trsf:
    trsf = gp_Trsf()
    trsf.SetValues(*(float(v) for v in m[:3, :].ravel()))
    return trsf
