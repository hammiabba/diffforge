"""Per-part geometric descriptors, independent of how the part is placed or drawn.

Every descriptor is computed in the part's principal-axis frame, so moving,
rotating or redrawing a part along another axis leaves it unchanged. Only a
mirror image changes it, and only in `handedness` (D3).

Principal-axis frame convention:
- Origin at the centroid. Axes are the eigenvectors of the inertia tensor
  about the centroid, ordered by ascending eigenvalue (axis 1 has the
  smallest moment of inertia, so it is usually the part's long direction).
- Each axis points the way the part's third moment along it is positive:
  integral of u**3 dV > 0, where u is the coordinate along that axis.
- If two eigenvalues are nearly equal (cylinder, cube) the axes in that
  plane are arbitrary, and if a third moment is nearly zero (part symmetric
  along that axis) its sign is arbitrary. Either way `axes_ambiguous` is
  set and `handedness` is None. It is never guessed.

Skew dead band. The skew along an axis is its third moment divided by
V * sigma**3, where sigma**2 is the second moment along it divided by V.
Both are in mm**6, so the skew is dimensionless and the bands below hold
for a part of any size:
- |skew| < SKEW_AMBIGUOUS: the axis sign is noise; `axes_ambiguous`.
- SKEW_AMBIGUOUS <= |skew| < SKEW_STRONG: the sign is probably right but
  close enough to noise that another export could flip it, so
  `handedness_weak` is set and `handedness` is None.
- |skew| >= SKEW_STRONG on every axis: `handedness` is +1 or -1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape

from diffforge.ingest import Instance

# Placeholders until tolerance calibration in Phase 2 (D5).
EIGEN_GAP_TOL = 1e-3  # eigenvalue gap, relative to the largest eigenvalue
SKEW_AMBIGUOUS = 1e-3  # |skew| below this: axis sign undetermined
SKEW_STRONG = 1e-2  # |skew| at or above this on all axes: handedness known
REL_TOL = 1e-6  # descriptor comparison, relative
ABS_TOL = 1e-6  # descriptor comparison, absolute floor for values near zero

# Mesh for the third moments. The linear deflection is this fraction of
# the part's RMS radius about its centroid, which is the same for every
# placement and drawing axis of the part, so a rotated or re-exported copy
# is meshed to the same relative accuracy. A fixed deflection in mm would
# mesh a washer far more coarsely than a housing.
MESH_DEFLECTION = 1e-3
MESH_ANGLE = 0.1  # radians


@dataclass(frozen=True)
class Descriptors:
    volume: float  # mm^3
    surface_area: float  # mm^2
    obb_dims: tuple[float, float, float]  # mm, extents along principal axes 1, 2, 3
    centroid: tuple[float, float, float]  # mm, centroid relative to the OBB centre, principal frame
    inertia_eigenvalues: tuple[float, float, float]  # mm^5 (unit density), ascending
    handedness: int | None  # +1 or -1; None when axes_ambiguous or handedness_weak
    axes_ambiguous: bool
    handedness_weak: bool  # every axis sign is set, but at least one only weakly
    inertia_degenerate: bool  # eigenvalue tie: obb_dims and centroid depend on an arbitrary axis choice
    face_count: int  # weak signal: kernels split faces differently
    edge_count: int  # weak signal
    cylinder_radii: tuple[float, ...]  # mm, one per cylindrical face, ascending
    # Per principal axis: its sign is not strongly fixed (skew below
    # SKEW_STRONG), so another export may flip it. Not compared by
    # mismatches(); used to compare orientations.
    axis_sign_ambiguous: tuple[bool, bool, bool] = (False, False, False)


# Descriptors are geometry only. Material lives on the assembly node, like
# the name, and is compared there (material_changed in D6).
GEOMETRY_FIELDS = [
    "volume",
    "surface_area",
    "obb_dims",
    "centroid",
    "inertia_eigenvalues",
    "handedness",
    "face_count",
    "edge_count",
    "cylinder_radii",
]

# Fields that depend on the choice of axes within a tied eigenvalue plane.
# When either part is inertia_degenerate that choice is arbitrary (a square
# bar's box can be measured across its diagonal in one export and across
# its flats in another), so these fields are not compared.
AXIS_DEPENDENT_FIELDS = ("obb_dims", "centroid")


def compared_fields(a: Descriptors, b: Descriptors) -> list[str]:
    """GEOMETRY_FIELDS that are meaningful to compare between a and b."""
    if a.inertia_degenerate or b.inertia_degenerate:
        return [name for name in GEOMETRY_FIELDS if name not in AXIS_DEPENDENT_FIELDS]
    return list(GEOMETRY_FIELDS)


def describe(instance: Instance) -> Descriptors:
    return describe_shape(instance.shape)


def describe_with_frame(shape: TopoDS_Shape) -> tuple[Descriptors, np.ndarray]:
    """Descriptors, and the 4x4 canonical frame of the part in its own coordinates."""
    frame = principal_frame(shape)
    return _describe(shape, frame), canonical_frame(frame)


def canonical_frame(frame: Frame) -> np.ndarray:
    """Rigid 4x4 placing the principal frame in the part's own coordinates.

    Columns are the oriented principal axes, the translation is the
    centroid. If the oriented axes are left-handed (a mirrored part), the
    third axis is flipped so the frame is a proper rotation; the same part
    always gets the same flip, so frames of one part stay comparable.
    """
    rotation = frame.axes.copy()
    if np.linalg.det(rotation) < 0:
        rotation[:, 2] *= -1
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = frame.centroid
    return out


class Frame(NamedTuple):
    volume: float
    centroid: np.ndarray  # part coordinates
    eigenvalues: np.ndarray  # ascending
    axes: np.ndarray  # columns, oriented so each skew is >= 0
    skew: np.ndarray  # dimensionless, >= 0 after orienting


def principal_frame(shape: TopoDS_Shape) -> Frame:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    volume = props.Mass()
    if volume <= 0:
        raise ValueError("descriptors need a closed solid with positive volume")
    c = props.CentreOfMass()
    centroid = np.array([c.X(), c.Y(), c.Z()])
    m = props.MatrixOfInertia()  # about the centroid
    inertia = np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    eigenvalues, axes = np.linalg.eigh(inertia)  # ascending, axes as columns

    # Second moment along axis k from the principal moments, exactly:
    # integral of u_k**2 dV = trace(I) / 2 - lambda_k.
    second = eigenvalues.sum() / 2 - eigenvalues
    sigma = np.sqrt(second / volume)
    third = _third_moments(shape, centroid, axes, MESH_DEFLECTION * rms_radius(eigenvalues, volume))
    skew = third / (volume * sigma**3)
    axes = axes * np.where(skew < 0, -1.0, 1.0)
    return Frame(volume, centroid, eigenvalues, axes, np.abs(skew))


def rms_radius(eigenvalues: np.ndarray, volume: float) -> float:
    """RMS distance of the solid from its centroid, mm: the same for every placement of the part.

    The second moments along the principal axes are trace(I) / 2 -
    lambda_k; their sum is the squared RMS radius times the volume.
    """
    second = np.sum(eigenvalues) / 2 - np.asarray(eigenvalues)
    return float(np.sqrt(second.sum() / volume))


def describe_shape(shape: TopoDS_Shape) -> Descriptors:
    return _describe(shape, principal_frame(shape))


def _describe(shape: TopoDS_Shape, frame: Frame) -> Descriptors:
    volume, centroid, eigenvalues, axes, skew = frame
    surface = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, surface)

    inertia_degenerate = bool(np.any(np.diff(eigenvalues) < EIGEN_GAP_TOL * eigenvalues[-1]))
    axes_ambiguous = inertia_degenerate or bool(np.any(skew < SKEW_AMBIGUOUS))
    strong = skew >= SKEW_STRONG
    handedness_weak = not axes_ambiguous and not bool(strong.all())
    known = not axes_ambiguous and not handedness_weak
    handedness = int(round(np.linalg.det(axes))) if known else None

    obb_dims, offset = _oriented_box(shape, centroid, axes)
    # Along an axis whose sign is not strongly fixed, another export could
    # flip it, so only the size of the offset is kept.
    offset = np.where(strong, offset, np.abs(offset))

    return Descriptors(
        volume=float(volume),
        surface_area=float(surface.Mass()),
        obb_dims=tuple(float(v) for v in obb_dims),
        centroid=tuple(float(v) for v in offset),
        inertia_eigenvalues=tuple(float(v) for v in eigenvalues),
        handedness=handedness,
        axes_ambiguous=axes_ambiguous,
        handedness_weak=handedness_weak,
        inertia_degenerate=inertia_degenerate,
        face_count=_count(shape, TopAbs_FACE),
        edge_count=_count(shape, TopAbs_EDGE),
        cylinder_radii=_cylinder_radii(shape),
        axis_sign_ambiguous=tuple(bool(v) for v in ~strong),
    )


def mismatches(a: Descriptors, b: Descriptors, rel_tol: float = REL_TOL, abs_tol: float = ABS_TOL) -> list[str]:
    """Names of geometry descriptors that differ beyond tolerance.

    OBB dims and centroid offset are skipped when either part is
    inertia_degenerate, the same rule the matcher's descriptor_cost uses.
    """
    out = []
    for name in compared_fields(a, b):
        x, y = getattr(a, name), getattr(b, name)
        if name == "handedness":
            # Unknown handedness is not evidence of a change.
            differ = x is not None and y is not None and x != y
        elif isinstance(x, int):
            differ = x != y
        else:
            x, y = np.atleast_1d(x), np.atleast_1d(y)
            differ = x.shape != y.shape or not np.allclose(x, y, rtol=rel_tol, atol=abs_tol)
        if differ:
            out.append(name)
    return out


def _third_moments(shape: TopoDS_Shape, centroid: np.ndarray, axes: np.ndarray, deflection: float) -> np.ndarray:
    """Integral of u**3 dV along each axis, from a triangulation of the boundary.

    GProp only goes up to second-order moments. Each boundary triangle and
    the centroid form a tetrahedron, and for a linear function u over a
    tetrahedron with vertex values u0..u3, the integral of u**3 is
    V / 20 * h3(u0, u1, u2, u3), where h3 is the sum of all degree-3
    monomials. Here u0 = 0 at the centroid. Signed tetrahedron volumes make
    the sum exact for the mesh.
    """
    meshed = BRepBuilderAPI_Copy(shape, True, False).Shape()  # leave the caller's shape unmeshed
    # Absolute deflection, single-threaded: the same input always gives the same mesh.
    BRepMesh_IncrementalMesh(meshed, deflection, False, MESH_ANGLE, False)

    triangles = []
    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(meshed, TopAbs_FACE, faces)
    for i in range(1, faces.Extent() + 1):
        face = TopoDS.Face_s(faces.FindKey(i))
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            raise ValueError("could not triangulate a face for the third moments")
        trsf = location.Transformation()
        nodes = np.array(
            [[p.X(), p.Y(), p.Z()] for p in (mesh.Node(n).Transformed(trsf) for n in range(1, mesh.NbNodes() + 1))]
        )
        index = np.array([mesh.Triangle(t).Get() for t in range(1, mesh.NbTriangles() + 1)]) - 1
        if face.Orientation() == TopAbs_REVERSED:
            index = index[:, [0, 2, 1]]
        triangles.append(nodes[index])
    centred = np.concatenate(triangles) - centroid  # (n triangles, 3 vertices, xyz)
    # Volumes before projecting: if `axes` is left-handed, projecting first
    # would flip the sign of every determinant.
    volumes = np.linalg.det(centred) / 6  # signed volume of (centroid, a, b, c)
    tris = centred @ axes  # vertex coordinates along each principal axis
    mesh_volume = volumes.sum()
    true_volume = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, true_volume)
    if not np.isclose(mesh_volume, true_volume.Mass(), rtol=1e-2):
        raise ValueError("triangulation does not enclose the solid's volume")

    a, b, c = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    h3 = (
        a**3 + b**3 + c**3
        + a**2 * (b + c) + b**2 * (a + c) + c**2 * (a + b)
        + a * b * c
    )  # fmt: skip
    return (volumes[:, None] / 20 * h3).sum(axis=0)


def _oriented_box(shape: TopoDS_Shape, centroid: np.ndarray, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Box extents along the principal axes, and the centroid relative to the box centre."""
    # gp_Trsf only holds proper rotations, so flip the third axis if the
    # oriented frame is left-handed and flip that offset back afterwards.
    rotation = axes.copy()
    flip = np.linalg.det(rotation) < 0
    if flip:
        rotation[:, 2] *= -1

    # Map part coordinates to principal coordinates: p' = R^T (p - c).
    to_frame = np.eye(4)[:3]
    to_frame[:, :3] = rotation.T
    to_frame[:, 3] = -rotation.T @ centroid
    trsf = gp_Trsf()
    trsf.SetValues(*(float(v) for v in to_frame.ravel()))

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.Moved(TopLoc_Location(trsf)), box, False, False)
    lo, hi = np.array(box.Get()[:3]), np.array(box.Get()[3:])
    offset = -(lo + hi) / 2  # the centroid sits at the frame origin
    if flip:
        offset[2] *= -1
    return hi - lo, offset


def _count(shape: TopoDS_Shape, kind) -> int:
    found = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, found)
    return found.Extent()


def unique_radii(radii: tuple[float, ...]) -> list[float]:
    """Distinct radii, ascending. A cylinder written as two half faces by
    one kernel and as one face by another gives the same list."""
    out: list[float] = []
    for r in sorted(radii):
        if not out or not np.isclose(r, out[-1], rtol=REL_TOL, atol=ABS_TOL):
            out.append(r)
    return out


def _cylinder_radii(shape: TopoDS_Shape) -> tuple[float, ...]:
    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)
    radii = []
    for i in range(1, faces.Extent() + 1):
        surface = BRepAdaptor_Surface(TopoDS.Face_s(faces.FindKey(i)))
        if surface.GetType() == GeomAbs_Cylinder:
            radii.append(surface.Cylinder().Radius())
    return tuple(sorted(radii))
