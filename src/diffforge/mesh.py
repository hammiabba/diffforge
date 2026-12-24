"""Triangle meshes of stored parts, for the viewer.

A part is meshed in its canonical (principal-axis) frame: origin at the
centroid, axes the oriented principal axes, as AssemblyNode.frame
describes. That frame is the same for every instance of a PartRecord,
while the stored B-rep is in the coordinates of whichever export wrote
it first, so an instance's mesh is placed by its pose (world transform x
node frame) and nothing else.

The mesh settings are fixed, as for the descriptor mesh: the linear
deflection is a fraction of the part's RMS radius, so a part meshes the
same wherever it sits and however it was drawn, and a washer gets as
fine a mesh, relative to its size, as a housing. Single-threaded, so the
same B-rep always gives the same mesh.

Meshes are cached on disk under .diffforge/cache/, outside objects/: the
cache is derived data, not part of content addressing, and can be
deleted at any time.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BRepLib import BRepLib_ToolTriangulatedShape
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape

from diffforge.descriptors import MESH_ANGLE, canonical_frame, principal_frame, rms_radius
from diffforge.store import Repo

# Linear deflection as a fraction of the RMS radius. Ten times coarser
# than the descriptor mesh, which needs exact third moments; on screen the
# angular deflection (MESH_ANGLE) decides how round a hole looks.
VIEW_MESH_DEFLECTION = 1e-2
# Cache folder under .diffforge/. Change the version whenever the mesh
# settings or the JSON format change, so old meshes are not served.
MESH_CACHE = "cache/mesh-v1"


@dataclass(frozen=True)
class Mesh:
    """Triangles in the part's canonical frame, mm. Each face has its own vertices, so edges stay sharp."""

    vertices: np.ndarray  # (n, 3)
    normals: np.ndarray  # (n, 3) unit, pointing out of the solid
    triangles: np.ndarray  # (m, 3) vertex indices, counter-clockwise seen from outside


def tessellate(shape: TopoDS_Shape) -> Mesh:
    """Mesh a part's B-rep (in its definition coordinates) and express it in its canonical frame."""
    frame = principal_frame(shape)
    to_canonical = np.linalg.inv(canonical_frame(frame))
    rotation, translation = to_canonical[:3, :3], to_canonical[:3, 3]
    deflection = VIEW_MESH_DEFLECTION * rms_radius(frame.eigenvalues, frame.volume)

    meshed = BRepBuilderAPI_Copy(shape, True, False).Shape()  # leave the caller's shape unmeshed
    BRepMesh_IncrementalMesh(meshed, deflection, False, MESH_ANGLE, False)

    vertices, normals, triangles = [], [], []
    count = 0
    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(meshed, TopAbs_FACE, faces)
    for i in range(1, faces.Extent() + 1):
        face = TopoDS.Face_s(faces.FindKey(i))
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is None:
            raise ValueError("could not triangulate a face for the viewer mesh")
        BRepLib_ToolTriangulatedShape.ComputeNormals_s(face, mesh)
        trsf = location.Transformation()
        points, face_normals = [], []
        for n in range(1, mesh.NbNodes() + 1):
            p = mesh.Node(n).Transformed(trsf)
            d = mesh.Normal(n).Transformed(trsf)
            points.append((p.X(), p.Y(), p.Z()))
            face_normals.append((d.X(), d.Y(), d.Z()))
        index = np.array([mesh.Triangle(t).Get() for t in range(1, mesh.NbTriangles() + 1)]) - 1
        face_normals = np.array(face_normals)
        # The triangulation follows the surface's own orientation; a
        # reversed face points the other way in the solid.
        if face.Orientation() == TopAbs_REVERSED:
            index = index[:, [0, 2, 1]]
            face_normals = -face_normals
        vertices.append(np.array(points))
        normals.append(face_normals)
        triangles.append(index + count)
        count += len(points)

    vertices = np.concatenate(vertices) @ rotation.T + translation
    normals = np.concatenate(normals) @ rotation.T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return Mesh(vertices, normals, np.concatenate(triangles))


def mesh_json(part_ref: str, mesh: Mesh) -> bytes:
    """The mesh as JSON with flat arrays, ready for typed arrays in a browser.

    Vertices are rounded to 0.1 micrometre and normals to 1e-5, which
    nothing on screen can show, to roughly halve the size.
    """
    data = {
        "part_ref": part_ref,
        "frame": "canonical",
        "vertices": np.round(mesh.vertices, 4).ravel().tolist(),
        "normals": np.round(mesh.normals, 5).ravel().tolist(),
        "indices": mesh.triangles.ravel().tolist(),
    }
    return json.dumps(data, separators=(",", ":")).encode()


def cached_mesh(repo: Repo, part_ref: str) -> bytes:
    """mesh_json for a stored part, from the cache or tessellated and cached.

    The caller checks that part_ref names a stored PartRecord.
    """
    path = repo.root / MESH_CACHE / f"{part_ref}.json"
    if path.exists():
        return path.read_bytes()
    data = mesh_json(part_ref, tessellate(repo.read_shape(repo.read_part(part_ref).source_ref)))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file and rename, so a reader never sees half a mesh.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return data
