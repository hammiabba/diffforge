"""Viewer meshes: stored parts tessellated in their canonical frame."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fixtures.make_parts import FILES

from diffforge.descriptors import principal_frame, rms_radius
from diffforge.ingest import load_assembly
from diffforge.mesh import VIEW_MESH_DEFLECTION, tessellate
from diffforge.store import Repo

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    """Every PartRecord of the demo pair, with its stored shape."""
    repo = Repo.init(
        tmp_path_factory.mktemp("mesh"),
        author="Test <test@example.com>",
        clock=lambda: datetime(2026, 12, 24, tzinfo=timezone.utc),
    )
    repo.commit(FIXTURES / "demo_a.step", "a")
    repo.commit(FIXTURES / "demo_b.step", "b")
    return [(part, repo.read_shape(part.source_ref)) for part in repo.parts()]


def _shape(path: Path):
    (leaf,) = load_assembly(path).leaves()
    return leaf.shape


def test_mesh_box_is_the_oriented_box(parts):
    # In the canonical frame the mesh's axis-aligned box is the part's
    # OBB, and its centre sits at minus the stored centroid offset. Mesh
    # vertices lie on the surface, so a curved extreme can fall short of
    # the true box by up to the linear deflection.
    for part, shape in parts:
        d = part.descriptors
        frame = principal_frame(shape)
        tol = VIEW_MESH_DEFLECTION * rms_radius(frame.eigenvalues, frame.volume)
        mesh = tessellate(shape)
        lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
        assert np.allclose(hi - lo, d.obb_dims, atol=tol), part.fingerprint_id
        assert np.allclose((lo + hi) / 2, -np.array(d.centroid), atol=tol), part.fingerprint_id


def test_mesh_is_closed_and_faces_outward(parts):
    # Triangles wound counter-clockwise from outside enclose the solid's
    # volume with a positive sign; normals are unit and point out.
    for part, shape in parts:
        mesh = tessellate(shape)
        tris = mesh.vertices[mesh.triangles]
        assert np.linalg.det(tris).sum() / 6 == pytest.approx(part.descriptors.volume, rel=1e-2)
        assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1)
        faces = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        # Each triangle's face normal agrees with its vertex normals.
        assert np.all(np.einsum("ij,ikj->ik", faces, mesh.normals[mesh.triangles]) > -1e-9)


def test_vertex_count_is_stable(parts):
    for _, shape in parts:
        first, again = tessellate(shape), tessellate(shape)
        assert len(first.vertices) == len(again.vertices) > 0
        assert np.array_equal(first.triangles, again.triangles)
        assert np.array_equal(first.vertices, again.vertices)


def test_a_part_drawn_rotated_gives_the_same_mesh():
    # The same L bracket drawn 45 degrees turned: in the canonical frame
    # both drawings give the same vertices, so either export's B-rep
    # renders right. Float noise can split a flat quad along the other
    # diagonal, so triangles are compared by count and enclosed volume.
    straight = tessellate(_shape(FILES["l_bracket"]))
    turned = tessellate(_shape(FILES["l_bracket_rot45"]))
    assert len(straight.vertices) == len(turned.vertices)
    assert len(straight.triangles) == len(turned.triangles)
    volume = lambda m: np.linalg.det(m.vertices[m.triangles]).sum() / 6  # noqa: E731
    assert volume(straight) == pytest.approx(volume(turned), rel=1e-9)
    assert np.allclose(straight.vertices, turned.vertices, atol=1e-6)
    assert np.allclose(straight.normals, turned.normals, atol=1e-6)
