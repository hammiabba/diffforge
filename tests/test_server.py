"""The viewer backend: a read-only JSON API over the demo repository."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from diffforge.descriptors import principal_frame, rms_radius
from diffforge.diff import diff
from diffforge.match import leaves
from diffforge.mesh import MESH_CACHE, VIEW_MESH_DEFLECTION
from diffforge.report import render
from diffforge.server import create_app, resolve
from diffforge.store import Repo
from diffforge.view import instance_changes

FIXTURES = Path(__file__).parent / "fixtures"


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """The demo pair on main (a, then b), and a branch "variant" left at a."""
    path = tmp_path_factory.mktemp("demo")
    repo = Repo.init(path, author="Test <test@example.com>", clock=FixedClock())
    a = repo.commit(FIXTURES / "demo_a.step", "a").id
    repo.branch("variant")
    b = repo.commit(FIXTURES / "demo_b.step", "b").id
    return {"path": path, "repo": repo, "a": a, "b": b}


@pytest.fixture(scope="module")
def client(demo):
    return TestClient(create_app(demo["path"]))


def test_branches_lists_each_tip_and_the_current_branch(client, demo):
    response = client.get("/api/branches")
    assert response.status_code == 200
    assert response.json() == {
        "current": "main",
        "branches": [{"name": "main", "commit": demo["b"]}, {"name": "variant", "commit": demo["a"]}],
    }


def test_every_route_only_reads(client):
    # No route may change the repository, so none accepts a writing method.
    methods = {m for route in client.app.routes for m in getattr(route, "methods", ())}
    assert methods <= {"GET", "HEAD"}
    assert client.post("/api/branches").status_code == 405


def test_resolve_takes_branch_names_and_prefixes(demo):
    repo = demo["repo"]
    assert resolve(repo, "variant") == demo["a"]
    assert resolve(repo, demo["b"][:10]) == demo["b"]


@pytest.mark.parametrize("rev", ["nope", "ffffffffffff", "../HEAD"])
def test_resolve_gives_404_for_a_revision_that_names_nothing(demo, rev):
    with pytest.raises(HTTPException) as caught:
        resolve(demo["repo"], rev)
    assert caught.value.status_code == 404


def test_resolve_gives_400_for_an_ambiguous_prefix(tmp_path):
    repo = Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())
    tree = repo.commit(FIXTURES / "demo_a.step", "a").tree
    # 17 commit ids cannot all start with different hex digits.
    ids = [repo._write_commit(tree, [], str(i)).id for i in range(16)] + [repo.head()]
    first = next(c[0] for c in ids if sum(other[0] == c[0] for other in ids) > 1)
    with pytest.raises(HTTPException) as caught:
        resolve(repo, first)
    assert caught.value.status_code == 400


def test_log_lists_every_branch_with_parents(client, demo):
    response = client.get("/api/log")
    assert response.status_code == 200
    commits = response.json()["commits"]
    assert [(c["id"], c["parents"], c["branches"]) for c in commits] == [
        (demo["b"], [demo["a"]], ["main"]),
        (demo["a"], [], ["variant"]),
    ]
    assert set(commits[0]) == {"id", "tree", "parents", "author", "timestamp", "message", "branches"}
    assert (commits[0]["message"], commits[0]["author"]) == ("b", "Test <test@example.com>")


@pytest.mark.parametrize("rev", ["main", "b-prefix", "b-full"])
def test_commit_accepts_branch_names_and_prefixes(client, demo, rev):
    rev = {"main": "main", "b-prefix": demo["b"][:8], "b-full": demo["b"]}[rev]
    response = client.get(f"/api/commits/{rev}")
    assert response.status_code == 200
    assert response.json()["id"] == demo["b"]


def test_commit_lists_its_instances_with_world_poses(client, demo):
    body = client.get(f"/api/commits/{demo['a']}").json()
    assert body["tree"] == demo["repo"].read_commit(demo["a"]).tree
    instances = body["instances"]
    assert [i["id"] for i in instances] == list(range(len(instances)))
    assert set(instances[0]) == {"id", "name", "parent", "part_ref", "material", "pose"}
    # A part's pose is the world pose of its canonical frame, as the matcher sees it.
    by_id = {i["id"]: i for i in instances}
    parts = leaves(demo["repo"], demo["a"])
    assert parts and all(by_id[leaf.instance_id]["part_ref"] == leaf.part_ref for leaf in parts)
    for leaf in parts:
        assert np.allclose(by_id[leaf.instance_id]["pose"], leaf.pose)
    roots = [i for i in instances if i["parent"] is None]
    assert roots and all(i["part_ref"] is None for i in roots)


@pytest.mark.parametrize("path", ["/api/commits/nope", "/api/commits/ffffffffffff"])
def test_an_unknown_commit_is_404(client, path):
    response = client.get(path)
    assert response.status_code == 404
    assert "detail" in response.json()


def test_diff_gives_records_and_every_instance_with_its_kind(client, demo):
    response = client.get("/api/diff", params={"a": "variant", "b": "main"})
    assert response.status_code == 200
    body = response.json()
    assert (body["a"], body["b"]) == (demo["a"], demo["b"])
    repo = demo["repo"]
    records = diff(repo, demo["a"], demo["b"])
    assert [(r["kind"], r["before_ref"], r["after_ref"]) for r in body["records"]] == [
        (r.kind, r.before_ref, r.after_ref) for r in records
    ]
    assert all(set(r) == {"kind", "before_ref", "after_ref", "detail"} for r in body["records"])
    for side, commit in (("before", demo["a"]), ("after", demo["b"])):
        nodes = repo.read_tree(repo.read_commit(commit).tree).nodes
        assert [i["id"] for i in body[side]] == [n.instance_id for n in nodes]
        assert all(set(i) == {"id", "name", "parent", "part_ref", "material", "pose", "kind", "changes"} for i in body[side])


def test_diff_kinds_match_the_diff_records(client, demo):
    body = client.get("/api/diff", params={"a": demo["a"][:8], "b": demo["b"][:8]}).json()
    repo = demo["repo"]
    records = diff(repo, demo["a"], demo["b"])
    trees = [repo.read_tree(repo.read_commit(c).tree) for c in (demo["a"], demo["b"])]
    expected = instance_changes(records, *trees)
    for side, found in zip(("before", "after"), expected):
        assert {i["id"]: set(i["changes"]) for i in body[side] if i["changes"]} == found
    # Every record shows on the instances it names.
    before = {i["id"]: i for i in body["before"]}
    after = {i["id"]: i for i in body["after"]}
    for r in records:
        if r.before_ref is not None:
            assert r.kind in before[r.before_ref]["changes"]
        if r.after_ref is not None:
            assert r.kind in after[r.after_ref]["changes"]
    # The demo's ground truth, by color.
    kinds = lambda side: {i["name"]: i["kind"] for i in body[side] if i["part_ref"]}  # noqa: E731
    assert kinds("before") == {"mount_plate": "geometry_changed", "bolt": "moved", "base": "renamed", "washer": "removed"}
    assert kinds("after") == {"plate": "geometry_changed", "bolt_m5": "moved", "base_block": "renamed", "nut": "added"}


def test_diff_of_a_commit_with_itself_is_all_unchanged(client):
    body = client.get("/api/diff", params={"a": "main", "b": "main"}).json()
    assert body["records"] == []
    assert {i["kind"] for i in body["before"] + body["after"]} == {"unchanged"}


@pytest.mark.parametrize("params", [{"a": "nope", "b": "main"}, {"a": "main", "b": "ffffffffffff"}])
def test_diff_of_an_unknown_commit_is_404(client, params):
    assert client.get("/api/diff", params=params).status_code == 404


def test_diff_needs_both_commits(client):
    assert client.get("/api/diff", params={"a": "main"}).status_code == 422


def _demo_repo(path: Path) -> Repo:
    """A fresh copy of the demo pair, for tests that need an empty mesh cache."""
    repo = Repo.init(path, author="Test <test@example.com>", clock=FixedClock())
    repo.commit(FIXTURES / "demo_a.step", "a")
    repo.commit(FIXTURES / "demo_b.step", "b")
    return repo


def test_mesh_has_flat_vertices_normals_and_indices(client, demo):
    for part in demo["repo"].parts():
        response = client.get(f"/api/parts/{part.fingerprint_id}/mesh")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        body = response.json()
        assert set(body) == {"part_ref", "frame", "vertices", "normals", "indices"}
        assert (body["part_ref"], body["frame"]) == (part.fingerprint_id, "canonical")
        n = len(body["vertices"]) // 3
        assert len(body["vertices"]) == len(body["normals"]) == 3 * n > 0
        assert len(body["indices"]) % 3 == 0 and 0 <= min(body["indices"]) and max(body["indices"]) < n


def test_mesh_box_matches_the_parts_oriented_box(client, demo):
    repo = demo["repo"]
    for part in repo.parts():
        vertices = np.array(client.get(f"/api/parts/{part.fingerprint_id}/mesh").json()["vertices"]).reshape(-1, 3)
        frame = principal_frame(repo.read_shape(part.source_ref))
        tol = VIEW_MESH_DEFLECTION * rms_radius(frame.eigenvalues, frame.volume)
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        assert np.allclose(hi - lo, part.descriptors.obb_dims, atol=tol)
        assert np.allclose((lo + hi) / 2, -np.array(part.descriptors.centroid), atol=tol)


def test_mesh_is_cached_outside_the_object_store_and_stable(tmp_path):
    repo = _demo_repo(tmp_path)
    objects = sorted(repo.objects.iterdir())
    client = TestClient(create_app(tmp_path))
    part = repo.parts()[0].fingerprint_id
    first = client.get(f"/api/parts/{part}/mesh").content
    cached = repo.root / MESH_CACHE / f"{part}.json"
    assert cached.read_bytes() == first
    assert client.get(f"/api/parts/{part}/mesh").content == first
    # A second repository meshes the same part to the same vertex count.
    other = _demo_repo(tmp_path / "other")
    again = TestClient(create_app(tmp_path / "other")).get(f"/api/parts/{part}/mesh").json()
    assert len(again["vertices"]) == len(client.get(f"/api/parts/{part}/mesh").json()["vertices"])
    assert sorted(repo.objects.iterdir()) == objects
    assert other.parts()[0].fingerprint_id == part


@pytest.mark.parametrize("kind", ["unknown", "not-hex", "commit", "upper"])
def test_an_unknown_part_is_404(client, demo, kind):
    ref = {
        "unknown": "0" * 64,
        "not-hex": "..%2F..%2FHEAD",
        "commit": demo["a"],
        "upper": demo["repo"].parts()[0].fingerprint_id.upper(),
    }[kind]
    assert client.get(f"/api/parts/{ref}/mesh").status_code == 404


def _snapshot(repo: Repo) -> dict[str, bytes]:
    """Every file under .diffforge except the mesh cache, by path."""
    cache = repo.root / "cache"
    return {
        str(p.relative_to(repo.root)): p.read_bytes()
        for p in repo.root.rglob("*")
        if p.is_file() and cache not in p.parents
    }


def test_serving_every_route_changes_nothing_in_the_repository(tmp_path):
    repo = _demo_repo(tmp_path)
    before = _snapshot(repo)
    client = TestClient(create_app(tmp_path))
    for path in ["/api/branches", "/api/log", "/api/commits/main", "/api/diff?a=main&b=main"]:
        assert client.get(path).status_code == 200
    for part in repo.parts():
        assert client.get(f"/api/parts/{part.fingerprint_id}/mesh").status_code == 200
    assert _snapshot(repo) == before


def test_diff_carries_the_text_changelog_with_the_instances_each_line_touches(client, demo):
    body = client.get("/api/diff", params={"a": demo["a"], "b": demo["b"]}).json()
    repo = demo["repo"]
    log = body["changelog"]
    lines = [log["summary"]]
    for section in log["sections"]:
        lines += ["", section["heading"], *(f"  {line['text']}" for line in section["lines"])]
    text = render(diff(repo, demo["a"], demo["b"]), leaves(repo, demo["a"]), leaves(repo, demo["b"]))
    assert "\n".join(lines) + "\n" == text

    names_before = {i["id"]: i["name"] for i in body["before"]}
    names_after = {i["id"]: i["name"] for i in body["after"]}
    touched = {
        line["text"]: ({names_before[i] for i in line["before"]}, {names_after[i] for i in line["after"]})
        for section in log["sections"]
        for line in section["lines"]
    }
    # The run_demo.py ground truth: the washer is swapped for a nut, the bolt moves.
    assert touched["washer: removed"] == ({"washer"}, set())
    assert touched["nut: added"] == (set(), {"nut"})
    assert touched["bolt_m5: moved 5.0 mm +X"] == ({"bolt"}, {"bolt_m5"})


def test_serve_returns_the_built_viewer_at_the_root(demo, tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>DiffForge</title>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    client = TestClient(create_app(demo["path"], web_dist=dist))
    page = client.get("/")
    assert (page.status_code, page.text) == (200, "<!doctype html><title>DiffForge</title>")
    assert page.headers["content-type"].startswith("text/html")
    assert client.get("/assets/app.js").text == "console.log(1)"
    # The API is still served next to it.
    assert client.get("/api/branches").json()["current"] == "main"
    assert client.get("/api/nope").status_code == 404


def test_without_a_built_viewer_only_the_api_is_served(demo, tmp_path):
    client = TestClient(create_app(demo["path"], web_dist=tmp_path / "missing"))
    assert client.get("/").status_code == 404
    assert client.get("/api/branches").status_code == 200
