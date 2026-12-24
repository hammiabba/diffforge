"""The viewer backend: a read-only JSON API over the demo repository."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from diffforge.match import leaves
from diffforge.server import create_app, resolve
from diffforge.store import Repo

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
