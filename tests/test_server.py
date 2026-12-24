"""The viewer backend: a read-only JSON API over the demo repository."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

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
