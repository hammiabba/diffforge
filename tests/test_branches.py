"""Branches (Phase 2): refs/heads/<name>, HEAD as a symbolic ref, log per branch, merge base."""

from datetime import datetime, timedelta, timezone

import pytest
from fixtures.make_parts import FILES

from diffforge.store import Repo


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())


def _ref(repo: Repo, name: str) -> str:
    return (repo.root / "refs" / "heads" / name).read_text().strip()


def test_new_repo_is_on_main_with_no_commits(repo):
    assert repo.current_branch() == "main"
    assert (repo.root / "HEAD").read_text() == "ref: refs/heads/main\n"
    assert repo.head() is None
    assert repo.log() == []


def test_commit_advances_the_current_branch(repo):
    first = repo.commit(FILES["cylinder"], "one")
    assert _ref(repo, "main") == first.id == repo.head()
    second = repo.commit(FILES["l_bracket"], "two")
    assert second.parents == (first.id,)
    assert _ref(repo, "main") == second.id
    # HEAD stays symbolic: it names the branch, not the commit.
    assert (repo.root / "HEAD").read_text() == "ref: refs/heads/main\n"


def test_ref_writes_leave_no_temp_files(repo):
    repo.commit(FILES["cylinder"], "one")
    repo.commit(FILES["cylinder"], "two")
    assert sorted(p.name for p in (repo.root / "refs" / "heads").iterdir()) == ["main"]
