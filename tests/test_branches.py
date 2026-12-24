"""Branches (Phase 2): refs/heads/<name>, HEAD as a symbolic ref, log per branch, merge base, merge commits."""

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


# --- branch, branches, switch -----------------------------------------------


def test_branch_points_at_the_current_tip_without_switching(repo):
    tip = repo.commit(FILES["cylinder"], "one")
    assert repo.branch("variant") == tip.id
    assert repo.branches() == ["main", "variant"]
    assert _ref(repo, "variant") == tip.id
    assert repo.current_branch() == "main"


def test_branch_at_an_earlier_commit(repo):
    first = repo.commit(FILES["cylinder"], "one")
    repo.commit(FILES["l_bracket"], "two")
    assert repo.branch("old", at=first.id[:8]) == first.id
    assert _ref(repo, "old") == first.id


def test_switch_then_commit_advances_only_that_branch(repo):
    base = repo.commit(FILES["cylinder"], "base")
    repo.branch("variant")
    repo.switch("variant")
    assert repo.current_branch() == "variant"
    assert repo.head() == base.id

    on_variant = repo.commit(FILES["l_bracket"], "on variant")
    assert on_variant.parents == (base.id,)
    assert _ref(repo, "variant") == on_variant.id
    assert _ref(repo, "main") == base.id

    repo.switch("main")
    on_main = repo.commit(FILES["l_bracket_mirror"], "on main")
    assert on_main.parents == (base.id,)
    assert _ref(repo, "main") == on_main.id
    assert _ref(repo, "variant") == on_variant.id


def test_current_branch_survives_reopening(repo, tmp_path):
    repo.commit(FILES["cylinder"], "one")
    repo.branch("variant")
    repo.switch("variant")
    assert Repo(tmp_path).current_branch() == "variant"


def test_branch_refuses_an_existing_name(repo):
    repo.commit(FILES["cylinder"], "one")
    repo.branch("variant")
    with pytest.raises(FileExistsError):
        repo.branch("variant")
    with pytest.raises(FileExistsError):
        repo.branch("main")


def test_branch_needs_a_commit(repo):
    with pytest.raises(ValueError, match="no commits"):
        repo.branch("variant")
    assert repo.branches() == []


def test_switch_to_a_missing_branch_fails_and_keeps_head(repo):
    repo.commit(FILES["cylinder"], "one")
    with pytest.raises(KeyError):
        repo.switch("nope")
    assert repo.current_branch() == "main"


@pytest.mark.parametrize("bad", ["", ".hidden", "a/b", "../x", "-x", "a b", "x\n"])
def test_branch_names_must_be_plain_file_names(repo, bad):
    repo.commit(FILES["cylinder"], "one")
    with pytest.raises(ValueError, match="branch name"):
        repo.branch(bad)
    with pytest.raises(ValueError, match="branch name"):
        repo.switch(bad)


def test_branch_names_may_contain_dots_and_dashes(repo):
    tip = repo.commit(FILES["cylinder"], "one")
    repo.branch("v1.2-thicker_bracket")
    assert _ref(repo, "v1.2-thicker_bracket") == tip.id


# --- resolve and log per branch ---------------------------------------------


def _fork(repo):
    """main: base - m1 - m2, variant: base - v1. Returns the commits by name."""
    commits = {"base": repo.commit(FILES["cylinder"], "base")}
    repo.branch("variant")
    commits["m1"] = repo.commit(FILES["l_bracket"], "m1")
    commits["m2"] = repo.commit(FILES["l_bracket_mirror"], "m2")
    repo.switch("variant")
    commits["v1"] = repo.commit(FILES["l_bracket_rot45"], "v1")
    repo.switch("main")
    return commits


def test_resolve_accepts_branch_names(repo):
    c = _fork(repo)
    assert repo.resolve("main") == c["m2"].id
    assert repo.resolve("variant") == c["v1"].id
    assert repo.resolve(c["m1"].id[:8]) == c["m1"].id


def test_a_branch_name_wins_over_a_commit_prefix(repo):
    c = _fork(repo)
    prefix = c["m1"].id[:6]
    repo.branch(prefix, at=c["base"].id)
    assert repo.resolve(prefix) == c["base"].id


def test_resolve_rejects_unknown_branch_names(repo):
    _fork(repo)
    with pytest.raises(ValueError, match="not a branch or commit id"):
        repo.resolve("nope")


def test_log_per_branch(repo):
    c = _fork(repo)
    messages = lambda commits: [x.message for x in commits]  # noqa: E731
    assert messages(repo.log()) == ["m2", "m1", "base"]
    assert messages(repo.log("main")) == ["m2", "m1", "base"]
    assert messages(repo.log("variant")) == ["v1", "base"]
    assert messages(repo.log(c["m1"].id[:8])) == ["m1", "base"]
    repo.switch("variant")
    assert messages(repo.log()) == ["v1", "base"]


def test_history_lists_every_branch_children_first(repo):
    c = _fork(repo)
    merged = repo.commit_merge(c["v1"].tree, "variant", "merge")
    history = [x.message for x in repo.history()]
    assert sorted(history) == ["base", "m1", "m2", "merge", "v1"]
    position = {message: i for i, message in enumerate(history)}
    for commit in repo.history():
        for parent in commit.parents:
            assert position[commit.message] < position[repo.read_commit(parent).message]
    assert history[0] == merged.message


def test_history_orders_by_parents_not_by_clock(tmp_path):
    # Every commit at the same instant: only the parent links can order them.
    clock = lambda: datetime(2026, 12, 24, tzinfo=timezone.utc)  # noqa: E731
    repo = Repo.init(tmp_path, author="Test <test@example.com>", clock=clock)
    ids = [repo.commit(FILES["cylinder"], str(i)).id for i in range(4)]
    assert [x.id for x in repo.history()] == ids[::-1]


def test_history_of_a_new_repo_is_empty(repo):
    assert repo.history() == []


# --- merge base -------------------------------------------------------------


def test_merge_base_of_a_fork_is_the_fork_point(repo):
    c = _fork(repo)
    assert repo.merge_base("main", "variant") == c["base"].id
    assert repo.merge_base("variant", "main") == c["base"].id
    assert repo.merge_base(c["m1"].id, "variant") == c["base"].id


def test_merge_base_on_a_linear_history_is_the_older_commit(repo):
    c = _fork(repo)
    assert repo.merge_base(c["m1"].id, c["m2"].id) == c["m1"].id
    assert repo.merge_base(c["m2"].id, c["base"].id) == c["base"].id
    assert repo.merge_base("main", "main") == c["m2"].id


def test_merge_base_follows_second_parents(repo):
    # Merge commits come in Phase 3; write one directly to check the walk.
    c = _fork(repo)
    merged = repo._write_commit(c["m2"].tree, [c["m2"].id, c["v1"].id], "merge variant")
    repo.switch("variant")
    v2 = repo.commit(FILES["cylinder"], "v2")
    # variant's v1 is reachable from the merge through its second parent.
    assert repo.merge_base(merged.id, v2.id) == c["v1"].id


def test_merge_base_refuses_to_pick_between_criss_cross_bases(repo):
    c = _fork(repo)
    # Each branch merges the other's tip: m2 and v1 are both nearest.
    x = repo._write_commit(c["m2"].tree, [c["m2"].id, c["v1"].id], "merge into main")
    y = repo._write_commit(c["v1"].tree, [c["v1"].id, c["m2"].id], "merge into variant")
    with pytest.raises(ValueError, match="several merge bases"):
        repo.merge_base(x.id, y.id)


def test_merge_base_of_unrelated_histories_is_none(repo):
    a = repo.commit(FILES["cylinder"], "a")
    lone = repo._write_commit(a.tree, [], "second root")
    assert repo.merge_base(a.id, lone.id) is None


# --- merge commits ------------------------------------------------------------


def test_merge_commit_has_the_current_tip_as_first_parent(repo):
    c = _fork(repo)
    merged = repo.commit_merge(c["v1"].tree, "variant", "Merge variant into main")
    assert merged.parents == (c["m2"].id, c["v1"].id)
    assert _ref(repo, "main") == merged.id
    assert _ref(repo, "variant") == c["v1"].id
    # log follows first parents: the merge, then main's own history.
    assert [x.message for x in repo.log()] == ["Merge variant into main", "m2", "m1", "base"]
    assert repo.merge_base("main", "variant") == c["v1"].id


def test_merge_commit_needs_a_stored_tree_and_a_known_commit(repo):
    c = _fork(repo)
    with pytest.raises(KeyError, match="no tree"):
        repo.commit_merge("0" * 64, "variant", "bad tree")
    with pytest.raises(ValueError, match="not a branch or commit id"):
        repo.commit_merge(c["v1"].tree, "nope", "bad parent")
    assert _ref(repo, "main") == c["m2"].id


def test_fast_forward_moves_the_branch_to_a_descendant(repo):
    c = _fork(repo)
    repo.branch("behind", at=c["base"].id)
    repo.switch("behind")
    assert repo.fast_forward("main") == c["m2"].id
    assert _ref(repo, "behind") == c["m2"].id
    assert _ref(repo, "main") == c["m2"].id


def test_fast_forward_refuses_a_commit_that_is_not_a_descendant(repo):
    c = _fork(repo)
    with pytest.raises(ValueError, match="cannot fast-forward"):
        repo.fast_forward("variant")  # diverged
    with pytest.raises(ValueError, match="cannot fast-forward"):
        repo.fast_forward(c["m1"].id)  # behind
    assert _ref(repo, "main") == c["m2"].id
