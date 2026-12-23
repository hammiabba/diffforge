"""Three-way merge (Phase 3, part A): fixtures, the merge engine, history cases."""

from datetime import datetime, timedelta, timezone

import pytest
from fixtures.make_merge_cases import FILES, VARIANTS

from diffforge.diff import diff
from diffforge.match import leaves
from diffforge.store import Repo

# The record each fixture change gives in a diff from the base: (kind, part name).
EXPECTED_RECORD = {
    "bracket_moved": ("moved", "bracket"),
    "bracket_moved_other": ("moved", "bracket"),
    "bracket_reshaped": ("geometry_changed", "bracket"),
    "plate_renamed": ("renamed", "deck"),
    "pin_longer": ("geometry_changed", "pin"),
    "pin_aluminium": ("material_changed", "pin"),
    "washer_removed": ("removed", "washer"),
    "washer_moved": ("moved", "washer"),
    "bolt_added": ("added", "bolt_3"),
}


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())


def _named(repo, a: str, b: str) -> list[tuple[str, str]]:
    """(kind, part name) per record of diff(a, b): the name before for removed, after otherwise."""
    names_a = {leaf.instance_id: leaf.name for leaf in leaves(repo, a)}
    names_b = {leaf.instance_id: leaf.name for leaf in leaves(repo, b)}
    out = []
    for r in diff(repo, a, b):
        out.append((r.kind, names_a[r.before_ref] if r.kind == "removed" else names_b[r.after_ref]))
    return sorted(out)


# --- fixtures -----------------------------------------------------------------


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_each_variant_differs_from_the_base_by_exactly_its_changes(repo, variant):
    base = repo.commit(FILES["base"], "base").id
    other = repo.commit(FILES[variant], variant).id
    assert _named(repo, base, other) == sorted(EXPECTED_RECORD[c] for c in VARIANTS[variant])
