"""Semantic diff (spec step 5, part B): one ChangeRecord per changed attribute."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fixtures.make_drive_plate import INCH_FILE, MM_FILE
from fixtures.make_diff_cases import BLOCK_MOVE, BRACKET_TURN_DEG
from fixtures.make_diff_cases import FILES as DIFF
from fixtures.make_match_cases import FILES as CASES

from diffforge.diff import diff
from diffforge.store import Repo


class FixedClock:
    def __init__(self):
        self.now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def repo(tmp_path) -> Repo:
    return Repo.init(tmp_path, author="Test <test@example.com>", clock=FixedClock())


def _diff(repo, before_path, after_path):
    a = repo.commit(before_path, "before")
    b = repo.commit(after_path, "after")
    return diff(repo, a.id, b.id)


def _kinds(records):
    return sorted((r.kind, r.detail.get("name")) for r in records if r.kind in ("added", "removed"))


def test_commit_against_itself_has_no_changes(repo):
    commit = repo.commit(CASES["base"], "base")
    assert diff(repo, commit.id, commit.id) == []


def test_mm_against_inch_export_has_no_changes(repo):
    assert _diff(repo, MM_FILE, INCH_FILE) == []


def test_deleted_and_unrelated_added_part(repo):
    records = _diff(repo, CASES["base"], CASES["part_replaced"])
    assert _kinds(records) == [("added", "clamp_block"), ("removed", "spacer")]
    assert [r.kind for r in records if r.kind not in ("added", "removed")] == []


# --- moved ----------------------------------------------------------------


def _by_kind(records, kind):
    return [r for r in records if r.kind == kind]


def test_part_rotated_in_place_is_moved_with_rotation_and_no_distance(repo):
    records = _diff(repo, DIFF["base"], DIFF["rotated"])
    (moved,) = records
    assert moved.kind == "moved"
    assert moved.detail["rotation_deg"] == pytest.approx(BRACKET_TURN_DEG, abs=1e-6)
    assert moved.detail["distance_mm"] == pytest.approx(0.0, abs=1e-6)
    assert moved.detail["direction"] is None


def test_cylinder_spun_about_its_own_axis_has_no_changes(repo):
    assert _diff(repo, DIFF["base"], DIFF["spun"]) == []


def test_moved_record_reports_distance_and_direction(repo):
    (moved,) = _by_kind(_diff(repo, DIFF["base"], DIFF["moved_reshaped"]), "moved")
    assert moved.detail["distance_mm"] == pytest.approx(np.linalg.norm(BLOCK_MOVE))
    assert moved.detail["direction"] == pytest.approx(tuple(np.array(BLOCK_MOVE) / np.linalg.norm(BLOCK_MOVE)))
    # The block grew taller, which reorders its principal axes; the
    # placement, not the shape-derived frame, shows it was not turned.
    assert moved.detail["rotation_deg"] == pytest.approx(0.0, abs=1e-6)
