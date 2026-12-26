"""Evaluation harness: case format and scorer."""

import json

import pytest

from diffforge.evaluate import Check, Expected, load_case, load_cases


def _write_case(folder, data):
    folder.mkdir(parents=True)
    (folder / "a.step").write_text("")
    (folder / "b.step").write_text("")
    (folder / "expected.json").write_text(json.dumps(data))
    return folder


# --- case format ------------------------------------------------------------


def test_load_case_reads_changes_details_and_pairs(tmp_path):
    folder = _write_case(
        tmp_path / "c1",
        {
            "category": "move",
            "seed": 3,
            "changes": [
                {
                    "kind": "moved",
                    "before": "bracket",
                    "after": "bracket",
                    "detail": {"distance_mm": {"value": 5.0, "tol": 1e-3}},
                },
                {"kind": "added", "before": None, "after": "nut"},
            ],
            "pairs": [["bracket", "bracket"]],
        },
    )
    case = load_case(folder)
    assert case.id == "c1"  # defaults to the folder name
    assert case.category == "move"
    assert case.expected == (
        Expected("moved", "bracket", "bracket", {"distance_mm": Check(5.0, 1e-3)}),
        Expected("added", None, "nut"),
    )
    assert case.pairs == (("bracket", "bracket"),)
    assert case.info == {"seed": 3}
    assert case.a == folder / "a.step"


def test_load_case_without_pairs_leaves_them_unmeasured(tmp_path):
    case = load_case(_write_case(tmp_path / "c", {"changes": []}))
    assert case.expected == ()
    assert case.pairs is None


def test_load_case_rejects_unknown_kinds_and_details(tmp_path):
    with pytest.raises(ValueError, match="unknown change kind"):
        load_case(_write_case(tmp_path / "k", {"changes": [{"kind": "modified", "before": "x", "after": "x"}]}))
    bad = {"changes": [{"kind": "moved", "before": "x", "after": "x", "detail": {"radius": {"value": 1}}}]}
    with pytest.raises(ValueError, match="no detail 'radius'"):
        load_case(_write_case(tmp_path / "d", bad))


def test_load_case_needs_all_three_files(tmp_path):
    folder = _write_case(tmp_path / "c", {"changes": []})
    (folder / "b.step").unlink()
    with pytest.raises(FileNotFoundError, match="b.step"):
        load_case(folder)


def test_load_cases_reads_case_folders_in_name_order(tmp_path):
    _write_case(tmp_path / "b", {"changes": []})
    _write_case(tmp_path / "a", {"changes": []})
    (tmp_path / "notes").mkdir()  # not a case: ignored
    assert [c.id for c in load_cases(tmp_path)] == ["a", "b"]
    with pytest.raises(ValueError, match="no case folders"):
        load_cases(tmp_path / "notes")
