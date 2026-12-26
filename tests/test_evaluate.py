"""Evaluation harness: case format and scorer."""

import json
import math

import pytest

from diffforge.evaluate import Check, Expected, Predicted, detail_error, load_case, load_cases, score_case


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


# --- scoring one case -------------------------------------------------------

MOVE = Expected("moved", "bracket", "bracket", {"distance_mm": Check(5.0, 1e-3)})
ADD = Expected("added", None, "nut")


def _reported(e, **detail):
    return Predicted(e.kind, e.before, e.after, detail)


def test_perfect_prediction_has_every_record_hit():
    score = score_case("c", "move", [MOVE, ADD], [_reported(MOVE, distance_mm=5.0002), _reported(ADD)])
    assert len(score.hits) == 2
    assert score.missed == () and score.spurious == ()
    assert score.confusion == (("moved", "moved"), ("added", "added"))
    assert score.passed


def test_extra_record_is_spurious_and_nothing_is_missed():
    extra = Predicted("renamed", "plate", "base")
    score = score_case("c", "move", [MOVE], [_reported(MOVE, distance_mm=5.0), extra])
    assert score.spurious == (extra,)
    assert score.missed == ()
    assert ("none", "renamed") in score.confusion
    assert not score.passed


def test_missing_record_is_missed_and_nothing_is_spurious():
    score = score_case("c", "move", [MOVE, ADD], [_reported(MOVE, distance_mm=5.0)])
    assert score.missed == (ADD,)
    assert score.spurious == ()
    assert ("added", "none") in score.confusion


def test_wrong_kind_on_the_same_part_is_one_off_diagonal_entry():
    wrong = Predicted("geometry_changed", "bracket", "bracket")
    score = score_case("c", "move", [MOVE], [wrong])
    assert score.confusion == (("moved", "geometry_changed"),)
    assert score.missed == (MOVE,) and score.spurious == (wrong,)


def test_same_kind_on_other_parts_is_not_a_hit():
    score = score_case("c", "move", [MOVE], [Predicted("moved", "bolt_1", "bolt_1", {"distance_mm": 5.0})])
    assert score.hits == ()
    assert score.confusion == (("moved", "none"), ("none", "moved"))


def test_detail_outside_its_tolerance_fails_the_case_but_still_counts_as_a_hit():
    score = score_case("c", "move", [MOVE], [_reported(MOVE, distance_mm=5.01)])
    assert len(score.hits) == 1
    (detail,) = score.details
    assert detail.key == "distance_mm" and detail.error == pytest.approx(0.01)
    assert not detail.ok and not score.passed


@pytest.mark.parametrize(
    ("expected", "reported", "error"),
    [
        (5.0, 5.5, 0.5),
        (5.0, None, math.inf),  # rotation_deg is null when orientation is undefined
        ([4.0, 3.0], [3.0, 4.25], 0.25),  # sorted before comparing
        ([3.0], [3.0, 4.0], math.inf),
        ([], [], 0.0),
        ("steel", "steel", 0.0),
        ("steel", "aluminium", math.inf),
        (None, None, 0.0),
    ],
)
def test_detail_error(expected, reported, error):
    assert detail_error(expected, reported) == pytest.approx(error)


def test_pairs_are_scored_against_the_ground_truth():
    truth = (("plate", "plate"), ("bolt_1", "bolt_1"), ("bolt_2", "bolt_2"))
    matched = [("plate", "plate"), ("bolt_1", "bolt_2"), ("bolt_2", "bolt_1")]
    score = score_case("c", "rename", [], [], truth, matched)
    assert score.pairs_truth == 3 and score.pairs_correct == 1
    assert score.pairs_wrong == (("bolt_1", "bolt_2"), ("bolt_2", "bolt_1"))
    assert score.pairs_missed == (("bolt_1", "bolt_1"), ("bolt_2", "bolt_2"))
    assert not score.passed


def test_pairs_are_not_measured_without_ground_truth():
    score = score_case("c", "reexport", [], [], None, [("plate", "plate")])
    assert score.pairs_truth is None and score.pairs_correct is None
    assert score.passed
