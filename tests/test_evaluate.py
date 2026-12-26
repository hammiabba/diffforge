"""Evaluation harness: case format, scorer and case runner."""

import csv
import dataclasses
import json
import math
import shutil

import numpy as np
import pytest
from fixtures.make_diff_cases import (
    BOLT_POSITIONS,
    BRACKET_TURN_DEG,
    DEMO_BOLT_MOVE,
    DEMO_HOLE_AFTER,
    DEMO_HOLE_BEFORE,
    DEMO_RENAMES,
)
from fixtures.make_diff_cases import FILES as DIFF
from fixtures.make_drive_plate import INCH_FILE, MM_FILE
from fixtures.make_match_cases import FILES as MATCH

from diffforge.evaluate import (
    CSV_COLUMNS,
    Check,
    Expected,
    Predicted,
    detail_error,
    gate,
    load_case,
    load_cases,
    problems,
    render_failures,
    render_summary,
    render_sweep,
    run_case,
    score_case,
    smallest_reliable_move,
    summarize,
    sweep_rows,
    write_csv,
)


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


# --- summary over many cases ------------------------------------------------


def _kind(summary, kind):
    return next(k for k in (*summary.kinds, summary.overall) if k.kind == kind)


def test_perfect_prediction_gives_precision_and_recall_of_one():
    scores = [
        score_case("c1", "move", [MOVE], [_reported(MOVE, distance_mm=5.0)]),
        score_case("c2", "add", [ADD], [_reported(ADD)]),
    ]
    summary = summarize(scores)
    assert summary.overall.precision == 1.0 and summary.overall.recall == 1.0
    assert _kind(summary, "moved").precision == 1.0 and _kind(summary, "added").recall == 1.0
    assert summary.passed == 2


def test_extra_record_lowers_precision_only():
    extra = Predicted("moved", "plate", "plate", {"distance_mm": 2.0})
    summary = summarize([score_case("c", "move", [MOVE], [_reported(MOVE, distance_mm=5.0), extra])])
    moved = _kind(summary, "moved")
    assert moved.precision == 0.5 and moved.recall == 1.0
    assert summary.overall.precision == 0.5 and summary.overall.recall == 1.0


def test_missing_record_lowers_recall_only():
    summary = summarize([score_case("c", "move", [MOVE, ADD], [_reported(MOVE, distance_mm=5.0)])])
    assert _kind(summary, "added").recall == 0.0
    assert _kind(summary, "moved").recall == 1.0
    assert summary.overall.precision == 1.0 and summary.overall.recall == 0.5


def test_wrong_kind_shows_in_the_confusion_table():
    summary = summarize([score_case("c", "move", [MOVE], [Predicted("geometry_changed", "bracket", "bracket")])])
    assert summary.confusion == {("moved", "geometry_changed"): 1}
    table = render_summary(summary)
    assert "| expected \\ reported | geometry_changed |" in table
    assert "| moved | 1 |" in table


def test_false_change_rate_counts_zero_change_cases_with_any_record():
    scores = [
        score_case("quiet", "reexport", [], []),
        score_case("noisy", "reexport", [], [Predicted("moved", "plate", "plate", {"distance_mm": 0.01})]),
        score_case("move", "move", [MOVE], [_reported(MOVE, distance_mm=5.0)]),
    ]
    summary = summarize(scores)
    assert (summary.zero_change_cases, summary.false_change_cases) == (2, 1)
    assert summary.false_change_rate == 0.5


def _gate_summary():
    # precision 1/3, recall 1.0, false-change rate 0.5
    extra = Predicted("moved", "plate", "plate", {"distance_mm": 2.0})
    return summarize(
        [
            score_case("move", "move", [MOVE], [_reported(MOVE, distance_mm=5.0), extra]),
            score_case("quiet", "reexport", [], []),
            score_case("noisy", "reexport", [], [Predicted("moved", "cover", "cover", {"distance_mm": 0.01})]),
        ]
    )


def test_gate_passes_with_no_limits_or_limits_met():
    summary = _gate_summary()
    assert gate(summary) == []
    assert gate(summary, min_precision=1 / 3, min_recall=1.0, max_false_change_rate=0.5) == []


def test_gate_lists_every_limit_the_run_falls_short_of():
    reasons = gate(_gate_summary(), min_precision=0.9, min_recall=1.0, max_false_change_rate=0.0)
    assert reasons == ["precision 0.333 is below 0.9", "false-change rate 0.500 is above 0"]


def test_gate_fails_a_limit_on_a_measure_that_was_not_measured():
    summary = summarize([score_case("move", "move", [MOVE], [_reported(MOVE, distance_mm=5.0)])])
    assert gate(summary, min_precision=1.0) == []
    assert gate(summary, max_false_change_rate=0.0) == ["false-change rate was not measured (limit 0)"]


def test_gate_fails_when_a_case_could_not_run():
    scores = [score_case("move", "move", [MOVE], [_reported(MOVE, distance_mm=5.0)])]
    scores.append(dataclasses.replace(scores[0], case_id="broken", error="unreadable"))
    summary = summarize(scores)
    assert gate(summary) == []
    assert gate(summary, min_recall=1.0) == ["1 case(s) could not be run"]


def test_ambiguity_rate_counts_cases_with_an_ambiguous_record():
    tie = Predicted("ambiguous", "bolt_1", "bolt_2")
    summary = summarize([score_case("a", "x", [], [tie]), score_case("b", "x", [], [])])
    assert summary.ambiguity_rate == 0.5


def test_matching_accuracy_is_right_pairs_over_true_pairs():
    truth = (("plate", "plate"), ("bolt_1", "bolt_1"))
    scores = [
        score_case("a", "x", [], [], truth, truth),
        score_case("b", "x", [], [], truth, [("plate", "plate")]),
        score_case("c", "x", [], [], None, []),  # not measured
    ]
    summary = summarize(scores)
    assert (summary.pairs_correct, summary.pairs_truth) == (3, 4)
    assert summary.matching_accuracy == 0.75


def test_detail_error_is_summarized_per_kind_and_key():
    scores = [
        score_case("a", "move", [MOVE], [_reported(MOVE, distance_mm=5.0004)]),
        score_case("b", "move", [MOVE], [_reported(MOVE, distance_mm=5.1)]),
    ]
    (stats,) = summarize(scores).details
    assert (stats.kind, stats.key, stats.n, stats.outside_tol) == ("moved", "distance_mm", 2, 1)
    assert stats.mean_error == pytest.approx(0.0502)
    assert stats.max_error == pytest.approx(0.1)


def test_a_case_that_could_not_run_is_counted_but_not_scored():
    broken = dataclasses.replace(score_case("x", "move", [MOVE], []), error="no such file")
    summary = summarize([broken, score_case("ok", "move", [MOVE], [_reported(MOVE, distance_mm=5.0)])])
    assert (summary.cases, summary.errors, summary.passed) == (2, 1, 1)
    assert summary.overall.recall == 1.0
    assert "could not run: no such file" in render_failures([broken])


def test_failures_list_expected_reported_and_what_went_wrong():
    score = score_case("c7", "move", [MOVE], [Predicted("geometry_changed", "bracket", "bracket")])
    text = render_failures([score, score_case("ok", "x", [], [])])
    assert "- c7 (move)" in text and "ok" not in text
    assert "expected: moved(bracket)" in text
    assert "reported: geometry_changed(bracket)" in text
    assert "missed: moved(bracket)" in text


def test_csv_has_one_row_per_case(tmp_path):
    scores = [
        score_case("a", "move", [MOVE], [_reported(MOVE, distance_mm=5.0)]),
        score_case("b", "add", [ADD], []),
    ]
    path = tmp_path / "eval.csv"
    write_csv(scores, path)
    rows = list(csv.DictReader(path.open()))
    assert [r["case_id"] for r in rows] == ["a", "b"]
    assert list(rows[0]) == CSV_COLUMNS
    assert (rows[0]["passed"], rows[1]["passed"], rows[1]["missed"]) == ("1", "0", "1")
    assert rows[1]["problems"] == "missed: added(nut)"


# --- running cases on committed fixtures --------------------------------------


def _case_from(folder, a, b, changes, pairs=None):
    folder.mkdir(parents=True)
    shutil.copyfile(a, folder / "a.step")
    shutil.copyfile(b, folder / "b.step")
    data = {"category": "fixture", "changes": changes}
    if pairs is not None:
        data["pairs"] = [list(p) for p in pairs]
    (folder / "expected.json").write_text(json.dumps(data))
    return load_case(folder)


DIFF_PARTS = ["plate", *BOLT_POSITIONS, "bracket", "spacer", "block"]


def test_run_case_scores_the_rotated_bracket_from_its_generator(tmp_path):
    rotation = {"distance_mm": {"value": 0.0, "tol": 1e-3}, "rotation_deg": {"value": BRACKET_TURN_DEG, "tol": 1e-2}}
    changes = [{"kind": "moved", "before": "bracket", "after": "bracket", "detail": rotation}]
    case = _case_from(tmp_path / "rot", DIFF["base"], DIFF["rotated"], changes, [(n, n) for n in DIFF_PARTS])
    score = run_case(case)
    assert score.error is None
    assert score.passed, problems(score)
    assert score.pairs_correct == len(DIFF_PARTS)
    assert score.seconds > 0


def test_run_case_scores_the_demo_pair_from_its_generator(tmp_path):
    hole = {
        "radii_removed": {"value": [DEMO_HOLE_BEFORE / 2], "tol": 1e-6},
        "radii_added": {"value": [DEMO_HOLE_AFTER / 2], "tol": 1e-6},
    }
    move = {"distance_mm": {"value": float(np.linalg.norm(DEMO_BOLT_MOVE)), "tol": 1e-3}}
    changes = [
        {"kind": "geometry_changed", "before": "mount_plate", "after": "plate", "detail": hole},
        {"kind": "moved", "before": "bolt", "after": "bolt_m5", "detail": move},
        {"kind": "removed", "before": "washer", "after": None},
        {"kind": "added", "before": None, "after": "nut"},
    ]
    changes += [{"kind": "renamed", "before": old, "after": new} for old, new in DEMO_RENAMES.items()]
    case = _case_from(tmp_path / "demo", DIFF["demo_a"], DIFF["demo_b"], changes, list(DEMO_RENAMES.items()))
    score = run_case(case)
    assert score.passed, problems(score)


def test_run_case_reports_what_the_diff_found_that_was_not_expected(tmp_path):
    # Expected list deliberately leaves out the bolt move.
    changes = [{"kind": "removed", "before": "washer", "after": None}, {"kind": "added", "before": None, "after": "nut"}]
    score = run_case(_case_from(tmp_path / "demo", DIFF["demo_a"], DIFF["demo_b"], changes))
    assert not score.passed
    assert Predicted("moved", "bolt", "bolt_m5", {}) in [dataclasses.replace(p, detail={}) for p in score.spurious]


def test_run_case_with_an_inch_reexport_reports_nothing(tmp_path):
    score = run_case(_case_from(tmp_path / "inch", MM_FILE, INCH_FILE, []))
    assert score.reported == () and score.passed


def test_run_case_refuses_repeated_names_as_an_error_not_a_crash(tmp_path):
    # match_base has two instances both called "shim".
    score = run_case(_case_from(tmp_path / "shims", MATCH["base"], MATCH["base"], []))
    assert score.error is not None and "'shim' is used more than once" in score.error
    assert not score.passed


def test_run_case_records_an_unreadable_file_as_an_error(tmp_path):
    case = _case_from(tmp_path / "bad", MM_FILE, MM_FILE, [])
    case.b.write_text("not a step file")
    score = run_case(case)
    assert score.error is not None


# --- move sweep ---------------------------------------------------------------


def _sweep_score(distance, detected, error=0.0):
    move = Expected("moved", "bolt_1", "bolt_1", {"distance_mm": Check(distance, 1e-6)})
    reported = [_reported(move, distance_mm=distance + error)] if detected else []
    return dataclasses.replace(score_case("s", "sweep", [move], reported), info={"sweep_mm": distance})


def test_sweep_counts_detections_per_distance_and_finds_the_smallest_reliable_one():
    scores = [
        _sweep_score(1e-4, False),
        _sweep_score(1e-4, False),
        _sweep_score(2e-3, True),
        _sweep_score(2e-3, False),  # one miss: not reliable here
        _sweep_score(1e-2, True, error=3e-7),
        _sweep_score(1e-2, True),
        _sweep_score(1.0, True),
        score_case("not a sweep case", "move", [], []),
    ]
    rows = sweep_rows(scores)
    assert [(r.distance_mm, r.trials, r.detected) for r in rows] == [(1e-4, 2, 0), (2e-3, 2, 1), (1e-2, 2, 2), (1.0, 1, 1)]
    assert rows[2].max_error_mm == pytest.approx(3e-7)
    assert math.isnan(rows[0].max_error_mm)
    assert smallest_reliable_move(rows) == 1e-2
    assert "Smallest move detected in every trial, at it and above: 0.01 mm" in render_sweep(rows)


def test_sweep_with_a_miss_at_the_largest_distance_has_no_reliable_move():
    assert smallest_reliable_move(sweep_rows([_sweep_score(1e-2, True), _sweep_score(1.0, False)])) is None
