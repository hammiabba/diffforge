"""Calibration harness: measure export noise against different-part distance."""

import csv
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from diffforge.calibrate import (
    DIFFERENT_PART,
    POSE_FIELDS,
    SAME_PART,
    field_difference,
    load_samples,
    measure,
    parse_name,
    Measurement,
    pose_difference,
    render_report,
    summarize,
    write_csv,
)
from diffforge.descriptors import GEOMETRY_FIELDS
from fixtures.make_calibration_set import HERE as BUILT_IN
from fixtures.make_calibration_set import PARTS, SOURCES
from fixtures.make_parts import FILES

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def samples():
    return load_samples(BUILT_IN)


@pytest.fixture(scope="module")
def measurements(samples):
    return measure(samples)


def test_parse_name_splits_on_the_last_dash():
    assert parse_name(Path("bracket-fusion.step")) == ("bracket", "fusion")
    assert parse_name(Path("m5-washer-cadquery_inch.step")) == ("m5-washer", "cadquery_inch")
    with pytest.raises(ValueError):
        parse_name(Path("bracket.step"))
    with pytest.raises(ValueError):
        parse_name(Path("bracket-.step"))


def test_loads_every_file_of_the_built_in_set(samples):
    assert len(samples) == len(PARTS) * len(SOURCES)
    assert {s.part for s in samples} == set(PARTS)
    moved = next(s for s in samples if s.label == "bracket-cadquery_moved")
    assert not np.allclose(moved.motion, np.eye(4))
    reference = next(s for s in samples if s.label == "bracket-cadquery")
    assert np.allclose(reference.motion, np.eye(4))


def test_rejects_a_file_with_more_than_one_part(tmp_path):
    shutil.copy(FIXTURES / "match_base.step", tmp_path / "plate-cadquery.step")
    with pytest.raises(ValueError, match="expected one part"):
        load_samples(tmp_path)


def test_rejects_a_placement_for_a_missing_file(tmp_path):
    shutil.copy(FILES["l_bracket"], tmp_path / "bracket-cadquery.step")
    (tmp_path / "placements.json").write_text(json.dumps({"bracket-cadquery_typo": np.eye(4).tolist()}))
    with pytest.raises(ValueError, match="no STEP file named"):
        load_samples(tmp_path)


def test_rejects_an_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="no STEP files"):
        load_samples(tmp_path)


def test_measures_every_field_of_every_pair(measurements):
    n_parts, n_sources = len(PARTS), len(SOURCES)
    same_pairs = n_parts * n_sources * (n_sources - 1) // 2
    different_pairs = n_parts * n_sources * (n_parts - 1) * n_sources // 2
    fields = len(GEOMETRY_FIELDS)
    same = [m for m in measurements if m.kind == SAME_PART]
    different = [m for m in measurements if m.kind == DIFFERENT_PART]
    assert len([m for m in same if m.field in GEOMETRY_FIELDS]) == same_pairs * fields
    assert len([m for m in same if m.field in POSE_FIELDS]) == same_pairs * len(POSE_FIELDS)
    # Handedness is not compared between different parts.
    assert len(different) == different_pairs * (fields - 1)
    assert all(m.part_a == m.part_b for m in same)
    assert all(m.part_a != m.part_b for m in different)


def test_skips_axis_dependent_fields_of_degenerate_parts(measurements):
    # The washer's two in-plane moments tie, so its box and centroid offset
    # depend on an arbitrary choice of axes.
    washer = [m for m in measurements if m.part_a == "washer" and m.field in ("obb_dims", "centroid")]
    assert washer and all(np.isnan(m.abs_diff) and m.note == "inertia_degenerate" for m in washer)


def test_field_difference_is_relative_to_the_larger_value(samples):
    a = next(s for s in samples if s.label == "bracket-cadquery").descriptors
    b = next(s for s in samples if s.label == "housing-cadquery").descriptors
    absolute, relative, _ = field_difference("volume", a, b)
    assert absolute == pytest.approx(abs(a.volume - b.volume))
    assert relative == pytest.approx(abs(a.volume - b.volume) / max(a.volume, b.volume))
    absolute, relative, _ = field_difference("centroid", a, b)
    assert relative == pytest.approx(absolute / max(max(a.obb_dims), max(b.obb_dims)))


def test_radii_compare_as_sets(samples):
    d = next(s for s in samples if s.label == "bracket-cadquery").descriptors
    split = dataclasses.replace(d, cylinder_radii=(3.3, 3.3, 2.75))
    one = dataclasses.replace(d, cylinder_radii=(2.75, 3.3))
    none = dataclasses.replace(d, cylinder_radii=())
    assert field_difference("cylinder_radii", split, one)[:2] == (0.0, 0.0)
    absolute, relative, _ = field_difference("cylinder_radii", one, dataclasses.replace(d, cylinder_radii=(2.75, 4.0)))
    assert absolute == pytest.approx(0.7) and relative == pytest.approx(0.7 / 4.0)
    assert field_difference("cylinder_radii", one, none)[0] == float("inf")


def test_pose_difference_removes_the_known_motion(measurements):
    # The rotated and moved copies sit 150 mm and more from the reference;
    # after their placements are removed only float noise is left.
    rotated = [m for m in measurements if m.field == "pose_translation_mm" and "cadquery_rotated" in (m.source_a, m.source_b)]
    assert len(rotated) == len(PARTS) * (len(SOURCES) - 1)
    assert max(m.abs_diff for m in rotated) < 1e-6


def test_pose_rotation_is_undefined_only_for_fully_tied_moments(measurements):
    rotations = [m for m in measurements if m.field == "pose_rotation_deg"]
    # Every part in the set has at least one defined axis.
    assert all(not np.isnan(m.abs_diff) for m in rotations)
    assert all(np.isnan(m.rel_diff) for m in rotations)


def test_pose_difference_sees_an_unrecorded_move(samples):
    a = next(s for s in samples if s.label == "bracket-cadquery")
    b = next(s for s in samples if s.label == "bracket-cadquery_moved")
    forgotten = dataclasses.replace(b, motion=np.eye(4))
    (translation, _, _), (rotation, _, _) = pose_difference(a, forgotten)
    assert translation > 100 and rotation > 90


def test_csv_columns_are_stable(measurements, tmp_path):
    path = tmp_path / "calibration.csv"
    write_csv(measurements, path)
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["kind", "field", "part_a", "source_a", "part_b", "source_b", "abs_diff", "rel_diff", "note"]
    assert len(rows) == len(measurements) + 1


def test_csv_round_trips_values_and_leaves_unmeasured_cells_empty(measurements, tmp_path):
    path = tmp_path / "calibration.csv"
    write_csv(measurements, path)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for m, row in zip(measurements, rows):
        if np.isnan(m.abs_diff):
            assert row["abs_diff"] == "" and row["note"]
        else:
            assert float(row["abs_diff"]) == m.abs_diff
        assert (row["kind"], row["field"], row["part_a"], row["source_b"]) == (m.kind, m.field, m.part_a, m.source_b)


def _fake(field: str, noise: list[float], distance: list[float]) -> list[Measurement]:
    same = [Measurement(SAME_PART, field, "p", "x", "p", f"y{i}", v, v) for i, v in enumerate(noise)]
    different = [Measurement(DIFFERENT_PART, field, "p", "x", "q", f"y{i}", v, v) for i, v in enumerate(distance)]
    return same + different


def test_built_in_noise_is_far_below_different_part_distance(measurements):
    summaries = summarize(measurements)
    with_distance = [s for s in summaries if s.distance_n]
    assert {s.field for s in with_distance} == set(GEOMETRY_FIELDS) - {"handedness"}
    for s in with_distance:
        # Two orders of magnitude at least, on every field.
        assert s.gap >= 100, (s.field, s.noise_max, s.distance_min)
    assert not [s.flags for s in summaries if s.flags]


def test_report_flags_a_noisy_field(measurements):
    noisy = _fake("fake_noisy", noise=[0.01, 0.2, 0.5], distance=[0.1, 0.9])
    summaries = summarize(measurements + noisy)
    fake = next(s for s in summaries if s.field == "fake_noisy")
    assert fake.noise_max == 0.5 and fake.distance_min == 0.1 and fake.gap == pytest.approx(0.2)
    assert fake.flags == ("noise overlaps different-part distance",)
    assert fake.nearest == "p-x vs q-y0"
    report = render_report(measurements + noisy, summaries)
    assert "fake_noisy: noise overlaps different-part distance" in report
    # The real fields are not flagged by the fake one.
    assert report.count("noise overlaps") == 1


def test_flags_a_proposal_that_reaches_the_distance():
    # Noise is below the distance, but 3x the noise is not.
    (summary,) = summarize(_fake("tight", noise=[0.04], distance=[0.1]))
    assert summary.proposed == pytest.approx(0.12)
    assert summary.flags == ("proposed tolerance reaches different-part distance",)


def test_proposal_is_floored():
    (summary,) = summarize(_fake("quiet", noise=[0.0, 0.0], distance=[0.5]))
    assert summary.proposed > 0 and summary.gap == float("inf")
    assert not summary.flags


def test_report_is_a_suggestion_and_names_the_constants_in_use(measurements):
    report = render_report(measurements, summarize(measurements))
    assert "Suggestions only: no threshold in the code is changed" in report
    assert "REL_TOL" in report and "MOVE_TOL_MM" in report and "ROTATION_TOL_DEG" in report
    assert report.startswith("Calibration: 30 files, 5 parts, 75 same-part pairs, 360 different-part pairs.")


def test_flags_exports_that_disagree_on_handedness():
    (summary,) = summarize(_fake("handedness", noise=[0.0, 1.0], distance=[]))
    assert summary.flags == ("exports of one part disagree on handedness",)
