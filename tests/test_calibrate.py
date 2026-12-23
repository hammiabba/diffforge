"""Calibration harness: measure export noise against different-part distance."""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from diffforge.calibrate import (
    DIFFERENT_PART,
    SAME_PART,
    field_difference,
    load_samples,
    measure,
    parse_name,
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
