"""Calibration harness: measure export noise against different-part distance."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from diffforge.calibrate import load_samples, parse_name
from fixtures.make_calibration_set import HERE as BUILT_IN
from fixtures.make_calibration_set import PARTS, SOURCES
from fixtures.make_parts import FILES

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def samples():
    return load_samples(BUILT_IN)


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
