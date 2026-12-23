"""The built-in calibration set is what its generator says it is."""

import json

import numpy as np
import pytest

from diffforge.descriptors import describe_with_frame
from diffforge.ingest import load_assembly
from fixtures.make_calibration_set import HERE, PARTS, PLACEMENTS_FILE, SOURCES


def _pose(path):
    (leaf,) = load_assembly(path).leaves()
    _, frame = describe_with_frame(leaf.shape)
    return leaf.world_transform @ frame


def test_every_part_is_exported_from_every_source():
    expected = {f"{part}-{source}.step" for part in PARTS for source in SOURCES}
    assert {p.name for p in HERE.glob("*.step")} == expected


@pytest.mark.parametrize("part", list(PARTS))
def test_placements_move_the_reference_onto_each_copy(part):
    placements = json.loads(PLACEMENTS_FILE.read_text())
    reference = _pose(HERE / f"{part}-cadquery.step")
    for source in SOURCES:
        stem = f"{part}-{source}"
        motion = np.array(placements.get(stem, np.eye(4)))
        centroid = _pose(HERE / f"{stem}.step")[:3, 3]
        # The world centroid is defined for every part, symmetric or not.
        assert np.allclose(centroid, (motion @ reference)[:3, 3], atol=1e-6), stem
