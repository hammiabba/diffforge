"""Subassembly roll-up (D4): fixtures, subassembly matching, moved roll-up, restructured."""

import numpy as np
from fixtures.make_subassembly_cases import FILES, MOUNT, MOUNT_PARTS, ROOT

from diffforge.ingest import load_assembly


def _world(path) -> dict[str, np.ndarray]:
    return {i.name: i.world_transform for i in load_assembly(path).leaves()}


# --- fixtures -----------------------------------------------------------------


def test_grouped_fixture_has_the_mount_subassembly():
    assembly = load_assembly(FILES["base"])
    (mount,) = assembly.by_name(MOUNT)
    assert sorted(assembly.instances[c].name for c in mount.children) == MOUNT_PARTS
    assert assembly.instances[mount.parent].name == ROOT


def test_flattened_fixture_has_the_same_leaves_at_the_same_world_placements():
    flat = load_assembly(FILES["flattened"])
    assert flat.by_name(MOUNT) == []
    assert all(flat.instances[leaf.parent].name == ROOT for leaf in flat.leaves())
    grouped, flattened = _world(FILES["base"]), _world(FILES["flattened"])
    assert grouped.keys() == flattened.keys()
    for name in grouped:
        np.testing.assert_allclose(flattened[name], grouped[name], atol=1e-9)
