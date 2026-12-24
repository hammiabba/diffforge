"""Plain-text changelog (spec step 6)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from fixtures.make_diff_cases import FILES as DIFF
from fixtures.make_parts import FILES

from diffforge.descriptors import describe
from diffforge.diff import diff
from diffforge.ingest import load_assembly
from diffforge.match import Leaf, leaves
from diffforge.model import ChangeRecord
from diffforge.report import changelog, render
from diffforge.store import Repo

POSE = tuple(map(tuple, np.eye(4)))


@pytest.fixture(scope="module")
def descriptors():
    d = describe(load_assembly(FILES["l_bracket"]).instances[0])
    return dataclasses.replace(d, volume=1000.0, surface_area=600.0)


@pytest.fixture
def leaf(descriptors):
    def make(instance_id, name, **kwargs):
        return Leaf(instance_id, name, "p", descriptors, POSE, POSE, **kwargs)

    return make


def _moved(distance, direction, rotation, basis="canonical_pose"):
    return {"distance_mm": distance, "direction": direction, "rotation_deg": rotation, "basis": basis}


def test_no_changes(leaf):
    parts = [leaf(0, "plate"), leaf(1, "bolt")]
    assert render([], parts, parts) == "2 parts before, 2 after: 2 unchanged\n\nNo changes.\n"


def test_sections_come_in_a_fixed_order_with_a_summary_on_top(leaf):
    before = [leaf(0, "plate"), leaf(1, "washer"), leaf(2, "bolt"), leaf(3, "base")]
    after = [leaf(0, "plate"), leaf(1, "bolt"), leaf(2, "nut"), leaf(3, "base")]
    records = [
        ChangeRecord("renamed", 0, 0, {"before": "plate", "after": "plate"}),
        ChangeRecord("moved", 2, 1, _moved(5.0, (1.0, 0.0, 0.0), 0.0)),
        ChangeRecord("removed", 1, None, {"name": "washer"}),
        ChangeRecord("added", None, 2, {"name": "nut"}),
    ]
    text = render(records, before, after)
    assert text.splitlines()[0] == "4 parts before, 4 after: 1 unchanged, 1 removed, 1 added, 1 moved, 1 renamed"
    headings = [line for line in text.splitlines() if line and not line.startswith(" ")][1:]
    assert headings == ["Removed", "Added", "Moved", "Renamed"]
    assert "  washer: removed" in text
    assert "  nut: added" in text


def test_move_along_an_axis_names_the_axis(leaf):
    parts = [leaf(0, "bracket")]
    text = render([ChangeRecord("moved", 0, 0, _moved(5.0, (-0.0, -1.0, 0.0), 0.0))], parts, parts)
    assert "  bracket: moved 5.0 mm -Y\n" in text


def test_move_off_axis_gives_the_unit_vector(leaf):
    parts = [leaf(0, "bracket")]
    text = render([ChangeRecord("moved", 0, 0, _moved(10.0, (0.6, 0.8, 0.0), 0.0))], parts, parts)
    assert "  bracket: moved 10.0 mm direction (0.600, 0.800, 0.000)\n" in text


def test_move_with_rotation_and_turn_in_place(leaf):
    parts = [leaf(0, "bracket"), leaf(1, "arm")]
    records = [
        ChangeRecord("moved", 0, 0, _moved(2.25, (0.0, 0.0, 1.0), 15.0)),
        ChangeRecord("moved", 1, 1, _moved(0.0, None, 30.0)),
    ]
    text = render(records, parts, parts)
    assert "  bracket: moved 2.25 mm +Z, rotated 15.0 deg\n" in text
    assert "  arm: rotated 30.0 deg in place\n" in text


def test_undefined_rotation_is_not_printed(leaf):
    parts = [leaf(0, "spacer")]
    text = render([ChangeRecord("moved", 0, 0, _moved(3.0, (1.0, 0.0, 0.0), None))], parts, parts)
    assert "  spacer: moved 3.0 mm +X\n" in text


def test_move_of_a_reshaped_part_names_its_basis(leaf):
    parts = [leaf(0, "bracket")]
    record = ChangeRecord("moved", 0, 0, _moved(5.0, (1.0, 0.0, 0.0), 0.0, basis="definition_frame"))
    text = render([record], parts, parts)
    assert "  bracket: moved 5.0 mm +X (shape also changed; compared by definition frame)\n" in text


def test_geometry_change_gives_percent_and_absolute_deltas(leaf):
    parts = [leaf(0, "plate")]
    detail = {
        "fields": ["volume", "surface_area", "cylinder_radii"],
        "volume_delta": 3.0,  # of 1000 mm³
        "area_delta": -6.0,  # of 600 mm²
        "cylinder_radii": {"removed": [3.0], "added": [4.0]},
    }
    text = render([ChangeRecord("geometry_changed", 0, 0, detail)], parts, parts)
    assert (
        "  plate: geometry changed, volume +0.3% (+3.0 mm³), area -1.0% (-6.0 mm²), cylinder radius 3.0 -> 4.0 mm\n"
        in text
    )


def test_several_radii_are_listed_not_paired(leaf):
    parts = [leaf(0, "plate")]
    detail = {
        "fields": ["cylinder_radii"],
        "volume_delta": 0.0,
        "area_delta": 0.0,
        "cylinder_radii": {"removed": [2.0, 3.0], "added": [4.5]},
    }
    text = render([ChangeRecord("geometry_changed", 0, 0, detail)], parts, parts)
    assert "  plate: geometry changed, cylinder radii removed 2.0, 3.0 mm, cylinder radii added 4.5 mm\n" in text


def test_mirror_and_unnumbered_fields(leaf):
    def detail(fields):
        return {"fields": fields, "volume_delta": 0.0, "area_delta": 0.0, "cylinder_radii": {"removed": [], "added": []}}

    parts = [leaf(0, "bracket"), leaf(1, "block")]
    records = [
        ChangeRecord("geometry_changed", 0, 0, detail(["handedness"])),
        ChangeRecord("geometry_changed", 1, 1, detail(["obb_dims", "inertia_eigenvalues"])),
    ]
    text = render(records, parts, parts)
    assert "  bracket: geometry changed, mirrored\n" in text
    assert "  block: geometry changed, differs in obb dims, inertia eigenvalues\n" in text


def test_renamed_and_material_lines(leaf):
    before = [leaf(0, "mount_plate")]
    after = [leaf(0, "plate")]
    records = [
        ChangeRecord("renamed", 0, 0, {"before": "mount_plate", "after": "plate"}),
        ChangeRecord(
            "material_changed",
            0,
            0,
            {"before": {"name": "steel", "has_density": True}, "after": {"name": "aluminium", "has_density": True}},
        ),
    ]
    text = render(records, before, after)
    assert "  plate: renamed from mount_plate\n" in text
    assert "  plate: material steel -> aluminium\n" in text


def test_density_is_shown_only_when_it_changed(leaf):
    parts = [leaf(0, "plate")]
    detail = {"before": {"name": "steel", "has_density": False}, "after": {"name": None, "has_density": True}}
    text = render([ChangeRecord("material_changed", 0, 0, detail)], parts, parts)
    assert "  plate: material steel (no density) -> none (density given)\n" in text


def test_ambiguous_tie_is_printed_once_and_counts_as_touched(leaf):
    parts = [leaf(0, "plate"), leaf(1, "shim"), leaf(2, "shim")]
    detail = {"candidates_before": [1, 2], "candidates_after": [1, 2]}
    records = [ChangeRecord("ambiguous", 1, 2, detail), ChangeRecord("ambiguous", 2, 1, detail)]
    text = render(records, parts, parts)
    assert text.splitlines()[0] == "3 parts before, 3 after: 1 unchanged, 2 ambiguous"
    assert text.count("cannot tell") == 1
    assert "  shim #1, shim #2 -> shim #1, shim #2: cannot tell which is which; not reported as changed\n" in text


def test_unnamed_and_duplicate_names_get_instance_ids(leaf):
    parts = [leaf(0, "bolt"), leaf(1, "bolt"), leaf(2, "8"), leaf(3, "")]
    records = [
        ChangeRecord("moved", 1, 1, _moved(1.0, (1.0, 0.0, 0.0), 0.0)),
        ChangeRecord("moved", 2, 2, _moved(1.0, (1.0, 0.0, 0.0), 0.0)),
        ChangeRecord("moved", 3, 3, _moved(1.0, (1.0, 0.0, 0.0), 0.0)),
    ]
    text = render(records, parts, parts)
    assert "  bolt #1: moved" in text
    assert "  unnamed #2: moved" in text
    assert "  unnamed #3: moved" in text


def test_small_values_are_not_rounded_to_zero(leaf):
    parts = [leaf(0, "pin")]
    text = render([ChangeRecord("moved", 0, 0, _moved(0.0004, (1.0, 0.0, 0.0), 0.0))], parts, parts)
    assert "  pin: moved 0.0004 mm +X\n" in text



def test_text_does_not_depend_on_record_order(leaf):
    # Instance ids, and so the diff's record order, can differ between
    # platforms for the same file.
    before = [leaf(0, "mount_plate"), leaf(1, "bolt"), leaf(2, "base")]
    after = [leaf(0, "plate"), leaf(1, "bolt_m5"), leaf(2, "base_block")]
    records = [ChangeRecord("renamed", i, i, {"before": b.name, "after": a.name}) for i, (b, a) in enumerate(zip(before, after))]
    text = render(records, before, after)
    assert render(records[::-1], before, after) == text
    renamed = text.split("Renamed\n")[1].splitlines()
    assert renamed == ["  base_block: renamed from base", "  bolt_m5: renamed from bolt", "  plate: renamed from mount_plate"]


def test_parts_with_the_same_name_keep_a_fixed_order(leaf):
    # Four identical bolts, each moved a different distance: the name ties,
    # so the full line decides, whatever order the records come in.
    parts = [leaf(0, "plate"), *(leaf(i, "bolt_m5") for i in range(1, 5))]
    records = [ChangeRecord("moved", i, i, _moved(float(i), (1.0, 0.0, 0.0), 0.0)) for i in range(1, 5)]
    records.append(ChangeRecord("moved", 0, 0, _moved(9.0, (0.0, 1.0, 0.0), 0.0)))
    text = render(records, parts, parts)
    for shuffled in (records[::-1], records[2:] + records[:2], [records[3], records[0], records[4], records[2], records[1]]):
        assert render(shuffled, parts, parts) == text
    moved = text.split("Moved\n")[1].splitlines()
    assert moved == [
        "  bolt_m5 #1: moved 1.0 mm +X",
        "  bolt_m5 #2: moved 2.0 mm +X",
        "  bolt_m5 #3: moved 3.0 mm +X",
        "  bolt_m5 #4: moved 4.0 mm +X",
        "  plate: moved 9.0 mm +Y",
    ]

def _restructured(parts_before, parts_after, parent_before, parent_after):
    detail = {
        "parent_before": parent_before,
        "parent_after": parent_after,
        "parts_before": parts_before,
        "parts_after": parts_after,
    }
    return ChangeRecord("restructured", 10, 20, detail)


def test_restructured_lists_the_regrouped_parts_once(leaf):
    parts = [leaf(0, "plate"), leaf(1, "motor"), leaf(2, "bracket")]
    text = render([_restructured([1, 2], [1, 2], "motor_mount", "rig")], parts, parts)
    assert text.splitlines()[0] == "3 parts before, 3 after: 1 unchanged, 1 restructured"
    assert text.endswith("\nRestructured\n  bracket, motor: regrouped from motor_mount into rig\n")


def test_restructured_names_the_top_level_and_unnamed_subassemblies(leaf):
    parts = [leaf(0, "bracket"), leaf(1, "motor")]
    records = [_restructured([0], [0], None, "mount"), _restructured([1], [1], "8", None)]
    text = render(records, parts, parts)
    assert "  bracket: regrouped from the top level into mount\n" in text
    assert "  motor: regrouped from an unnamed subassembly into the top level\n" in text


def _subassembly_move(parts, name="motor_mount", basis="parts", relative_to=None):
    detail = _moved(12.0, (0.0, 1.0, 0.0), 0.0, basis=basis)
    detail["relative_to"] = relative_to
    detail["subassembly"] = {"name": name, "parts_before": parts, "parts_after": parts}
    return ChangeRecord("moved", 10, 10, detail)


def test_subassembly_move_is_one_line_and_its_parts_are_not_unchanged(leaf):
    parts = [leaf(0, "plate"), leaf(1, "bracket"), leaf(2, "motor")]
    text = render([_subassembly_move([1, 2])], parts, parts)
    assert text == (
        "3 parts before, 3 after: 1 unchanged, 1 moved\n\nMoved\n  motor_mount (subassembly, 2 parts): moved 12.0 mm +Y\n"
    )


def test_subassembly_moved_by_its_placement_says_so(leaf):
    parts = [leaf(0, "bracket"), leaf(1, "motor")]
    text = render([_subassembly_move([0, 1], name="", basis="subassembly_frame")], parts, parts)
    assert (
        "  unnamed subassembly (subassembly, 2 parts): moved 12.0 mm +Y"
        " (by the subassembly's placement; its parts moved differently)\n" in text
    )


def test_move_relative_to_a_subassembly_names_it(leaf):
    parts = [leaf(0, "bracket"), leaf(1, "motor")]
    child = _moved(3.0, (1.0, 0.0, 0.0), 0.0)
    child["relative_to"] = {"before": 10, "after": 10, "name": "motor_mount"}
    records = [_subassembly_move([0, 1], basis="subassembly_frame"), ChangeRecord("moved", 0, 0, child)]
    assert "  bracket: moved 3.0 mm +X relative to motor_mount\n" in render(records, parts, parts)


# --- snapshot of the spec's demo pair ---------------------------------------

SNAPSHOT = Path(__file__).parent / "snapshots" / "demo_changelog.txt"


def test_demo_pair_changelog_matches_snapshot(tmp_path):
    repo = Repo.init(tmp_path, author="Test <test@example.com>")
    a = repo.commit(DIFF["demo_a"], "demo a")
    b = repo.commit(DIFF["demo_b"], "demo b")
    text = render(diff(repo, a.id, b.id), leaves(repo, a.id), leaves(repo, b.id))
    assert text == SNAPSHOT.read_text()


def test_each_record_belongs_to_exactly_one_changelog_line(leaf):
    # The viewer highlights a line's parts from these records.
    before = [leaf(0, "plate"), leaf(1, "washer"), leaf(2, "shim"), leaf(3, "shim")]
    after = [leaf(0, "plate"), leaf(1, "nut"), leaf(2, "shim"), leaf(3, "shim")]
    tie = {"candidates_before": [2, 3], "candidates_after": [2, 3]}
    records = [
        ChangeRecord("moved", 0, 0, _moved(5.0, (1.0, 0.0, 0.0), 0.0)),
        ChangeRecord("removed", 1, None, {"name": "washer"}),
        ChangeRecord("added", None, 1, {"name": "nut"}),
        ChangeRecord("ambiguous", 2, 3, tie),
        ChangeRecord("ambiguous", 3, 2, tie),
    ]
    log = changelog(records, before, after)
    lines = {line.text: line.records for section in log.sections for line in section.lines}
    assert lines == {
        "washer: removed": (records[1],),
        "nut: added": (records[2],),
        "plate: moved 5.0 mm +X": (records[0],),
        "shim #2, shim #3 -> shim #2, shim #3: cannot tell which is which; not reported as changed": (records[3], records[4]),
    }
    assert [s.heading for s in log.sections] == ["Removed", "Added", "Moved", "Ambiguous"]
    assert render(records, before, after) == "\n".join(
        [log.summary, *(t for s in log.sections for t in ("", s.heading, *(f"  {line.text}" for line in s.lines)))]
    ) + "\n"
