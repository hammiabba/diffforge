"""Generate STEP assemblies for the merge tests: a base and variants of it.

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_merge_cases

Every variant is the base with a set of named changes applied. A branch
commits one variant; the expected result of a clean merge is the variant
with both branches' changes, so the tests compare a merged commit against
an export of what it should be. Outputs are committed; tests import the
constants below.
"""

from pathlib import Path

import cadquery as cq

from fixtures.make_drive_plate import export

HERE = Path(__file__).parent

ROOT = "merge_rig"

PLATE = "base_plate"
PLATE_RENAMED = "deck"
PLATE_MATERIAL = "steel"

BRACKET_AT = (30, 0, 19)  # sits on the plate's top face
BRACKET_HOLE_RADIUS = 3.0
BRACKET_HOLE_RESHAPED = 4.0
BRACKET_MOVE = (5, 0, 0)
BRACKET_MOVE_OTHER = (0, 6, 0)
# Over the hole where bolt_added puts bolt_3 (ADDED_BOLT_AT), so the
# bracket's foot sits on the bolt head: a clean merge that interferes.
BRACKET_MOVE_ONTO_BOLT = (-90, -38, 0)

PIN_AT = (-40, 20, 4)
PIN_RADIUS = 4
PIN_LENGTH = 30
PIN_LONGER = 40
PIN_MATERIAL = "aluminium"

WASHER_AT = (-40, -25, 4)
WASHER_MOVE = (0, -10, 0)

BOLT_POSITIONS = {"bolt_1": (60, 35, -12), "bolt_2": (-60, 35, -12)}
ADDED_BOLT = "bolt_3"
ADDED_BOLT_AT = (-60, -35, -12)
ADDED_BOLT_ELSEWHERE = (60, -35, -12)
# The same bolt in the same place under another name: still one part, but
# the two branches disagree about what it is called.
ADDED_BOLT_OTHER_NAME = "bolt_4"

# The changes a variant can carry. Each touches one attribute of one part.
CHANGES = {
    "bracket_moved",
    "bracket_moved_other",
    "bracket_reshaped",
    "plate_renamed",
    "pin_longer",
    "pin_aluminium",
    "washer_removed",
    "washer_moved",
    "bolt_added",
    "bolt_added_elsewhere",
    "bolt_added_other_name",
    "bracket_moved_onto_bolt",
}

OURS_DISJOINT = {"bracket_moved", "plate_renamed", "pin_aluminium"}
THEIRS_DISJOINT = {"pin_longer", "washer_removed", "bolt_added"}

VARIANTS = {
    "base": set(),
    # Disjoint changes on two branches, and their merge.
    "ours_disjoint": OURS_DISJOINT,
    "theirs_disjoint": THEIRS_DISJOINT,
    "disjoint_merged": OURS_DISJOINT | THEIRS_DISJOINT,
    # Moved on one branch, reshaped on the other, and both.
    "bracket_moved": {"bracket_moved"},
    "bracket_reshaped": {"bracket_reshaped"},
    "bracket_moved_reshaped": {"bracket_moved", "bracket_reshaped"},
    # The same move on both branches (with another change, so the trees differ).
    "bracket_moved_pin_longer": {"bracket_moved", "pin_longer"},
    # A different move of the same part.
    "bracket_moved_other": {"bracket_moved_other"},
    # Removed on one branch, moved on the other.
    "washer_removed": {"washer_removed"},
    "washer_moved": {"washer_moved"},
    # The same bolt added on both branches.
    "bolt_added": {"bolt_added"},
    "bolt_added_pin_longer": {"bolt_added", "pin_longer"},
    # The same bolt added in another place. Last, so the files above keep
    # their bytes (OCC numbers occurrences per process, in write order).
    "bolt_added_elsewhere": {"bolt_added_elsewhere"},
    "bolt_added_other_name": {"bolt_added_other_name"},
    "bracket_moved_onto_bolt": {"bracket_moved_onto_bolt"},
    # The bracket moved elsewhere and the bolt added: against
    # bracket_moved_onto_bolt the moves conflict, and taking ours puts the
    # bracket on the bolt.
    "bracket_moved_other_bolt_added": {"bracket_moved_other", "bolt_added"},
}
assert all(changes <= CHANGES for changes in VARIANTS.values())

FILES = {name: HERE / f"merge_{name}.step" for name in VARIANTS}


def _add(xs, ys):
    return tuple(x + y for x, y in zip(xs, ys))


def _bracket(hole_radius: float) -> cq.Workplane:
    # The hole is off centre, so the bracket has no mirror symmetry along
    # X or Z and a bigger hole moves its centroid.
    return cq.Workplane().box(40, 12, 30).faces(">Y").workplane().center(8, 4).hole(2 * hole_radius)


def _bolt() -> cq.Workplane:
    # Shaft from z=0 to 16, head on top; at z=-12 the head sits on the plate.
    return cq.Workplane().circle(3).extrude(16).faces(">Z").workplane().circle(5).extrude(4)


def build(changes: set[str]) -> cq.Assembly:
    assembly = cq.Assembly(name=ROOT)
    plate_name = PLATE_RENAMED if "plate_renamed" in changes else PLATE
    assembly.add(cq.Workplane().box(160, 100, 8), name=plate_name, material=cq.Material(PLATE_MATERIAL))

    hole = BRACKET_HOLE_RESHAPED if "bracket_reshaped" in changes else BRACKET_HOLE_RADIUS
    bracket_at = BRACKET_AT
    if "bracket_moved" in changes:
        bracket_at = _add(bracket_at, BRACKET_MOVE)
    if "bracket_moved_other" in changes:
        bracket_at = _add(bracket_at, BRACKET_MOVE_OTHER)
    if "bracket_moved_onto_bolt" in changes:
        bracket_at = _add(bracket_at, BRACKET_MOVE_ONTO_BOLT)
    assembly.add(_bracket(hole), name="bracket", loc=cq.Location(bracket_at))

    length = PIN_LONGER if "pin_longer" in changes else PIN_LENGTH
    material = cq.Material(PIN_MATERIAL) if "pin_aluminium" in changes else None
    assembly.add(cq.Workplane().circle(PIN_RADIUS).extrude(length), name="pin", loc=cq.Location(PIN_AT), material=material)

    if "washer_removed" not in changes:
        washer_at = _add(WASHER_AT, WASHER_MOVE) if "washer_moved" in changes else WASHER_AT
        washer = cq.Workplane().circle(6).circle(3.2).extrude(1.5)
        assembly.add(washer, name="washer", loc=cq.Location(washer_at))

    bolt = _bolt()  # one object, so all bolts share one definition
    positions = dict(BOLT_POSITIONS)
    if "bolt_added" in changes:
        positions[ADDED_BOLT] = ADDED_BOLT_AT
    if "bolt_added_elsewhere" in changes:
        positions[ADDED_BOLT] = ADDED_BOLT_ELSEWHERE
    if "bolt_added_other_name" in changes:
        positions[ADDED_BOLT_OTHER_NAME] = ADDED_BOLT_AT
    for name, position in positions.items():
        assembly.add(bolt, name=name, loc=cq.Location(position))
    return assembly


def main() -> None:
    for name, path in FILES.items():
        export(build(VARIANTS[name]), path, "MM")
    print("wrote", ", ".join(p.name for p in FILES.values()))


if __name__ == "__main__":
    main()
