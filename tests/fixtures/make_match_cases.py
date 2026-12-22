"""Generate STEP assemblies for the matcher tests: one base and variants of it.

Run from the repo root:  PYTHONPATH=tests .venv/bin/python -m fixtures.make_match_cases

Outputs are committed. Tests import the names and positions below, so the
ground truth comes from the same numbers that built the files.
"""

from pathlib import Path

import cadquery as cq

from fixtures.make_drive_plate import export
from fixtures.make_parts import fusion_rebuild, l_bracket

HERE = Path(__file__).parent

BOLT_POSITIONS = {
    "bolt_1": (60, 35, -12),
    "bolt_2": (-60, 35, -12),
    "bolt_3": (-60, -35, -12),
    "bolt_4": (60, -35, -12),
}
# In the reordered variant the bolts are written in another order, and each
# is named after a different bolt, so only position can pair them up.
# Key: name in the base; value: name of the bolt at the same place after.
BOLT_RENAMES = {"bolt_1": "bolt_3", "bolt_2": "bolt_1", "bolt_3": "bolt_4", "bolt_4": "bolt_2"}
REORDERED = ["bolt_3", "bolt_1", "bolt_4", "bolt_2"]  # base names, in written order

# Two shims of nearly the same thickness, stacked, both named "shim" as
# stacked shims usually are. Swapping their order leaves two nearly equal
# readings: both moved by one shim thickness, or neither moved and each
# changed thickness by 1%.
SHIM_THIN, SHIM_THICK = 2.0, 2.02
SHIM_RADIUS = 8
SHIM_XY = (-30, -30)
PLATE_TOP = 4
SHIM_NAMES = {"shim_bottom": "shim", "shim_top": "shim"}

FILES = {
    "base": HERE / "match_base.step",
    "bolts_reordered": HERE / "match_bolts_reordered.step",
    "part_replaced": HERE / "match_part_replaced.step",
    "bracket_mirrored": HERE / "match_bracket_mirrored.step",
    "shims_swapped": HERE / "match_shims_swapped.step",
    "fusion_rebuild_placed": HERE / "fusion_rebuild_placed.step",
}

# Where the CadQuery rebuild of the Fusion test part must go to occupy the
# same space as the Fusion export: the rebuild is centred and runs 50 mm
# along X; the Fusion part has its corner at the origin and runs 50 mm
# along Y.
REBUILD_PLACEMENT = ((15, 25, 5), (0, 0, 1), 90)


def _bolt() -> cq.Workplane:
    # Shaft from z=0 to 16, head on top; at z=-12 the head sits on the plate.
    return cq.Workplane().circle(3).extrude(16).faces(">Z").workplane().circle(5).extrude(4)


def _shim(thickness: float) -> cq.Workplane:
    return cq.Workplane().circle(SHIM_RADIUS).extrude(thickness)


def build(variant: str) -> cq.Assembly:
    if variant == "fusion_rebuild_placed":
        placed = cq.Assembly(name="placed_rebuild")
        placed.add(cq.Workplane().add(fusion_rebuild()), name="block", loc=cq.Location(*REBUILD_PLACEMENT))
        return placed
    assembly = cq.Assembly(name="match_plate")
    assembly.add(cq.Workplane().box(160, 100, 8), name="base_plate")

    bolt = _bolt()  # one object, so all bolts share one definition
    if variant == "bolts_reordered":
        for base_name in REORDERED:
            assembly.add(bolt, name=BOLT_RENAMES[base_name], loc=cq.Location(BOLT_POSITIONS[base_name]))
    else:
        for name, position in BOLT_POSITIONS.items():
            assembly.add(bolt, name=name, loc=cq.Location(position))

    bracket = l_bracket().mirror("YZ") if variant == "bracket_mirrored" else l_bracket()
    assembly.add(cq.Workplane().add(bracket), name="bracket", loc=cq.Location((20, 0, PLATE_TOP)))

    if variant == "part_replaced":
        # The spacer is gone and an unrelated block appears somewhere else.
        block = cq.Workplane().box(30, 12, 12).faces(">Z").workplane().hole(4)
        assembly.add(block, name="clamp_block", loc=cq.Location((-50, 10, PLATE_TOP + 6)))
    else:
        spacer = cq.Workplane().circle(5).extrude(20)
        assembly.add(spacer, name="spacer", loc=cq.Location((-30, 10, PLATE_TOP)))

    bottom, top = (SHIM_THICK, SHIM_THIN) if variant == "shims_swapped" else (SHIM_THIN, SHIM_THICK)
    # cq.Assembly needs unique names; both are written to STEP as "shim".
    assembly.add(_shim(bottom), name="shim_bottom", loc=cq.Location((*SHIM_XY, PLATE_TOP)))
    assembly.add(_shim(top), name="shim_top", loc=cq.Location((*SHIM_XY, PLATE_TOP + bottom)))
    return assembly


def main() -> None:
    for variant, path in FILES.items():
        export(build(variant), path, "MM", rename=SHIM_NAMES)
    print("wrote", ", ".join(p.name for p in FILES.values()))


if __name__ == "__main__":
    main()
