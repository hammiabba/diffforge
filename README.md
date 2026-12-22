# DiffForge

Git-style version control for CAD assemblies exchanged as STEP files:
content-addressed part storage, semantic diffs that say what changed
("bracket modified, volume +4.1 cm³; motor mount moved 3.2 mm; 2 bolts
added"), branching, and three-way merge with conflict detection. Built for
the case where no vendor database exists to tell you which part is which.

## The problem

Software teams branch, diff, and merge. Engineering teams mostly use PDM
systems built on locking: check a file out and nobody else can touch it.
There are no branches and no meaningful diff, only "file changed."

Autodesk previewed Branch & Merge for Fusion 360 in 2017. The preview
tracked changes at the file level, not at the level of components inside a
file, and it was withdrawn when the preview ended. Onshape has branching
and merging, but only inside its own platform.

Supplier STEP files and mixed-vendor assemblies carry no persistent part
IDs. Re-exporting the same model changes the bytes, the tessellation, and
the float noise, so a file hash cannot tell you whether a part changed.
DiffForge rebuilds part identity from geometry: it fingerprints each part
with geometric descriptors, matches parts across versions with a global
assignment, and reports per-attribute changes (moved, geometry changed,
renamed, added, removed, ambiguous). Branching and three-way merge are
built on top of that matching.

## Status

Phase 1 (MVP) in progress: STEP ingestion, descriptors, matching, and a
text diff report.

## Setup

Requires Python 3.12 (OCP has no wheels for newer versions).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```
