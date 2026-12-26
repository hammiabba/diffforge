# DiffForge

Version control for CAD assemblies exchanged as STEP files. It stores
parts content-addressed (identical parts once), matches parts across
versions from their geometry, and reports what changed per part and per
attribute: "plate: geometry changed, volume -0.9%", "bolt_m5: moved
5.0 mm +X", "nut: added". It is built for the case where no vendor
database exists to tell you which part is which.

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
material changed, renamed, restructured, added, removed, ambiguous).
Commits live on branches, and branches merge with a three-way merge per
part and per attribute, built on that matching.

## Status

Phase 1 (MVP) works: STEP ingestion, descriptors, content-addressed
commits, matching, per-attribute diff, a text changelog, and a minimal
CLI. Phase 2 so far adds branches, a merge base, subassembly roll-up in
the diff, and a calibration harness that measures descriptor noise
across exports. Phase 3 part A adds three-way merge with conflict
detection and `diffforge merge`. Part B adds a consistency check on the
two branches' matchings, conflict resolution with `--take` and
`--take-part`, and an interference warning after a merge. Phase 2 part
C1 adds a read-only HTTP API for a viewer (`diffforge serve`), and part
C2 the viewer itself: a history graph, a 3D diff and the changelog in
the browser. An evaluation harness scores the diff against
synthetic cases with known changes (see Evaluation below).

## Install

Requires Python 3.12 (OCP has no wheels for newer versions). Dependencies
are pinned in `requirements.txt` (CadQuery 2.8.0, OCP 7.9.3.1.1).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .     # adds the diffforge command
.venv/bin/pytest
```

## Usage

With the venv active (`source .venv/bin/activate`):

```bash
diffforge init                          # repository in the current directory
diffforge commit assembly.step -m "msg" # record a version
diffforge log [rev]                     # commits, newest first
diffforge diff <a> <b>                  # changelog from a to b
diffforge branch                        # list branches, * marks the current one
diffforge branch <name>                 # new branch at the current commit
diffforge switch <name>                 # commit onto another branch from now on
diffforge merge <branch>                # merge a branch into the current one
diffforge merge <branch> --take theirs  # ... resolving every conflict one way
diffforge merge <branch> --take-part bracket=ours  # ... or per part
diffforge calibrate <dir> [--csv path]  # descriptor noise across exports
diffforge eval [cases_dir] [--synthetic N] [--seed S] [--sweep]  # score the diff on known changes
diffforge serve [--port 8000]           # viewer and read-only API on 127.0.0.1
```

Wherever a commit is named, a branch name or a unique commit id prefix
works; a branch name wins if both fit. A new repository starts on `main`.
Commits are made from STEP files, so `switch` changes only which branch
the next commit goes on. The commit author comes from
`git config user.name` and `user.email`.

`calibrate` needs no repository. It reads a folder of STEP files named
`<part>-<source>.step` (for example `bracket-fusion.step` and
`bracket-onshape.step`), where files with the same part are the same
physical part from different exporters. It writes every measurement to a
CSV and prints, per descriptor field, the noise between exports of one
part, the distance between the closest different parts, the gap between
them, and a suggested tolerance. It changes no threshold. A built-in set
is in `tests/fixtures/calibration`:

```bash
diffforge calibrate tests/fixtures/calibration
```

`serve` starts a JSON API over the repository in the current directory,
on 127.0.0.1 only, since it has no authentication. Every route is a GET
and nothing is written except a mesh cache in `.diffforge/cache/`:

```
GET /api/branches                  branch tips and the current branch
GET /api/log                       every commit with parents, for a graph
GET /api/commits/<rev>             one commit and its instances, with world poses
GET /api/diff?a=<rev>&b=<rev>      change records, changelog lines, every instance with a color kind
GET /api/parts/<part_ref>/mesh     a part's triangles in its principal-axis frame
```

A part's mesh is placed by an instance's `pose`. FastAPI also serves
interactive docs at `/docs`. The routes and fields are specified in
`docs/SPEC.md` (Phase 2, part C1).

## Viewer

A browser viewer in `web/` (React, three.js, TypeScript, Vite): the
commit graph on the left, the diff in 3D in the middle, the changelog on
the right. It opens on the current branch's tip (B) against its parent
(A); click two commits in the graph to compare others.

[screenshot placeholder]

Colors: added green, removed red (A, see-through), moved blue (B solid,
A as a faint ghost), geometry changed yellow, material changed orange,
ambiguous purple, unchanged light grey. Removed parts and ghosts are
outlined through other parts, and a thin line joins each ghost to where
the part went. A renamed part stays grey;
hover it or its changelog line to see a label with its old name. Hovering a changelog line highlights its
parts; clicking a part highlights its lines. "show unchanged" hides the
parts nothing happened to, and "Fit to view" frames the model again.

Build it once (Node 22.12 or newer; versions are pinned in
`web/package-lock.json`), then `serve` picks it up from `web/dist`:

```bash
cd web && npm ci && npm run build && cd ..
cd path/to/your/repository
diffforge serve                 # open http://127.0.0.1:8000
```

The build bundles everything, so the page loads nothing from the
internet. `web/dist` is not committed; CI builds it.

For development, run the API and Vite side by side. Vite reloads on
every change and forwards `/api` to port 8000:

```bash
diffforge serve                 # in the repository, terminal 1
cd web && npm run dev           # terminal 2, open the URL it prints
npm test                        # vitest: colors, poses, graph layout, links
```

## Demo

```bash
.venv/bin/python examples/demo/run_demo.py
```

This builds a fresh repository from two committed STEP files and diffs
them. Between the two versions the plate hole goes from 6 to 8 mm, the
bolt moves 5 mm, the washer is removed, a nut is added, and three parts
are renamed. Real output (paths and commit ids change per run):

```
$ diffforge init
Initialized empty diffforge repository in /private/var/folders/62/46_5zr4532v_ks6psvy1cl980000gn/T/diffforge-demo-psl4zx81/.diffforge

$ diffforge commit demo_a.step -m "Base assembly with 6 mm plate hole"
[a4de5c77d9ae] Base assembly with 6 mm plate hole

$ diffforge commit demo_b.step -m "Open hole to 8 mm, move bolt, swap washer for nut"
[446368099a67] Open hole to 8 mm, move bolt, swap washer for nut

$ diffforge diff a4de5c77 44636809
4 parts before, 4 after: 0 unchanged, 1 removed, 1 added, 1 moved, 1 geometry changed, 3 renamed

Removed
  washer: removed

Added
  nut: added

Moved
  bolt_m5: moved 5.0 mm +X

Geometry changed
  plate: geometry changed, volume -0.9% (-175.9 mm³), area +0.1% (+6.3 mm²), cylinder radius 3.0 -> 4.0 mm

Renamed
  base_block: renamed from base
  bolt_m5: renamed from bolt
  plate: renamed from mount_plate

Demo repository: /private/var/folders/62/46_5zr4532v_ks6psvy1cl980000gn/T/diffforge-demo-psl4zx81
```

## How matching works

Each part is described in its own principal-axis frame, so a rotated or
redrawn part gets the same descriptors: volume, surface area, oriented
box dimensions, inertia eigenvalues, handedness (so a left bracket is not
a right bracket), and distinct cylinder radii. Instances of the same part
are paired first by minimum total displacement, so a bolt pattern where
nothing moved reports no moves. The remaining parts are matched with a
global assignment (scipy's `linear_sum_assignment`) on a cost that adds
descriptor difference, distance between world positions, and a small name
hint. The cost matrix is padded with dummy rows and columns, so a pair
that costs more than the cutoff becomes one removed part and one added
part instead of a forced "modified" pair. When a second choice costs
almost the same as the pick, the pair is reported as ambiguous instead of
trusted. Each matched pair is then compared attribute by attribute.

Subassemblies are matched by the parts they hold, not by name. A
subassembly whose parts all moved together is reported once
("motor_mount (subassembly, 2 parts): moved 12.0 mm +Y"); a part that
also moved inside it is reported relative to it ("bracket: moved 3.0 mm
+X relative to motor_mount", in the subassembly's axes). Parts whose
parent subassembly changed, as when one exporter flattens what another
groups, give one restructured line per regrouping and no moves.

## How merging works

`diffforge merge <branch>` finds the merge base of the current branch and
`<branch>`. If `<branch>` is already in the current history it says so;
if the current branch is behind, it fast-forwards. Otherwise it diffs the
base against each branch and combines the two lists of changes per part
and per attribute (moved, geometry, name, material):

- A change on one branch only is applied. A part moved on one branch and
  reshaped on the other ends up moved and reshaped.
- The same change on both branches (within the diff's tolerances) is
  applied once.
- The same attribute changed differently on the two branches is a
  conflict, and so is a part removed on one branch and changed on the
  other.
- Parts added on both branches are compared: the same part at the same
  place is added once, and the same part at two different places (one
  bolt in two different holes) is two parts. A different part added in
  place of the other branch's addition is a conflict, and the rest are
  all added.
- A part the matcher could not identify (ambiguous) or whose grouping
  changed on either branch (restructured) is a conflict.
- Before combining anything, the two diffs are checked for contradictions
  (a part claimed as both matched and added, a base part with no
  outcome). Any contradiction stops the merge with a message.

Subassemblies merge the same way: a move or rename on one branch is
applied, and two different moves or names conflict.

Moves are applied relative to the parent subassembly, so a part moved
inside a subassembly on one branch follows the other branch's move of the
whole subassembly. A clean merge is committed with two parents, the
current branch first, so `log` keeps following the current branch:

```
$ diffforge merge hole
[b5c67bc9c5b2] Merge hole into main
```

With conflicts nothing is written; the report shows each side's change
in the changelog's words, and the command exits with 1:

```
$ diffforge merge other
1 conflict; no merge commit written.

  bracket: moved differently on the two branches
    ours:   moved 5.0 mm +X
    theirs: moved 6.0 mm +Y
```

Conflicts can be resolved by taking one side, for every conflict with
`--take ours|theirs`, or per part with `--take-part <name>=ours|theirs`
(repeatable, and it wins over `--take`). The merge commit lists what was
resolved and how:

```
$ diffforge merge other --take-part bracket=theirs
[3f0a9e1c2b7d] Merge other into main

Resolved conflicts:
  bracket: moved differently on the two branches; took theirs
```

Taking a side does not settle an ambiguous match, a regrouping, or an
inconsistent matching, since there it is unknown which part is which.
Those stay conflicts, and nothing is written.

A clean merge can still be physically wrong: one branch moves a bracket
over a hole, the other puts a bolt in that hole. After committing a
merge, DiffForge boxes every part (its oriented bounding box, placed in
the assembly), intersects every pair whose boxes overlap in the merge,
and warns when a pair shares more volume in the merge than on either
branch. A bolt in its hole shares nothing, so a merge that pushes it
into the plate is caught. Warnings do not block the commit:

```
$ diffforge merge bolts
[c41d07e95a18] Merge bolts into main
warning: bolt_3 and bracket interfere: they share 269.4 mm³ in the merge but overlapped on neither branch
```

## Evaluation (synthetic data)

These numbers are for CadQuery-generated parts only, written and read by
OpenCascade. They show how the matcher and diff behave on known changes,
not how they cope with real exports: cross-kernel numbers come after
calibration with Fusion and Onshape exports. No threshold was changed
for or after these runs; the one fix that needed a constant added a new
one (below).

`diffforge eval` scores the diff against cases with known changes. A
case is a folder with `a.step`, `b.step` and `expected.json`, the changes
that turn a into b. `tests/eval/make_cases.py` generates them, seeded,
from three base assemblies (a plate with a bolt pattern, a rig with a
turned subassembly, a 400 mm frame with 1 mm washers), applying one known
mutation per case and writing the expected changes from the mutation
itself, never from running the diff. The case format, scoring rules and
categories are in `docs/SPEC.md` (Phase 2, part B2).

```bash
diffforge eval --synthetic 200 --seed 0 --sweep   # into eval_cases/, about 0.14 s a case
diffforge eval path/to/cases                      # score existing case folders
```

### Before the fixes: seed 0, 200 cases, 195 passed

| kind | expected | reported | hits | precision | recall |
|---|---:|---:|---:|---:|---:|
| added | 25 | 25 | 25 | 1.000 | 1.000 |
| removed | 25 | 25 | 25 | 1.000 | 1.000 |
| moved | 63 | 63 | 63 | 1.000 | 1.000 |
| geometry_changed | 25 | 35 | 25 | 0.714 | 1.000 |
| renamed | 34 | 34 | 34 | 1.000 | 1.000 |
| material_changed | 13 | 13 | 13 | 1.000 | 1.000 |
| **all** | 185 | 195 | 185 | 0.949 | 1.000 |

| measure | value |
|---|---|
| matching accuracy | 1.000 (1841 of 1841 pairs right, 0 wrong pairs) |
| false-change rate, zero-change cases | 0.091 (5 of 55) |
| ambiguity rate, cases with an ambiguous record | 0.000 (0 of 200) |
| largest error in a reported move distance | 6.1e-11 mm |
| largest error in a reported rotation | 2.9e-11 ° |

Every category passed all its cases except `reexport_inch` (7 of 12).
The confusion table had nothing off the diagonal except 10
`geometry_changed` records where no change was expected.

Move sweep: one part moved by a fixed distance, four trials per
distance.

| move (mm) | 1e-5 | 1e-4 | 3e-4 | 6e-4 | 9e-4 | 1.1e-3 | 1.5e-3 | 3e-3 | 0.01 | 0.1 | 1 | 10 | 100 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| detected | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 3 |

### After the fixes: seed 0 again, and seed 1

Seed 1 had never been run before these numbers were taken. It uses the
same generator and categories with different random parts, distances and
directions; it includes 2 inch re-exports of the frame and a rail moved
1000 mm, the cases behind the two failures.

| measure | seed 0 before | seed 0 after | seed 1 |
|---|---:|---:|---:|
| cases passed | 195 of 200 | 200 of 200 | 200 of 200 |
| records expected / reported / hits | 185 / 195 / 185 | 185 / 185 / 185 | 190 / 190 / 190 |
| precision, all records | 0.949 | 1.000 | 1.000 |
| recall, all records | 1.000 | 1.000 | 1.000 |
| `geometry_changed` precision | 0.714 (25 of 35) | 1.000 (25 of 25) | 1.000 (25 of 25) |
| matching accuracy | 1.000 (1841 pairs) | 1.000 (1841 pairs) | 1.000 (1834 pairs) |
| false-change rate | 0.091 (5 of 55) | 0.000 (0 of 55) | 0.000 (0 of 53) |
| ambiguity rate | 0.000 | 0.000 | 0.000 |
| sweep trials detected at 1000 mm | 3 of 4 | 4 of 4 | 4 of 4 |
| smallest move always detected | 1.1e-3 mm, up to 100 mm | 1.1e-3 mm | 1.1e-3 mm |
| largest move distance error | 6.1e-11 mm | 4.4e-10 mm | 8.8e-11 mm |
| largest rotation error | 2.9e-11 ° | 2.9e-11 ° | 3.3e-11 ° |

In both runs after the fixes every kind has precision and recall 1.000,
every category passes all its cases, and the confusion table has nothing
off the diagonal. The largest seed-0 distance error grew because the
1000 mm trial that was missed before is now measured.

CI runs the first 20 cases of seed 0 and fails if precision or recall
drops below 1 or the false-change rate rises above 0, the numbers that
run achieves now. The gate guards against regressions; it is not a target
the thresholds were tuned to.

### Failure modes

Fixed:

- **Square-section bars changed shape on an inch re-export.** All 5
  inch re-exports of the frame failed, each with a false
  `geometry_changed` on both 400 x 30 x 30 rails: all 10 unexpected
  records in the first run. A bar with a square section has two equal
  principal moments, so its box dimensions depend on an arbitrary axis
  choice within the tied plane (35.57 mm in the mm file, 42.12 mm in the
  inch file for the same rail). The matcher already skipped box
  dimensions and centroid offset for such parts; the check that decides
  `geometry_changed` now skips them too. The cross bars (30 x 170 x 30,
  also square in section) had the same exposure but their axes happened
  to land the same way in both files; a test covers both.
- **A very large move of one of two identical parts was ambiguous.** A
  rail moved 1000 mm was reported as two `ambiguous` records instead of
  a move: the other pairing moves the parts about 1019.8 mm in total
  instead of 1000 mm, but divided by the assembly size that 20 mm
  difference fell inside AMBIGUITY_MARGIN. Pairings of identical parts
  are now compared by total displacement in mm against a new constant,
  AMBIGUITY_DISPLACEMENT_MM = 1e-3 mm, a placeholder set to the move
  threshold until calibration. Pairings that really are tied (two
  identical parts turned 90° about their midpoint) are still ambiguous,
  and so are the swapped near-duplicate shims.

Remaining:

- **Moves under 1e-3 mm are not reported**, by design (MOVE_TOL_MM).
- **No synthetic case creates a real tie**, so a 0.000 ambiguity rate
  says the matcher raises no false ties here, not that it finds true
  ones. Ties are covered by unit tests only, and
  AMBIGUITY_DISPLACEMENT_MM is not measured by this harness.
- **Only OCC-to-OCC noise.** Every case is written and read by
  OpenCascade, so these numbers say nothing about Fusion or Onshape
  exports, where face splitting and axis noise are expected.
- **Not a diff failure, but a limit on what can be tested:** CadQuery
  2.8 writes no material for a shape built with a boolean (a hole, a
  cut, a fused bolt head). Material swaps are only generated on parts
  whose material reaches the file.

## Limitations

- Moves of reshaped parts use the definition frame. When a part's shape
  changed, its centroid and principal axes move with the geometry, so the
  move is measured on the part's placement as exported instead. That
  assumes the edit kept the part's definition frame, which holds within
  one CAD tool but not across exporters. The changelog marks these moves
  with "compared by definition frame".
- Thresholds are placeholders until calibration. The matching cutoff, the
  ambiguity margin, and the descriptor tolerances were set while looking
  at the test fixtures. Passing tests are not evidence of accuracy. The
  calibration harness exists, but the built-in set is written and read
  by OpenCascade only, so it measures OCC-only noise; thresholds will be
  set from Fusion and Onshape re-exports.
- Merge conflicts on any restructure. A branch that flattens or regroups
  subassemblies can't be merged yet, even if the other branch did not
  touch those parts.
- A criss-cross history (two branches that merged each other) has more
  than one merge base. Merge refuses it rather than pick one.
- The interference check finds candidates with boxes, so it only looks
  at pairs whose boxes overlap in the merge. Those are intersected
  exactly, on the merge and on each branch where their boxes overlap
  too, and a pair is reported only when the merge shares more volume
  than either branch. Parts that only touch, or a bolt in its hole, give
  no warning. Each pair whose boxes overlap costs an exact boolean
  intersection, which is fine for tens of parts but will be slow for
  large assemblies.
- Tree hashes are only comparable within one machine. The same file can
  hash differently on another platform, because float results land on
  different sides of a quantization step. The diff and matcher are what
  compare across machines.
- No native CAD regeneration. The output is a changelog, and later a
  merged assembly manifest, never a regenerated native CAD file.
- Cylinder radii are compared as sets of distinct values, not hole by
  hole. Material changes show only when the STEP file carries material
  data.
- When a subassembly's parts moved differently, its own move is taken
  from its exported placement, which another exporter may put elsewhere.
  The changelog flags these moves.
- A subassembly wrapped in a new subassembly that holds nothing else (or
  unwrapped) can't be told apart from its wrapper by the parts they
  hold. DiffForge does not guess: it reports one ambiguous line listing
  both candidates, and no restructured line. The same wrapped file
  compared with itself still reports no changes.
