# Git for CAD: Semantic Version Control for Assemblies

*Working title: DiffForge (name TBD)*

## One-liner

Git-style version control for CAD assemblies exchanged as neutral files
(STEP from suppliers, mixed-vendor teams): content-addressed part storage,
semantic diffs that report what actually changed ("bracket modified,
volume +4.1 cm³; motor mount moved 3.2mm; 2 bolts added"), branching, and
three-way merge with conflict detection. Built for the case where no vendor
database exists to tell you which part is which.

## The problem, accurately stated

Software teams branch, diff, and merge. Engineering teams mostly use PDM
systems (Autodesk Vault, SolidWorks PDM) built on locking: check a file out
and nobody else can touch it. No branches, no meaningful diff, just "file
changed."

Autodesk knows this gap well because they tried to close it. Fusion 360
shipped Branch & Merge as a preview in early 2017, pitched as bringing
Git-like functionality to Fusion projects. The preview only tracked
file-level changes, not changes to components inside a file. Users were
given until July 15 to merge branches back to master, and non-master
branches were removed when the preview ended. Onshape, cloud-native with a
database-backed feature tree, does have branching and merging today, but
only inside Onshape. GrabCAD Workbench, the old file-based "GitHub for
CAD," shut down June 1, 2023.

So the honest framing is not "nobody has this." Branching and merging for
CAD is a proven desire and a proven hard problem: Autodesk previewed it at
the file level and pulled it. The answers that exist today sit at other
layers (see prior art): item-level PLM branching, and two-revision STEP
diff tools that can ride on Git pull requests. This project builds the
layer none of those claim: part-identity matching across versions of a
neutral assembly, with three-way merge on top of it and measured matching
accuracy.

## Prior art (checked Dec 21–22, 2026; do not claim an empty space)

- **Cascadia PLM** (open source, AGPL): every engineering change order is a
  branch, merged on release; Git-style branches, commits, and tags over
  parts, BOMs, documents, and CAD files. Branching at the change-order and
  item level, not geometry identity matching inside an exported assembly.
- **Draftwright STEP diff** (with Specify and the quiddity feature
  recognizer): compares two revisions of a STEP part or assembly and
  reports changes in engineering terms (hole resized, pattern changed,
  fillet added) with a 3D view. Runs as a GitHub action on every pull
  request, so paired with Git it already gives commits, branches, and
  semantic diff review. Even the cylindrical-face stretch goal has prior
  art here. What it does not do: three-way merge, or report measured
  identity-matching accuracy across assembly revisions. quiddity marks a
  feature match "ambiguous" when more than one candidate fits instead of
  guessing; DiffForge borrows that idea (see matching).
- **Onshape**: real branching and merging, but only inside its own
  database-backed platform.

Differentiation that survives: part-identity matching across neutral
assembly revisions + three-way merge with conflict detection, with
precision/recall measured against ground truth and cross-kernel
re-exports. Pitch that, not "Git for CAD doesn't exist."

## Framing decision: neutral exports, not Fusion-native

For Fusion-native data, APS's Manufacturing Data Model API already exposes
persistent component IDs, physical properties (mass, volume, density, area,
bounding box), and version history. Identity matching, the hardest problem
here, is already solved by Autodesk for their own format. Building on that
would be easier and much less impressive.

So **STEP is the main path, not a fallback.** Geometry is read with
OpenCascade (CadQuery + OCP from pip; pythonocc-core is effectively
conda-only and a known time sink), which gives real B-rep access. APS is
used for the Viewer (visual diff), which still needs a Model Derivative
translation of the STEP file to SVF. Model Derivative is not relied on for
geometry data like inertia tensors or face/edge counts.

Assemblies must be read with **STEPCAFControl_Reader + an XDE (XCAF)
document**, not the basic STEPControl_Reader, which flattens everything.
XCAF preserves the assembly tree, instance transforms, part names, and
material/color data. Getting this wrong corrupts the data model from day 1.

## Start here: Phase 1 build order

Goal: STEP ingestion → descriptors → Hungarian matching → text semantic
diff, demoable by the first week of January 2027. Build in this order; each
step ends with something runnable and a test.

1. **Repo + environment (day 1).** New GitHub repo,
   `python3.12 -m venv .venv` (never the system python3, which is 3.15
   and has no OCP wheels), then `pip install cadquery==2.8.0
   cadquery-ocp==7.9.3.1.1 scipy pytest`. README with the one-liner and the
   2017-preview framing. CI running pytest from the first commit.
2. **Ingestion (days 1–3).** `load_assembly(path)` via
   STEPCAFControl_Reader + XCAF → tree of instances (name, transform,
   shape), all lengths normalized to mm at read time (D2). Tests: a
   CadQuery-generated assembly like the Dec 21 go/no-go one (named parts,
   four identical bolts, one subassembly) loads with correct names and
   transforms, and identical parts share one definition; its inch export
   loads with the same geometry and transforms as the mm export (the
   descriptor-level check follows in step 3); the Fusion test part loads as
   one instance with correct geometry. The Fusion part's name is not
   asserted: Fusion exports an unsaved design as "(Unsaved)".
3. **Descriptors (days 3–5).** Per part, in the principal-axis frame:
   volume, area, OBB dims, centroid, inertia eigenvalues, handedness sign
   (D3), face/edge counts (weak signal), cylindrical radii (cheap to
   collect now; hole-level reporting stays a stretch goal).
   - Frame: origin at the centroid, axes are the inertia eigenvectors in
     ascending eigenvalue order, each axis pointed so the third moment
     along it is positive. With the origin at the centroid, "centroid in
     the principal frame" would always be zero, so the centroid
     descriptor is the centroid's offset from the OBB centre, in that
     frame.
   - GProp stops at second-order moments, so the third moments are
     integrated over a fine boundary triangulation. They only fix axis
     signs and detect symmetry; every other value is exact B-rep math.
   - If two eigenvalues are nearly equal (cylinder, cube) or a third
     moment is nearly zero (part symmetric along that axis), the frame
     can't be fixed: `axes_ambiguous` is set and handedness is unknown,
     never guessed. A skew that is set but small puts handedness in a
     dead band (`handedness_weak`, unknown; see D3). A separate `inertia_degenerate` flag marks the
     eigenvalue tie, where OBB dims and centroid offset depend on an
     arbitrary axis choice. Unknown handedness is never reported as a
     change.

   Tests: Fusion vs CadQuery test parts produce matching descriptor
   vectors (the first cross-kernel measurement as a regression test); a
   45°-rotated copy also matches; a mirrored L-bracket matches on everything except
   handedness; a cylinder is flagged ambiguous with unknown handedness;
   the inch and mm drive_plate exports match per part.
4. **Manifest + content addressing (days 5–7).** Commit / Tree /
   AssemblyNode / PartRecord per the schema below. Fingerprint = descriptor
   vector; hash only as exact-match fast path, tolerance comparison for
   real decisions. Identical parts stored once. Python API only (no CLI
   yet): `Repo.init(path)`, `repo.commit(step_path, message)`,
   `repo.log()`, `repo.read_commit(id)`, plus `read_tree`, `read_part`
   and `read_shape`.
   - Every hash is sha256 over canonical JSON (sorted keys, no
     whitespace). Hashed payloads contain no floats: descriptors are
     quantized to 8 significant-digit strings (finer than the comparison
     tolerance, so equal keys always mean a tolerance match), transforms
     to integer multiples of 1e-9 (rotation) and 1e-6 mm (translation).
     Stored objects keep the raw floats.
   - PartRecord key = hash of the quantized geometry descriptors only.
     On a key miss, existing PartRecords are searched with the
     tolerance comparison and a match is reused instead of storing a
     near-duplicate. Geometry is stored as BRepTools ASCII (fixed format
     version, no triangulation), addressed by the sha256 of its bytes.
   - Tree: one node object per instance, addressed by a Merkle hash over
     part_ref, name, quantized transform, material (name and whether a
     density is given), quantized canonical frame and the sorted child
     hashes, so export order doesn't change it. The tree object lists the
     sorted root node hashes; `Commit.tree` is its hash.
   - Objects are written once, read-only, and never modified. When an
     address comes from a quantized hash, the first raw values written
     are kept and noise below the quantum in later commits is dropped.
   - Tolerance reuse means the first-written PartRecord wins: a part
     that matches an existing record within tolerance takes that
     record's fingerprint_id, not its own key. So the same file can get
     a different tree hash in two repositories with different history.
     Tree hashes are an exact-match fast path within one repository,
     never evidence that two exports are the same; that question is the
     matcher's (step 5).
   - Node and tree hashes can also differ across platforms for the same
     file: float results from OCC and numpy can land on different sides
     of a quantization step on another machine, which changes the node
     hash, the root order, and so the depth-first instance ids. Tree
     hashes are only comparable within one machine. Across machines the
     diff and the matcher do the comparison, and nothing user-facing may
     depend on instance-id order (the changelog sorts its lines).
   - Layout: `.diffforge/objects/<hash>.json|.brep`,
     `.diffforge/refs/heads/main`, `.diffforge/HEAD` (Phase 2 generalizes
     this to one ref per branch, see below). Author defaults to
     git config; the clock is injectable so tests are reproducible.

   Tests: committing the same file twice yields the same **tree** hash
   but different commit IDs; reverting to an earlier state reuses the old
   tree hash under a new commit ID; four identical bolts give one
   PartRecord and four nodes; committing the inch re-export after the mm
   one adds zero PartRecords (the "zero changes" diff test moves to step
   5, where diffs exist); reordered children keep the tree hash; stored
   BREP reloads with the same volume; committing never modifies an
   existing object.
5. **Matcher + classification (week 2).** Similarity scoring over
   descriptors (name and position as hints, never truth), Hungarian
   assignment on a cost matrix padded with dummy rows/columns at a
   maximum cost (D1), classify unchanged / moved / modified / renamed /
   ambiguous; pairs matched to a dummy = added/removed. Identical
   instances matched by position first (minimum total displacement).
   Output is a list of per-attribute change records (D6).
   - Input: the leaf instances of two commits, each with its world pose
     (world transform x the node's canonical frame; the position used
     below is the pose's translation, the world centroid) and its
     PartRecord descriptors.
   - Pair cost (weights are placeholders until calibration, D5):
     `W_DESCRIPTOR * descriptor_cost + W_POSITION * min(1, distance /
     assembly_size) + W_NAME * names_differ (+ MIRROR_COST)`, with
     W_DESCRIPTOR = 1, W_POSITION = 0.5, W_NAME = 0.05.
     - descriptor_cost: weighted mean over volume, area, inertia
       eigenvalues, OBB dims (weight 1 each), centroid offset and
       cylinder radii (0.5 each), face and edge counts (0.1 each). A
       field that passes the `mismatches()` tolerance scores 0;
       otherwise it scores its largest relative difference, capped at 1.
       The centroid offset is scaled by the part's largest OBB dim,
       since it sits near zero. Cylinder radii compare as sets of
       distinct radii (Jaccard distance), not one entry per face. OBB
       dims and centroid are skipped when either part is
       `inertia_degenerate`.
     - Handedness: unknown never counts; both known and opposite adds
       MIRROR_COST = 1, above any dummy cost, so a mirror pair is never
       matched.
     - distance: between world centroids; assembly_size is the diagonal
       of the box around all world centroids of both commits, or the
       largest part dimension if that is bigger.
     - names_differ: 1 if both names are meaningful and differ. Empty
       and purely numeric names (OCC's entity-number fallback) carry no
       weight.
   - Identical instances first: leaves with the same part_ref on both
     sides are paired by minimum total world-centroid displacement,
     ignoring names; leftovers join the global assignment (D1).
   - Ambiguity: a chosen pair is not trusted, and is reported in
     `ambiguous` instead of `matched`, if an alternative costs at most
     AMBIGUITY_MARGIN = 0.01 (placeholder) more than the pick. The
     alternatives are swapping partners with another chosen pair, or
     giving the partner up for an unmatched part. When every instance in
     the chosen and the alternative pairs is the same PartRecord, the
     pairings are compared by total world-centroid displacement in mm
     instead: ambiguous if the alternative moves the parts at most
     AMBIGUITY_DISPLACEMENT_MM = 1e-3 mm (placeholder, the move
     threshold) more in total. The name hint never counts, so a pure
     rename of identical parts is never ambiguous. Comparing in mm, not
     as normalized cost, was a fix found by the evaluation: one of two
     identical rails moved 1000 mm had a pairing 20 mm worse, which
     divided by the assembly size fell inside AMBIGUITY_MARGIN. Other
     alternatives use the full formula against AMBIGUITY_MARGIN, with
     any leg between two instances of the same PartRecord costed on the
     position term only.
   - Part A (built): matched, removed, added and ambiguous pairs, with
     the tests below except the demo pair and the classification
     records, which are part B.
   - Part B, `diff(repo, commit_a, commit_b)`: one ChangeRecord per
     changed attribute of each matched pair, plus added and removed.
     Tolerances are placeholders until calibration (D5). Subassembly
     roll-up was added in Phase 2 part A (see that section).
     - moved: translation above MOVE_TOL_MM = 1e-3 or rotation above
       ROTATION_TOL_DEG = 1e-2. If the shape is unchanged, the
       canonical world poses are compared, ignoring rotations the
       part's symmetry hides. If the shape changed, the centroid and
       principal axes move with the geometry (a bigger off-centre hole
       shifts the centroid; a taller block can reorder its axes), so
       the placements of the definition frame are compared instead.
       Limitation: that assumes an edited part keeps its definition
       frame, true within one CAD tool but not guaranteed across
       exporters. The record's `basis` says which comparison was used
       ("canonical_pose" or "definition_frame"), so a report can flag
       moves that rest on that assumption.
     - geometry_changed: the descriptors differ beyond the
       `mismatches()` tolerance on any field other than face and edge
       counts, which never decide "changed" on their own. Like the
       matcher, `mismatches()` skips OBB dims and centroid offset when
       either part is `inertia_degenerate` (found by the evaluation: a
       square-section rail's box measured 35.57 mm across in the mm file
       and 42.12 mm in the inch file). The PartRecord tolerance reuse
       of step 4 uses the same comparison.
     - renamed: names differ and both are meaningful (not empty, not
       purely numeric).
     - material_changed: the material name or whether a density is
       given differs.
     - ambiguous: one record per matcher-ambiguous pair, listing every
       candidate on both sides. An untrusted pick gets no attribute
       records.

   Tests: ground-truth demo pair (hole Ø6→Ø8, bolt moved 5mm, washer removed, nut
   added, all parts renamed) → exactly geometry_changed (radius 3
   removed, 4 added), moved, removed, added, and one renamed record per
   matched part, nothing else; same commit vs itself and mm vs inch →
   zero records; a part moved and reshaped → two records; a part
   rotated 30° in place → moved with rotation ≈ 30 and distance ≈ 0; a
   cylinder spun about its own axis → zero records; a material swap →
   one material_changed; identical bolts with names swapped → renamed
   only, nothing ambiguous; bolt pattern
   with nothing moved → zero reported moves; one part deleted and an
   unrelated part added → one removed + one added, never one "modified";
   left bracket swapped for right bracket → reported as a change.
6. **Text diff report + demo (end of week 2).** Human-readable changelog
   from two commits; record the 90-second demo. This is the MVP.

## Phase 2, part A: branches and subassembly roll-up

Built on the Phase 1 store and diff. Not in part A: the APS Viewer,
calibration (D5), merge.

- **Refs.** Each branch is a file `refs/heads/<name>` holding its tip
  commit id. `HEAD` is a symbolic ref, `ref: refs/heads/<name>`, naming
  the current branch; it never holds a commit id. A new repository is on
  `main`, which has no ref file until its first commit. `commit()`
  writes the new commit with the current tip as its parent and advances
  the current branch. Ref files are replaced by an atomic rename.
- **Branch API.** `branch(name, at=None)` creates a ref at `at` (a
  commit id prefix or branch name; default the current tip) without
  switching; it refuses an existing name and a branch with no commits.
  `branches()` lists names with a ref; `switch(name)` repoints HEAD and
  refuses a missing branch. Commits come from STEP files, not from a
  working copy, so switching changes nothing but HEAD. A branch name is
  a plain file name: letters, digits, `.`, `_`, `-`, no slash, not
  starting with `.` or `-`.
- **Revisions.** Anywhere a commit is named (`resolve`, `log`, the CLI),
  a branch name or a unique commit id prefix is accepted. A branch name
  wins over a commit prefix spelled the same way, as in Git.
  `log(branch=None)` follows first parents from that tip (default: the
  current branch), so after a merge it shows the branch merged into.
- **Merge base.** `merge_base(a, b)` is the nearest common ancestor in
  the commit DAG, walking all parents: the common ancestors that are not
  an ancestor of another common ancestor. A commit is its own ancestor,
  so on a linear history the older commit is the base. Unrelated
  histories give None. A criss-cross history can have several nearest
  ancestors; that raises instead of picking one, because a three-way
  merge result would depend on the pick. Merge refuses such histories
  (Phase 3).
- **CLI.** `diffforge branch` lists branches with `*` on the current
  one; `diffforge branch <name>` creates one at the current tip;
  `diffforge switch <name>`; `log [rev]` and `diff <a> <b>` take branch
  names or commit id prefixes.
- **Subassembly matching (D4).** Subassemblies (every node without a
  part_ref, roots included) are matched across commits by the leaves
  they hold, never by name. Each is reduced to the trusted matched
  leaves anywhere below it (ambiguous picks don't count), mapped into
  B's ids; pair cost is 1 - Jaccard overlap, solved with the D1 padded
  assignment so a pair is kept only when the overlap is above
  MIN_SUBASSEMBLY_OVERLAP = 0.5. A subassembly with no matched leaves
  matches nothing.
  - Ties: subassemblies on one side that hold the same matched leaves
    are always nested (a wrapper with nothing else in it), so overlap
    can't tell them apart. They are matched as one chain, outermost
    first by nesting depth. Chains of equal length pair outermost to
    outermost, so an unchanged wrapped file diffed against itself still
    gives zero records. A chain that gained or lost a level (a wrapper
    added or removed), or a chain with a rival partner at the same
    overlap, has no pick the structure supports; instance-id order
    would decide, and it differs between platforms. Such a tie is left
    unmatched and reported as one `ambiguous` record listing every
    candidate subassembly on both sides, and leaves whose parent is in
    the tie get no restructured record.
- **restructured.** A matched leaf is regrouped when its parent in B is
  not the partner of its parent in A: moved into another subassembly,
  out to the top level, or its subassembly dissolved or newly created
  (flattened vs grouped exports). One record per (parent before, parent
  after) grouping, not per leaf; refs are the two parents' instance
  ids. Leaves keep their world-coordinate match, so a pure hierarchy
  change gives no moved or geometry records.
  The changelog prints one line per record ("bracket, motor: regrouped
  from motor_mount into rig"), and the summary counts the regrouped
  parts as touched, not unchanged.
- **Subassembly renamed.** A matched subassembly (roots included) whose
  name differs, both names meaningful, gives one renamed record, as a
  part does. Its refs are the two subassemblies' instance ids and its
  detail adds subassembly: {name, parts_before, parts_after} (every leaf
  below it on each side). Names never decide the subassembly match, so a
  rename is reported, not mistaken for a removal and an addition. The
  changelog prints "drive_mount (subassembly, 2 parts): renamed from
  motor_mount", and the summary does not count the parts as touched.
- **Moved roll-up (D4).** Matched subassemblies are walked from the top
  down, nested by A's tree. Each subassembly and each matched leaf is
  judged against the reference motion: the move of the nearest enclosing
  subassembly that was reported as moved, or no motion at the top, so a
  part on its own is judged in world coordinates exactly as in Phase 1.
  A leaf belongs to the deepest matched subassembly that holds it on
  both sides; a regrouped leaf is judged at the level that still holds
  it.
  - A part "fits" a world motion M when M applied to its before pose
    lands within MOVE_TOL_MM and ROTATION_TOL_DEG of its after pose,
    using the same comparison as a leaf move (canonical pose with
    symmetry discounted, or definition frame if reshaped).
  - A subassembly with at least two matched parts that all fit one
    motion (tried in order: the reference, the subassembly's own
    placement change, each part's placement and pose change) gives one
    moved record if that motion differs from the reference, and nothing
    below it does. basis = "parts".
  - Otherwise, if some of its parts fit its own placement change, that
    is its move (basis = "subassembly_frame"), and each part that did
    not follow is reported relative to it. If none fit, the placement
    change moved nothing visible and is not reported, so a re-export
    that only moves a subassembly's origin is not a move.
  - A subassembly with one matched part is not rolled up; the part is
    reported on its own.
  - A subassembly's distance is that of the mean world centroid of its
    matched parts; its rotation is the angle of the motion's rotation.
    For a move relative to a parent subassembly, the direction is given
    in the parent's axes after the change (so "+X" is the parent's X)
    and `relative_to` names the parent.
  - Limitation: when parts disagree, the subassembly's move rests on its
    exported placement, which another exporter may put elsewhere.
  - The changelog prints "motor_mount (subassembly, 2 parts): moved
    12.0 mm +Y" and "bracket: moved 3.0 mm +X relative to motor_mount";
    a "subassembly_frame" move is flagged, and the subassembly's parts
    count as touched in the summary.

## Phase 2, part B1: calibration harness

Measures descriptor noise so D5 thresholds can be set from data. B1
measures and suggests; it changes no threshold constant. Setting them is
a later part, from real Fusion and Onshape exports.

- **Input.** A folder of STEP files named `<part>-<source>.step`
  (`bracket-fusion.step`, `bracket-onshape.step`). Files with the same
  part are the same physical part from different exporters or settings.
  The part is everything before the last `-`, so sources contain no `-`.
  Each file holds exactly one part, read with the XCAF loader (mm, D2)
  and described as in step 3, with its world pose (world transform x
  canonical frame).
- **Known motions.** An optional `placements.json` maps a file stem to
  the 4x4 world motion (mm) of that copy relative to the others, for
  copies rotated or moved on purpose. Unlisted files did not move. A key
  with no matching file is an error.
- **Measurements.** For every pair of files, each geometry field
  (`GEOMETRY_FIELDS`) gives an absolute difference in the field's units
  and a relative one: the largest per-component difference over the
  larger magnitude. Exceptions: the centroid offset is divided by the
  larger part's largest OBB dim, since it sits near zero; cylinder radii
  compare as sets (Hausdorff distance between the radius lists, infinite
  when only one side has cylinders); OBB dims and centroid are not
  measured when either part is `inertia_degenerate`; handedness is 1 when
  both are known and differ, not measured when either is unknown, and
  only measured within a part. Same-part pairs also give the pose
  difference after removing the known motions (a's pose carried by
  motion_b x motion_a⁻¹): translation in mm (relative: over the largest
  OBB dim) and rotation in degrees, discounting what a's symmetry hides,
  as in the diff.
- **CSV.** One row per measurement, columns in this order (new columns
  only ever go at the end): `kind` (`same_part` or `different_part`),
  `field`, `part_a`, `source_a`, `part_b`, `source_b`, `abs_diff`,
  `rel_diff`, `note`. Values carry every digit; a value that was not
  measured is an empty cell with the reason in `note`.
- **Report.** Per field, on its scale (relative, except the two pose
  fields, which are absolute because their tolerances are): max and
  99th-percentile same-part noise (an observed value, not interpolated),
  the minimum different-part distance and which two files gave it, and
  the gap = distance / noise. Flags: noise reaching the distance, a
  proposed tolerance reaching it, and exports of one part disagreeing on
  handedness. Proposed tolerance = 3 x max noise, at least 1e-9 relative
  and 1e-7 absolute (OCC's confusion tolerance, in the field's units);
  printed as a suggestion with the constants in use. The distance is per
  field: a field that alone can't separate two parts is reported as such,
  even if other fields do.
- **CLI.** `diffforge calibrate <dir> [--csv path]` prints the report and
  writes the CSV (default `calibration.csv`). It needs no repository.
- **Built-in set.** `tests/fixtures/make_calibration_set.py` writes five
  parts (filleted bracket, chamfered shaft with keyway, revolved pulley,
  M5 washer, 300 mm housing), each as the reference AP214 mm export, in
  inches, as AP242, with the geometry rotated and moved, placed by an
  assembly transform, and as a round trip (written, read, written).
  This is OCC writing and OCC reading, so it measures OCC-only noise:
  on the first run under 1e-10 relative in every descriptor field, about
  ten orders of magnitude below the closest different parts, and pose
  noise under 1e-12 mm and 2e-9 degrees. It proves the harness
  works, not what the thresholds should be. Fusion and Onshape exports
  of these parts, in the same folder layout, are what will set them.
  It was built before any threshold was set from it and must not be
  adjusted to make thresholds pass (see Evaluation).
- Measured on the way: the 6 mm keyway does not break the shaft's
  inertia tie (EIGEN_GAP_TOL), so the shaft is `inertia_degenerate` like
  the pulley and washer, and its box and centroid are not compared.

## Phase 2, part B2: evaluation harness

Measures how often `diff()` reports what really changed, against cases
whose changes are known. Like B1 it measures and changes no threshold:
thresholds tuned to these cases would make the numbers meaningless (see
Evaluation).

- **Case format.** A folder with `a.step`, `b.step` and `expected.json`:
  `{id, category, changes: [{kind, before, after, detail}], pairs}`.
  `id` defaults to the folder name; other top-level keys are kept as
  case info (the sweep's `sweep_mm`). Parts are named by instance name,
  since instance ids only mean something within one commit, so names
  must be unique on each side; a repeated name makes the case an error,
  not a score. `before` and `after` are the names in a and b (null for an
  added or removed part); a subassembly record uses the subassembly's
  names. `detail` maps a flat key to `{value, tol}`: moved
  `distance_mm`, `rotation_deg`; geometry_changed `radii_removed`,
  `radii_added` (distinct radii, as in the record), `volume_delta`;
  material_changed `material_before`, `material_after`. Numbers compare
  with the absolute `tol`, lists element by element after sorting,
  strings and null exactly. `pairs` is optional: the leaves of a and b
  that are the same part, `[[name in a, name in b], ...]`.
- **Running.** Each case gets its own scratch repository, because within
  one repository a part takes the PartRecord of an earlier part that
  matches it within tolerance, which would couple cases. a and b are
  committed and compared with `compare()`; records are turned into names
  through each commit's tree, and the matcher's trusted pairs (ambiguous
  picks excluded) are the reported pairing. A case that can't be read is
  counted and listed as an error, not scored.
- **Scoring.** A reported record is a hit when its kind and both names
  equal an expected record's; each record counts once. Per kind and over
  all records: precision = hits / reported, recall = hits / expected.
  Confusion table, expected kind against reported kind: hits on the
  diagonal; a miss and a leftover reported record sharing a part name
  are one off-diagonal entry; the rest pair with `none`. Detail is
  checked on hits only; its error is the absolute difference (the
  largest over list elements; infinite when missing, null or of another
  length), and an error over `tol` fails the case while the hit still
  counts. Matching accuracy = true pairs the matcher made as trusted /
  all true pairs; pairs it made that are not true are counted as wrong
  pairs. False-change rate = zero-change cases with any record / all
  zero-change cases. Ambiguity rate = cases with an ambiguous record /
  cases run. A case passes with no miss, no extra record, every detail
  within tolerance, and its pairs exactly right.
- **Generator** (`tests/eval/make_cases.py`). Three base assemblies:
  `plate` (a 160 mm plate, four identical bolts, an L bracket, a spacer,
  a block, a cover with one hole), `rig` (a plate, two bolts, a
  `motor_mount` subassembly turned 30° holding a clip bracket and a
  motor, a lid with one hole, a standoff) and `frame` (400 mm across:
  identical rails and cross bars, a `sensor_mount` subassembly turned
  90°, a deck, three 1 mm washers, two pins). Categories, in turn:
  - `move`: one part, 0.1 to 50 mm (log-uniform) in a random direction.
  - `small_move`: 1.5 to 20 times 1e-3 mm, just above MOVE_TOL_MM.
  - `rotate`: a chiral part, 5° to 175° about a random axis through its
    centroid: moved, distance 0, that angle.
  - `hole_radius`: the one through hole of a part, diameter 0.5 to 3 mm
    larger or smaller: geometry_changed with the old and new radius and
    the volume change.
  - `add`, `remove`: a new pin, nut or washer; any part.
  - `material`: a new material name, only on parts whose material
    survives the export (below).
  - `rename`: one or two parts.
  - `identical_reordered`: identical parts written in another order,
    half the time with names moved between them; renamed for each moved
    name, pairs by position.
  - `mirror_swap`: a chiral part replaced in place by its mirror image:
    removed + added (D3).
  - `symmetric`: a turn the part's symmetry hides (a round part about
    its axis, a box 180° about one of its axes, the holed plate 180°
    about the axis its hole lies on): zero changes.
  - `subassembly_move`: one moved record for the subassembly (D4).
  - `move_reshape`: a box stretched along one axis and moved: moved and
    geometry_changed.
  - `reexport_inch`, `reexport_ap242`, `reexport_order`: the same model
    in inches, as AP242, or with its parts written in another order:
    zero changes.

  Case k of seed s uses numpy's generator seeded with (s, k) and
  category k mod 16, so the 20-case CI run is the start of the 200-case
  run. Expected changes and pairs come from the mutation, never from
  running diff; the generator imports nothing from `diffforge` (a test
  checks), and tests check the ground truth against the built geometry
  (displacement of the world centroid, rotation angle, the symmetric
  turn leaving no volume over). Detail tolerances (1e-6 mm distance,
  1e-4° rotation, 1e-6 mm radius, 1e-3 mm³ volume) score how exactly
  values are reported; they are not diff thresholds.
- **Materials.** CadQuery 2.8 writes no material on a shape built with a
  boolean (a hole, a cut, a fused bolt head), so the generator gives
  materials only to boxes, cylinders and washers that have a definition
  of their own, and a test checks every base's materials survive the
  round trip. Found on the first run, when a material swap on a holed
  part was in neither file; it is the only change made to the
  generator after running it, and it changed what the files contain,
  not what diff is expected to report.
- **Sweep.** One part of a random base moved by each of 1e-5 to 1000 mm
  (14 distances, four trials each, random part and direction). Reported
  per distance: trials detected and the largest distance error, and the
  smallest distance from which every trial, at it and every larger
  distance, was detected.
- **Cache.** Cases are generated at evaluation time into a cache folder
  (default `eval_cases/`, not committed). `expected.json` is written
  last, and a case whose `expected.json` already matches is not
  rewritten.
- **CLI.** `diffforge eval [cases_dir] [--synthetic N] [--seed S]
  [--sweep] [--csv path] [--fail-under-precision P]
  [--fail-under-recall R] [--max-false-change-rate F]`. Without
  `--synthetic` it scores every case folder in `cases_dir`. It prints a
  markdown summary, every failing case with what was expected, what was
  reported and what went wrong, and writes one CSV row per case (default
  `eval.csv`). Failing cases are measurements and do not change the exit
  code. Synthetic cases need a source checkout, since the generator
  lives with the test fixtures. CI runs `--synthetic 20 --seed 0
  --fail-under-precision 1 --fail-under-recall 1
  --max-false-change-rate 0`: the numbers that run achieved after the
  two fixes the first full run led to (see Evaluation in the README).
- **Regression gate.** The three limits are opt-in: overall precision
  and recall at least P and R, false-change rate at most F. A run that
  falls short of any exits with 1 and says which on stderr, after the
  full report. A measure that could not be computed fails a limit set on
  it, and so does any case that could not run. The limits are the
  numbers a known-good run achieved, so the gate catches regressions; it
  is not a target, and the thresholds are never tuned to meet it.

## Phase 3, part A: three-way merge

Merges another branch into the current one at the attribute level (D6).
Not in part A: one-sided restructures (they conflict, see below), the
interference check, the APS Viewer, FastAPI.

- **Store.** `write_tree(nodes, roots)` stores a tree built in memory
  (AssemblyNodes indexed by instance_id, children by id, every part_ref
  already stored) and returns its hash; writing a tree read back from
  the store gives the same hash and writes nothing new.
  `commit_merge(tree, other, message)` commits a stored tree with
  parents [current tip, other], in that order, and advances the current
  branch, so `log()` still follows the branch merged into.
  `fast_forward(rev)` moves the current branch to `rev` and refuses
  unless the current tip is an ancestor of it.
- **Fixtures.** `tests/fixtures/make_merge_cases.py` builds a base and
  variants, each the base with a set of named changes (bracket moved,
  bracket reshaped, plate renamed, pin longer, pin material, washer
  removed or moved, bolt added). The expected result of a clean merge is
  itself a variant (the union of both branches' changes), so a merged
  commit is checked by diffing it against that export: zero records.
- **Combining.** `three_way(repo, base, ours, theirs)` diffs base -> ours
  and base -> theirs and combines the records per base instance and per
  attribute (moved, geometry_changed, renamed, material_changed):
  - changed on one side only: applied;
  - changed on both sides to the same value: applied once, from ours.
    Same value means: two moves put the base part in the same place
    (canonical poses, symmetry discounted, within MOVE_TOL_MM and
    ROTATION_TOL_DEG); two reshapes give parts whose descriptors pass
    `mismatches()` apart from face and edge counts; names and materials
    are equal;
  - changed on both sides to different values: a conflict;
  - removed on one side and changed on the other: a conflict (kind
    `removed`, delete/modify);
  - removed on one side, untouched or removed on the other: removed.
- **Building the merged tree.** A copy of the base. A changed node gets a
  new local transform, relative to its base parent, that puts it where
  the change says in world terms:
  - a move is the side's motion beyond its reference (the side's motion
    of the nearest base ancestor it moved, identity if none), applied to
    the base placement. So a part moved on one branch keeps following
    its subassembly if the other branch moves that;
  - a reshape takes part_ref, canonical frame and definition-frame
    placement from the side that made it (placement with that side's
    enclosing moves taken out, since the parents apply them);
  - moved on one side and reshaped on the other: the move is applied to
    the reshaped part's placement;
  - names and materials come from the side that changed them.
  With any conflict, no tree is built.
- **Subassemblies.** A rolled-up subassembly move (D4) applies at the
  subassembly node, from the record's `motion` beyond the side's
  reference, and its children follow. The same move on both sides
  (every base part under it lands in the same place) applies once;
  different moves conflict. A subassembly moved on one side whose parts
  were all removed on the other is one delete/modify conflict on the
  subassembly. A move of an enclosing subassembly is not a change to the
  parts inside, so a part removed on one side whose subassembly moved on
  the other is simply removed. A subassembly left with no children is
  dropped. A subassembly rename merges like a part rename: one side's
  rename applies, the same name on both applies once, two different names
  conflict (kind `renamed`), and a rename on one side with all the
  subassembly's parts removed on the other is a delete/modify conflict.
  No change on either side is dropped without a conflict.
- **Additions (D6).** Each side's added leaves are put in base terms (the
  side's moves of the subassembly they hang on taken out). Then:
  - Identical parts (descriptors pass `mismatches()` apart from face and
    edge counts) are the same addition only if their world poses match:
    canonical poses within MOVE_TOL_MM and ROTATION_TOL_DEG, symmetry
    discounted. Such a pair is added once, from ours, if it has no other
    differences (the diff's per-pair records: name, material), and is a
    conflict (kind `added`) if it has. A pair is taken only when neither
    part coincides with another addition.
  - The rest are matched, ours' against theirs', with the step 5 matcher.
    A matched or ambiguous pair of identical parts is in two different
    places (coincident ones were taken above), so both are added: the
    same bolt in two different holes is two bolts. A pair of different
    shapes, or an ambiguous pick of one, is the same addition made
    differently: a conflict (kind `added`, with the differences).
    Unmatched additions are all added.
  - An added leaf hangs on the base subassembly its side's parent
    matches; new subassemblies between (an added group) are created with
    it, with the side's local transforms. The node hung on the base
    subassembly gets a local transform that puts it where the side has
    it, so it follows whatever move the merged subassembly ends up with.
- **What cannot be identified.** An ambiguous record on either side is a
  conflict (kind `ambiguous`; records listing the same candidates are
  one conflict). Every base instance it lists, and for a subassembly tie
  the parts the tied subassemblies hold, is left out of the rest of the
  merge, as is every addition it lists as a candidate. A restructured
  record on either side is a conflict (kind `restructured`) for the
  parts it regroups. Merging a one-sided restructure is later work.
- **History.** `merge(repo, theirs)` merges a branch or commit into the
  current branch. base = `merge_base(ours, theirs)`. Several nearest
  bases (criss-cross) or none (unrelated histories): refused with a
  message, nothing written. base = theirs: "already up to date". base =
  ours: fast-forward, no merge commit. Otherwise three-way: a clean
  merge writes the tree and a commit with parents [ours, theirs] and the
  message "Merge <theirs> into <current branch>"; with conflicts nothing
  is written (no tree, no commit) and the conflicts are returned.
- **Conflict report.** `render_conflicts()` prints one block per
  conflict: the part (base name; for an addition, ours' name; a
  subassembly is marked as one), what conflicts, then each side's
  records in the changelog's wording ("moved 5.0 mm +X", "removed",
  "renamed to deck"), and for an addition how theirs' part differs from
  ours'. Blocks are sorted so the text does not depend on instance-id
  order.
- **CLI.** `diffforge merge <branch>` merges a branch (or commit id
  prefix) into the current branch and prints "Already up to date.",
  "Fast-forward <branch> to <id>", or the merge commit as `commit`
  does. With conflicts it prints the conflict report and exits 1; a
  refused merge (criss-cross, unrelated) prints the reason and exits 1.

## Phase 3, part B: consistency, resolution, interference

Built on part A. Not in part B: merging one-sided restructures, the APS
Viewer, FastAPI.

- **Matching consistency.** Before anything is merged, the two diffs
  (base -> ours, base -> theirs) are checked against each other and
  against their own matchings. Both must start from the same base parts
  (instance ids and part_refs). In each, every base part has exactly one
  fate (matched, removed, or a candidate of an ambiguous record), every
  part on that side exactly one claim (matched, added, or an ambiguous
  candidate), and each attribute record's after_ref is the partner the
  matching (or, for a subassembly record, the subassembly matching) gave
  its before_ref. The diff builds all of this from one matching, so a
  failure means a bug or tampered input. Each failure is a conflict of
  kind `inconsistent` with a message naming the part and the
  contradiction ("theirs: pin is matched to base pin and added"), and
  the merge stops there: nothing else is combined and nothing written.
  The conflict report prints it as "matching is inconsistent: <message>".
- **Resolving conflicts.** `merge(repo, theirs, take)` takes a `Take`: a
  default side (`ours` or `theirs`, or none) and a side per part name.
  A conflict is resolved by the side for its part's name (the base name;
  ours' name for an addition), else by the default:
  - an attribute conflict (moved, geometry_changed, renamed,
    material_changed, on a part or a subassembly) applies the winner's
    record;
  - delete/modify: the removing side wins by removing; the changing side
    wins by keeping the part with its changes (for a subassembly, all its
    parts are kept and its move or rename applies);
  - an addition conflict adds the winner's part only.
  Ambiguous, restructured and inconsistent conflicts are not a choice
  between two versions of a part, so taking a side does not settle them
  and they stay conflicts. With any conflict left, nothing is written. A
  part name that resolves no conflict, or that names several conflicting
  parts, is refused before anything is written. A resolved merge commit's
  message is "Merge <theirs> into <branch>", a blank line, "Resolved
  conflicts:", and one sorted line per resolution: "  bracket: moved
  differently on the two branches; took theirs".
- **CLI.** `diffforge merge <branch> [--take ours|theirs] [--take-part
  <name>=ours|theirs ...]`. `--take-part` is repeatable and wins over
  `--take` for its part. A resolved merge prints the commit as `commit`
  does, with the resolution lines; conflicts left over are printed as
  before and the command exits 1.
- **Part boxes (interference stretch goal).** Each placed part gets an
  oriented box from what the descriptors already hold: the principal axes
  of its world pose, centred on the world centroid, half extents OBB dims
  / 2 plus the centroid offset's size on each axis (the offset's sign is
  not kept on weakly fixed axes, and the third axis may be flipped, so
  growing by it holds the true box either way). With tied inertia
  eigenvalues the axes in the tied plane are arbitrary, so the two tied
  half extents become the radius of the circle around them (all three
  for a full tie). Two boxes interfere when the separating axis test (the
  3 + 3 face axes and 9 edge cross products) finds overlap deeper than
  INTERFERENCE_TOL_MM = MOVE_TOL_MM on every axis, so touching faces
  don't count. Boxes are crude: a tilted principal frame (the fixture
  bracket's off-centre hole tilts it 0.8 degrees) makes a part standing
  on another overlap it as boxes.
- **Interference check.** After a clean or resolved merge is committed,
  every pair of placed parts in the merged tree is tested. The merge
  records, for each merged leaf, its instance in ours and in theirs (the
  base part's partners, or the addition it came from). Boxes overlap
  where parts only touch, or where a bolt sits in a clearance hole, so a
  box overlap only selects pairs to intersect exactly
  (`BRepAlgoAPI_Common` on the stored B-reps placed in the world). Every
  pair whose boxes overlap in the merge is intersected. On each branch
  the pair shares 0 when one of the two parts is missing there or their
  boxes do not overlap there, and is intersected exactly otherwise. A
  pair is a warning when its merge volume exceeds the larger branch
  volume by more than INTERFERENCE_MIN_VOLUME_MM3 = 1e-3 (touching parts
  share exactly 0 in the fixtures). So parts that already touched, or
  that one branch put into each other itself, are not reported; the
  merge's own doing is, including a bolt in a hole that the merge pushes
  into the plate (one branch moves the bolt to an empty hole, the other
  fills that hole). Warnings (`MergeResult.interferences`, each naming
  the two parts, the merge volume and the larger branch volume) never
  block or change the commit, and are not conflicts. The CLI prints one
  line per warning after the commit line: "warning: bolt_3 and bracket
  interfere: they share 269.4 mm³ in the merge but overlapped on neither
  branch" when no branch shared volume, else "..., more than the 226.2
  mm³ they share on either branch", and exits 0.

## Phase 2, part C1: viewer backend

A read-only HTTP API over one repository, for the visual diff and history
graph. Not in C1: the frontend (three.js or APS), writing anything
through the API.

- **History.** `Repo.history()` lists every commit reachable from any
  branch, each before its parents (children first, for a graph drawn top
  down). Among commits whose children are all listed, the newest comes
  first by timestamp, then id. Parent links decide the order, never
  timestamps alone, since clocks differ between machines.
- **Server.** `diffforge.server.create_app(path)` builds a FastAPI app over
  the repository at `path`. Every route is a GET under `/api`; there are
  no POST, PUT, PATCH or DELETE routes, so the API cannot write commits or
  refs. JSON throughout.
- **Revisions.** Wherever a route takes a commit, a branch name or a
  unique commit id prefix is accepted, as in the CLI (branch name wins).
  A revision that names nothing gives 404; a hex prefix shared by several
  commits gives 400. Errors are `{"detail": "<message>"}`.
- **GET /api/branches.** `{"current": "main", "branches": [{"name",
  "commit"}]}`, sorted by name, `commit` the full tip id.

- **GET /api/log.** `{"commits": [...]}`, `Repo.history()` order. Each
  commit is `{id, tree, parents, author, timestamp, message, branches}`,
  `branches` naming the branches whose tip it is (empty for most).
- **GET /api/commits/{rev}.** One commit in that shape plus `instances`:
  every node of its tree, depth-first, as `{id, name, parent, part_ref,
  material, pose}`. `id` is the instance_id, stable within the commit
  only. `pose` is a 4x4 world matrix in mm. For a part it places the
  part's canonical frame (world transform x node frame), the frame its
  mesh is served in; for a subassembly (`part_ref` null) it is the world
  transform.
  - Why not the definition frame: a PartRecord can be shared by exports
    that drew the part along different axes, and its stored B-rep is in
    whichever export's coordinates were written first. Only the
    canonical frame is the same for every instance of a PartRecord.

- **Change kind per instance (`view.py`).** The viewer paints one color
  per instance, so the records touching each instance are folded into the
  set of their kinds (`changes`), per side. A record touches its
  before_ref in A and after_ref in B; a moved subassembly also touches
  everything below it, which the roll-up gave no record of its own; an
  ambiguous record touches every candidate on each side; a restructured
  record touches both parents and the regrouped parts. The color `kind`
  is the first of ambiguous, added, removed, geometry_changed, moved,
  material_changed, renamed that the instance has, else unchanged.
  Ambiguous comes first because nothing about an untrusted pick can be
  trusted; restructured is never a color kind, since regrouping moves no
  part in the world, and stays visible in `changes`. This only reads the
  records; it decides nothing about what changed.

- **GET /api/diff?a=&b=.** `{a, b, records, before, after}`. `a` and `b`
  are full commit ids. `records` are the ChangeRecords of `diff(a, b)` in
  its order, each `{kind, before_ref, after_ref, detail}` as in the
  schema. `before` and `after` list every instance of each commit in the
  `/api/commits` shape plus `changes` (sorted record kinds touching it)
  and `kind` (its color kind). A missing parameter gives 422.

- **Part meshes (`mesh.py`).** `tessellate(shape)` meshes a stored B-rep
  with fixed settings, as for the descriptor mesh: linear deflection
  VIEW_MESH_DEFLECTION = 1e-2 of the part's RMS radius (ten times coarser
  than the descriptor mesh, which needs exact third moments), angular
  deflection MESH_ANGLE = 0.1 rad, single-threaded, so the same B-rep
  always gives the same mesh. Vertices and normals are expressed in the
  part's canonical frame, so the mesh's box is the OBB and its centre is
  minus the stored centroid offset. Each face has its own vertices (sharp
  edges); triangles are counter-clockwise from outside and normals point
  out of the solid.
  - Limitation: where the canonical frame is not fixed by the geometry
    (tied inertia eigenvalues, axis signs near zero skew), two exports
    can pick different axes. A part symmetric enough to have such axes
    mostly looks the same either way, but a feature that breaks the
    symmetry only weakly (a hex head on a round bolt) may render turned.

- **GET /api/parts/{part_ref}/mesh.** The PartRecord's mesh as JSON:
  `{part_ref, frame: "canonical", vertices, normals, indices}`, flat
  arrays (x, y, z per vertex and normal, three indices per triangle),
  ready for typed arrays. Vertices are rounded to 1e-4 mm and normals to
  1e-5. To draw an instance, apply its `pose` to this mesh. part_ref
  must be 64 lowercase hex characters naming a stored PartRecord, else
  404 (checked before it is used in a file name).
- **Mesh cache.** Meshes are cached as those JSON bytes in
  `.diffforge/cache/mesh-v1/<part_ref>.json`, written by temp file and
  rename. The cache is derived data outside `objects/`, not part of
  content addressing, and can be deleted at any time; the version in the
  folder name changes whenever the mesh settings or format do. It is the
  only thing the server writes.

- **CLI.** `diffforge serve [--port 8000]` serves the repository in the
  current directory with uvicorn, bound to 127.0.0.1: the API has no
  authentication, so it is not offered to the network.

## Phase 2, part C2: viewer frontend

A browser viewer over the C1 API, in `web/`: React and three.js,
TypeScript, built with Vite. Read-only, like the API. This takes the
three.js path from the tech stack instead of the APS Viewer: the C1 API
already serves OCC tessellations placed by instance poses, so no Model
Derivative translation or dbId mapping is needed. Not in C2: APS, any
writing.

- **Changelog in the diff.** `GET /api/diff` also returns `changelog:
  {summary, sections: [{kind, heading, lines: [{text, before, after}]}]}`:
  exactly the lines of the text report (`diffforge diff`), grouped and
  ordered the same way, built by the same code. `before` and `after` on a
  line are the sorted instance ids its records touch on each side, by
  the same rule as the per-instance `changes`, so a moved subassembly's
  line names its parts and an ambiguous tie names every candidate.
- **Build.** Versions are pinned exactly in `web/package.json` with a
  lockfile. Everything is bundled by `npm run build` into `web/dist`, so
  nothing loads from a CDN at runtime. `web/dist` is built, not committed.
  Pure logic (colors, poses, graph layout, line/part links) is in plain
  modules with vitest tests; components only wire it to React and three.js.
- **Layout.** History graph on the left, 3D view in the centre,
  changelog on the right.
- **Colors (`colors.ts`).** B is the model on screen: every B leaf is
  drawn solid in its color kind's color: added green, moved blue,
  geometry_changed yellow, material_changed orange, ambiguous purple,
  unchanged light grey. renamed keeps the unchanged grey and gets a name
  label (any B leaf whose `changes` include renamed is labelled). From A
  only what is gone or moved away is drawn: a removed leaf in
  semi-transparent red, and a faint blue ghost of any A leaf whose
  `changes` include moved, so a part both moved and reshaped (yellow in
  B) still shows where it was. Both see-through kinds also get an outline
  of their sharp edges (faces meeting at more than 30 degrees) in the
  same color, drawn last without depth testing, so a removed washer under
  a plate or a ghost inside a part stays visible through other geometry.
  The "show unchanged" toggle hides B leaves whose kind is unchanged or
  renamed.
- **History graph (`graph.ts`).** `/api/log` drawn top down, one row per
  commit in log order, with branch names on their tips. Lanes are
  columns waiting for a commit: a commit takes the leftmost lane waiting
  for it (or the leftmost free lane) and hands it to its first parent, so
  a first-parent line stays in one column; a merge's other parents reuse
  a lane already waiting for them or open the leftmost free one. An edge
  runs out of the child into its lane, down it, and into the parent; no
  commit is placed in a lane while an edge waits in it. Clicking two
  commits sets A and B, the one further down the log (older) as A. On
  load, B is the current branch's tip and A its first parent (B itself
  for a root commit).
- **Poses (`pose.ts`).** An instance's `pose` (rows, mm) becomes a
  three.js matrix column by column and is applied to its part's mesh as
  is; the mesh is in the canonical frame the pose places.
- **Meshes (`meshes.ts`).** `/api/parts/{ref}/mesh` is fetched once per
  part_ref and kept in memory, so identical instances cost one request
  and one three.js geometry; a failed fetch is forgotten and retried on
  the next request.
- **3D view (`scene.ts`, `Viewer3D.tsx`).** For the selected pair the
  viewer fetches `/api/diff?a=&b=` and draws, per `colors.ts`, every leaf
  with a look (subassemblies have no mesh). A renamed part's label reads
  "bolt_m5 (was bolt)" and shows only while the part is under the
  pointer or highlighted (its changelog line hovered, or it was clicked),
  so labels never pile up over the model. A thin blue line, drawn over
  everything, joins each ghost's centroid to the part's centroid in B,
  so a small move still reads (a pose's origin is the centroid). A part
  with its own moved record ends at its partner; a part moved only by
  its subassembly ends at the nearest moved subassembly's `motion`
  applied to its centroid. A turn in place draws no line. Z is up, as in
  CAD. Orbit controls; the camera
  fits everything drawn when a new pair loads and on "Fit to view",
  keeping the viewing direction. Translucent parts are drawn after solid
  ones and do not write depth, so a ghost never hides a part. Clicking
  (a press and release less than 4 px apart, so orbiting is not a click)
  picks the nearest solid part under the pointer, else the nearest
  translucent one.
- **Changelog panel (`links.ts`).** The `changelog` of the diff, shown as
  the text report: summary, then each section's heading and lines in
  order ("No changes." when there are none). Parts are keyed by side and
  instance id, since an id is stable within one commit only. Hovering a
  line highlights every part its `before` and `after` name; clicking a
  part in 3D marks every line naming it and scrolls to the first.
- **Serving.** `diffforge serve` also serves the built viewer
  (`web/dist`, found next to the source checkout) at `/`, with the API
  still at `/api`; the API routes are registered first, so no file can
  shadow them. Without a build only the API is served. In development
  `npm run dev` serves the viewer with hot reload and forwards `/api` to
  `diffforge serve` on 127.0.0.1:8000.

## Manifest schema (what a commit stores)

```
Commit
  id            hash(tree, parents, author, timestamp, message)
  tree          root hash of the assembly tree (content only)
  parents       [commit_id]        (1 normally, 2 for merges)
  message, author, timestamp

Tree
  roots         sorted root node hashes; Commit.tree = hash of this

AssemblyNode   (one per instance; part of the tree hash)
  instance_id   stable within the commit only (assigned depth-first on
                read; stored nodes refer to children by node hash)
  part_ref      fingerprint_id -> PartRecord (content-addressed);
                null for subassemblies
  name          as exported
  transform     4x4 relative to parent, raw floats in mm (quantized only
                when hashing); world transform derived on load (D4)
  parent        instance_id | null
  children      [instance_id]
  material      optional, as exported: name, and whether the file gives
                a density. Lives here only, like the name.
  frame         leaf parts only: rigid 4x4 placing the PartRecord's
                canonical frame (oriented principal axes, centroid as
                translation; third axis flipped if needed to keep a
                proper rotation) in this instance's own definition
                coordinates, mm. A PartRecord can be shared by exports
                that drew the part along different axes (the Fusion test
                part has its corner at the origin and runs along Y, its
                CadQuery rebuild is centred and runs along X), so the
                part's world pose is world transform x this frame, never
                anything taken from the shared PartRecord. On axes marked
                ambiguous, orientation about that axis is undefined:
                pose comparison ignores 180° flips about axes whose sign
                is not strongly fixed, and any rotation about the one
                defined axis of a part with two tied moments.

PartRecord     (immutable; geometry only; stored once per unique
               fingerprint, so the same shape in two materials is one
               PartRecord)
  fingerprint_id
  descriptors   volume, surface_area, obb_dims, centroid (offset from
                the OBB centre, principal-axis frame),
                inertia_eigenvalues, handedness (+1, -1 or unknown),
                axes_ambiguous, handedness_weak, inertia_degenerate,
                axis_sign_ambiguous (per axis: skew below the strong
                band, so another export may flip it), face_count,
                edge_count, cylinder_radii
  source_ref    sha256 of the part's stored BREP geometry

ChangeRecord   (diff output; not stored in commits)
  kind          added | removed | moved | geometry_changed | renamed |
                material_changed | restructured | ambiguous
  before_ref    instance_id in commit A | null
  after_ref     instance_id in commit B | null
  detail        per kind:
                added / removed: {name}
                moved: {distance_mm, direction (unit vector, null when
                  the distance is below tolerance), rotation_deg (null
                  when orientation is undefined), basis
                  ("canonical_pose" when the shape is unchanged,
                  "definition_frame" when it changed; for a subassembly
                  "parts" or "subassembly_frame"), relative_to (null for
                  a world move, else {before, after, name} of the parent
                  subassembly whose axes the direction is in), motion
                  (4x4 world motion, after = motion x before: of the
                  canonical pose or the definition frame per basis, for
                  a subassembly the motion its parts fit or its
                  placement change; the total motion, not the part
                  beyond relative_to; for a symmetric part one of the
                  motions that look the same)}; a
                  subassembly move also has subassembly: {name,
                  parts_before, parts_after} and its refs are the
                  subassembly's instance ids
                geometry_changed: {fields, volume_delta, area_delta,
                  cylinder_radii: {removed: [...], added: [...]}}
                  (distinct radii, not face-to-face hole matching)
                renamed: {before, after}; a subassembly rename also
                  has subassembly: {name, parts_before, parts_after} and
                  its refs are the subassembly's instance ids
                material_changed: {before, after}, each {name,
                  has_density}
                ambiguous: {candidates_before, candidates_after}; the
                  refs are the matcher's untrusted pick. For a
                  subassembly tie the candidates are subassemblies,
                  outermost first, the refs are the outermost on each
                  side, and subassembly: {names_before, names_after,
                  parts_before, parts_after} is added
                restructured: {parent_before, parent_after (names, null
                  for a free shape), parts_before, parts_after (leaf
                  instance ids)}; the refs are the parents' instance ids
```

One part can produce several ChangeRecords (moved + geometry_changed).
Diff, merge, and the viewer all work on these records, never on a single
per-part "modified" flag.

Rules:
- A commit ID covers content **and** history, as in Git. Two commits can
  share a tree hash (revert, re-commit); they never share a commit ID.
- PartRecords are content-addressed, so they never change after they are
  written. Anything that varies per instance or per version (names,
  transforms) lives on AssemblyNode.
- Diff, merge, and viewer coloring consume this schema and nothing else.
  Instance identity across commits is *derived* by the matcher, never
  stored as truth.

## Design decisions (added Dec 22, 2026)

Written down now so the schema and Phase 1 code don't block them. Each is
tagged with the phase where it gets built.

- **D1. Matching cutoff (Phase 1, step 5).** Hungarian on a square matrix
  matches everything, so a deleted bracket would get paired with a new
  bolt and reported as "modified." Pad the cost matrix with dummy rows and
  columns at a maximum cost; any real pair costlier than that is treated
  as removed + added. The cutoff value comes from Phase 2 calibration;
  Phase 1 uses a conservative placeholder.
  - Built as: for n parts before and m after, an (n+m) x (m+n) matrix
    with the pair costs top-left, a dummy column per before-part and a
    dummy row per after-part at MAX_PAIR_COST / 2 each, and zeros
    bottom-right. Leaving a pair unmatched costs MAX_PAIR_COST in total,
    so a real pair is kept exactly when it costs less. MAX_PAIR_COST =
    0.6 for now: in the fixtures unrelated parts cost 0.67 or more, and
    a part moved across the whole assembly costs 0.5. Solved with
    `scipy.optimize.linear_sum_assignment`.
- **D2. Units (Phase 1, step 2).** STEP files can be in inches. Normalize
  every length to mm at read time (OCC does this by default; a test with
  an inch file confirms it), or one supplier file makes every part look
  modified.
- **D3. Mirrored parts (Phase 1, step 3).** Left and right versions of a
  part have identical volume, area, and inertia eigenvalues. Add a
  handedness descriptor so a mirror swap is a change, not "unchanged."
  Built as: orient each principal axis so the third moment along it is
  positive, then handedness = sign of the frame's determinant. A part
  with a mirror symmetry (like the Fusion test block) is its own mirror
  image; its frame can't be fixed and its handedness is unknown.
  - The sign test uses a dimensionless skew per axis: third moment /
    (V * sigma³), both sides in mm⁶, so the same bands hold at any part
    size. Below 1e-3 the axis sign is noise (`axes_ambiguous`). From 1e-3
    to 1e-2 the sign is probably right but another export could flip it,
    so handedness is unknown (`handedness_weak`). At 1e-2 or more on all
    three axes, handedness is +1 or -1. Both bounds are placeholders
    until calibration (D5).
  - The mesh for the third moments uses fixed settings: linear
    deflection 1e-3 of the part's RMS radius about its centroid (the
    same for every placement of the part), angular deflection 0.1 rad,
    single-threaded.
- **D4. Subassemblies (schema now; diff roll-up Phase 2; merge Phase 3).**
  - Transforms are stored relative to the parent. If a whole subassembly
    moves, the diff reports one "subassembly moved 5mm" record, not one
    per child part.
  - Different exporters can flatten or regroup the same assembly. Leaf
    parts are matched in world coordinates, so identity survives a
    hierarchy change, and hierarchy changes are reported as their own
    "restructured" record.
- **D5. Relative tolerances (Phase 2, calibration).** A fixed absolute
  tolerance is too strict for a housing and too loose for an M2 washer.
  Each descriptor gets a relative tolerance with an absolute floor, both
  set from measured re-export noise.
- **D6. Attribute-level merge (schema/diff output now; merge Phase 3).**
  - Diffs are lists of per-attribute ChangeRecords (see schema). A part
    moved on branch A and reshaped on branch B is not a conflict; both
    changes apply. Only the same attribute changed differently on both
    branches is a conflict. The same attribute changed identically
    auto-resolves.
  - If both branches add a new part, run the matcher on A's additions
    against B's additions. The same part added at the same place on both
    merges into one instance, not two duplicates; the same part added at
    two different places is two parts.

## What it does

1. **Commit.** Ingest a STEP assembly via OpenCascade, fingerprint every
   part, store parts content-addressed (identical parts stored once), and
   record the assembly as a tree over part instances and their transforms.
2. **Semantic diff.** Compare two commits and produce a readable changelog:
   parts added/removed, moved (distance/direction), modified (volume,
   surface area, OBB deltas), quantities changed, ambiguous matches listed
   as such. Mass and material changes are reported only when the STEP file
   carries material/density data (many don't). Plus a visual diff in the
   APS Viewer: green = added, red = removed, yellow = modified, blue =
   moved.
   - *Stretch sub-feature:* cylindrical-face matching across versions so a
     modified part can report "hole Ø6→Ø8" instead of just "volume
     changed." Draftwright already does feature-level diffs, so this is
     catch-up, not differentiation; keep it a stretch goal.
3. **Branch.** Fork a design thread to explore a variant without touching
   main.
4. **Merge.** Three-way merge at the attribute level (D6). Changes to
   different parts, or to different attributes of the same part (moved on
   one branch, reshaped on the other), merge cleanly. The same attribute
   changed differently on both branches is a conflict, shown with both
   versions. The same attribute changed identically auto-resolves, as in
   Git. Identical additions on both branches merge into one instance.
   - *Named limitation:* disjoint part sets can still conflict physically
     (branch A moves the bracket, branch B adds bolts through the old hole
     position: clean merge, wrong assembly). An interference check after
     merge catches this (built in Phase 3 part B, as warnings): boxes
     find candidate pairs, an exact intersection confirms them.
5. **History.** Version graph UI plus a Git-shaped CLI
   (`init / commit / branch / diff / merge / log`).

## How it works: the hard parts, with known traps

- **Part fingerprinting.** CAD exports are non-deterministic: re-export the
  same part and the bytes, tessellation, and float noise change, so
  identity can't be a file hash. Fingerprint = geometric descriptors
  (volume, surface area, OBB dims, centroid, inertia eigenvalues), with
  face/edge counts as a weak secondary signal. Material is not part of
  the fingerprint; it is an attribute of the instance (AssemblyNode).
  - Trap: quantize-then-hash breaks at bucket edges (9.9999 vs 10.0001 go
    to different buckets, so a pure re-export reads as a change). Fix: hash
    only as a fast exact-match check; real decisions compare descriptor
    vectors with tolerances.
  - Trap: orientation. Bbox and centroid must be computed in the
    principal-axis frame, or a rotated or redrawn part reads as modified
    (seen in the first cross-kernel measurement: the same test part from
    Fusion and from CadQuery, both read with OCC, agreed on volume, area,
    centroid, face/edge counts and hole radius to 4+ decimals and differed
    only in bounding-box axis order, because it was drawn along the other
    axis). Sorting axis-aligned dims only fixes 90° rotations; a part
    rotated 45° gets a different axis-aligned box entirely. That one
    prismatic part does not justify tight thresholds for curved or
    freeform parts. Symmetric parts have ambiguous principal axes, a real
    failure mode to measure.
  - Trap: transforms carry float noise. Quantize them only when they enter
    a hash; store raw values so "moved 3.2mm" stays precise.
  - Trap: different kernels split faces differently (one tool writes a
    cylinder as one periodic face, another as two half faces). Face/edge
    counts can differ across tools on unchanged parts, so they never decide
    identity or "modified" on their own. Volume, area, and inertia are the
    stable signals.
- **Part identity matching across versions.** The core problem: in version
  B, is this the same bolt moved 3mm, a modified bolt, or a new bolt?
  Similarity scoring over descriptors, name, and position, matched
  globally (Hungarian algorithm), then classified unchanged / moved /
  modified / renamed / ambiguous; unmatched = added/removed.
  - Trap: identical instances. Ten identical bolts have identical
    fingerprints, so shape can't tell them apart. Without a
    position-dominant cost for same-fingerprint parts, the matcher reports
    "bolt 3 moved 40mm, bolt 7 moved 40mm" when nothing moved. Identical
    instances are matched by minimum total displacement first; only
    leftovers count as added/removed.
  - Ambiguity: when two or more candidates score within tolerance of each
    other (symmetric parts, near-duplicates), report "ambiguous" instead of
    letting the Hungarian pick silently. Measured as its own category.
  - Three-way merge needs consistent matching base→A and base→B, one more
    place matching errors can spread, so consistency checks are required
    (built in Phase 3 part B: a contradiction stops the merge).
- **Assembly tree hashing.** Merkle-style tree over part instances, as a
  design choice for content identity. Not a performance claim: demo
  assemblies are 10 to 50 parts and mostly flat, so pruning saves nothing
  measurable at this scale.
- **Merge semantics.** Three-way merge over the part graph with explicit
  conflict detection. Scope limit: merge produces a merged assembly
  manifest and conflict report. Regenerating a native CAD file from a
  merge is the genuinely unsolved industry problem and is out of scope.

## Tech stack

- **Geometry:** OpenCascade via CadQuery + OCP (pip). Assemblies read with
  STEPCAFControl_Reader + XCAF document.
- **Engine:** Python for fingerprinting, matching, diff, merge; FastAPI for
  the service layer.
- **Storage:** content-addressed object store (filesystem/SQLite for v1),
  commit/branch refs like Git.
- **Frontend:** React + APS Viewer for visual diff and history graph. The
  Viewer needs a Model Derivative translation (STEP to SVF), and node names
  and structure from that translation may not match what OCC reads, so
  mapping internal part IDs to Viewer dbIds is budgeted as its own task.
  - Fallback: if the mapping stalls, render OCC tessellation directly in
    three.js. That loses the "built on APS" angle, so APS is tried first,
    but it can't block the demo.
- **CLI:** Python, Git-shaped commands.

## Scope and timeline

- **Phase 1, MVP (~2 weeks):** steps 1–6 above.
- **Phase 2 (~2 weeks):** commits/branches storage, visual diff in APS
  Viewer (incl. dbId mapping, three.js fallback if needed), history graph
  UI. Includes **tolerance calibration** as an explicit step: measure
  descriptor noise across re-exports of identical models from Fusion
  (ShapeManager) and Onshape (Parasolid), read with OCC, on prismatic,
  curved, and freeform parts; set matching/classification thresholds from
  the measured noise, not from guesses.
- **Phase 3 (~1 to 2 weeks):** three-way merge + conflict detection,
  interference-check stretch goal, CLI polish, evaluation write-up.

Total: **5 to 6 weeks part-time.**

## Evaluation

- Generate test assemblies with CadQuery; ground truth for known changes
  (moved part, resized hole, added fasteners) comes free from the
  generating script.
- Fixture generators are deterministic: the STEP header (timestamp,
  author, organization) is fixed and each script writes in a fixed order
  in its own process, since OCC numbers assembly occurrences per
  process. On the platform recorded in `step_header.GENERATED_ON` a
  rerun reproduces every committed file byte for byte; elsewhere the C
  math library can differ in the last bit, so the test compares STEP
  tokens with numbers within 1e-12.
- Material changes: first check whether material/density survives the
  CadQuery → STEP → OCC round trip. If not, test material detection only on
  STEP files that carry it, or state it as unsupported.
- Measure against ground truth: precision/recall of change detection,
  identity-matching accuracy, ambiguity rate, false-change rate on pure
  re-exports (target: zero; that's the fingerprinting test).
- Cross-kernel re-exports: the same model from Fusion and Onshape. FreeCAD
  doesn't count, since it runs on the same OCC kernel used to read the
  files. This is where the face-splitting trap shows up, so report it.
- Required cases: identical-instance bolt pattern with nothing moved (zero
  reported moves), identical components modified differently, a part
  rotated 45° with no other change (zero reported modifications), a
  mirror swap (reported as a change), a delete plus an unrelated add (never
  reported as "modified"), an inch export of an unchanged model (zero
  changes), a whole subassembly moved (one record, not N), and the same
  assembly exported with a different hierarchy (parts matched, hierarchy
  reported as restructured).
- Report failure modes (symmetric parts, ambiguous principal axes, heavily
  modified parts) with numbers, not adjectives.
- The harness for all of this is Phase 2, part B2. Its synthetic cases
  are CadQuery parts written and read by OCC, so their numbers say
  nothing about cross-kernel noise. The README keeps the first full run
  (seed 0) as "before", the latest full runs on seed 0 and on a seed not
  used while fixing (seed 1), and which failure modes were fixed and
  which remain.
- Fixes found by the first full run (Dec 26, 2026): `mismatches()` now
  skips OBB dims and centroid for `inertia_degenerate` parts, as the
  matcher did (square-section rails changed shape on inch re-export),
  and identical-instance ambiguity is judged by displacement in mm
  against the new AMBIGUITY_DISPLACEMENT_MM (one of two rails moved
  1000 mm was ambiguous). Both are in step 5. No existing threshold was
  changed; seed 1 was run only after both fixes, as a check that they
  were not fitted to seed 0.
- Phase 1 thresholds and fixtures were tuned together: placeholder
  values (MAX_PAIR_COST, AMBIGUITY_MARGIN, the skew bands) were chosen
  while looking at the fixtures, and some fixtures were adjusted until
  they showed the intended behaviour (for example the stacked shims
  went from 2.5% to 1% apart). Passing Phase 1 tests is therefore not
  evidence of accuracy. Phase 2 evaluation must use fixtures that were
  built before the thresholds were set and never adjusted to make the
  algorithm pass.

## Demo scenario

A gearbox modeled for the project (not team CAD; Formula Electric designs
are internal IP unless the team explicitly approves public use). Branch A:
thicken the bracket, move a mounting hole. Branch B: add two bolts to an
existing bolt pattern. Show each branch's semantic diff, merge cleanly,
then edit the same part differently on both branches and show the conflict
flag. Ninety seconds.

## Risks and honest limitations

- OCC setup and STEP parsing depth are the schedule risks; Phase 1 is
  gated on them.
- Identity matching will fail or report "ambiguous" on some symmetric or
  heavily modified parts. Measured and reported, not hidden.
- Material and mass reporting depend on what the STEP file carries; many
  carry nothing.
- Instances with no name in the STEP file come back named with the STEP
  entity number ('8', '16'), which changes between exports. The loader
  can't tell these from real names, so purely numeric names are treated
  as missing and get no weight in matching (step 5).
- Merge output is a manifest + conflict report, not a regenerated native
  CAD file. Physical interference after a clean merge is a named
  limitation; the box check warns about the crude cases only.
- APS free-tier limits apply to Model Derivative translations; cache them
  and keep demo assemblies small.
