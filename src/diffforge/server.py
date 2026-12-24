"""Read-only HTTP API over one repository, for the viewer (Phase 2, part C1).

    diffforge serve [--port 8000]

Every route is a GET. The server reads commits, trees, parts and refs and
never writes them; the only file it writes is its own mesh cache. When
the viewer has been built (web/dist), it is served at /, next to the API.
Wherever a commit is named, a branch name or a unique commit id prefix is
accepted, as in the CLI.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles

from diffforge.diff import diff
from diffforge.match import leaves, world_transforms
from diffforge.mesh import cached_mesh
from diffforge.model import ChangeRecord, Commit, Tree
from diffforge.report import changelog
from diffforge.store import Repo
from diffforge.view import color_kind, instance_changes, touched

HEX = re.compile(r"[0-9a-fA-F]+")
# A PartRecord's fingerprint_id: a sha256. Checked before the id is used
# in a file name, so no request can reach outside the object store.
PART_REF = re.compile(r"[0-9a-f]{64}")
# The built viewer (cd web && npm run build), from the source checkout.
WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


def create_app(path: str | Path, web_dist: Path | None = WEB_DIST) -> FastAPI:
    """The API for the repository at `path` (the directory holding .diffforge).

    If `web_dist` holds a built viewer it is served at /; the API routes
    are registered first, so /api is never shadowed by a file.
    """
    repo = Repo(path)
    app = FastAPI(title="DiffForge", description="Read-only API over a DiffForge repository.")

    @app.get("/api/branches")
    def branches() -> dict:
        """Branch names with their tip commits, and the current branch."""
        return {
            "current": repo.current_branch(),
            "branches": [{"name": name, "commit": repo.resolve(name)} for name in repo.branches()],
        }

    @app.get("/api/log")
    def log() -> dict:
        """Every commit on any branch with its parents, children first, for a history graph."""
        tips = _branch_tips(repo)
        return {"commits": [commit_json(c, tips[c.id]) for c in repo.history()]}

    @app.get("/api/commits/{rev}")
    def commit(rev: str) -> dict:
        """One commit and every instance in its tree."""
        found = repo.read_commit(resolve(repo, rev))
        return {**commit_json(found, _branch_tips(repo)[found.id]), "instances": instances_json(repo.read_tree(found.tree))}

    @app.get("/api/diff")
    def changes(a: str, b: str) -> dict:
        """The ChangeRecords from a to b, and every instance on both sides with the kind to color it by."""
        id_a, id_b = resolve(repo, a), resolve(repo, b)
        tree_a = repo.read_tree(repo.read_commit(id_a).tree)
        tree_b = repo.read_tree(repo.read_commit(id_b).tree)
        records = diff(repo, id_a, id_b)
        before, after = instance_changes(records, tree_a, tree_b)
        return {
            "a": id_a,
            "b": id_b,
            "records": [
                {"kind": r.kind, "before_ref": r.before_ref, "after_ref": r.after_ref, "detail": r.detail} for r in records
            ],
            "before": _with_kinds(instances_json(tree_a), before),
            "after": _with_kinds(instances_json(tree_b), after),
            "changelog": changelog_json(records, repo, id_a, id_b, tree_a, tree_b),
        }

    @app.get("/api/parts/{part_ref}/mesh")
    def mesh(part_ref: str) -> Response:
        """A stored part's triangle mesh in its canonical frame: place it with an instance's pose."""
        if not PART_REF.fullmatch(part_ref):
            raise HTTPException(404, f"no part {part_ref}")
        try:
            repo.read_part(part_ref)
        except (FileNotFoundError, KeyError) as error:
            # KeyError: the id names a commit, tree or node, which has no part fields.
            raise HTTPException(404, f"no part {part_ref}") from error
        return Response(cached_mesh(repo, part_ref), media_type="application/json")

    if web_dist is not None and (web_dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dist, html=True), name="viewer")
    return app


def resolve(repo: Repo, rev: str) -> str:
    """The full commit id for a branch name or unique prefix, or an HTTP error.

    404 when nothing matches. A hex prefix that resolve() refuses matches
    several commits, which is the caller's mistake to fix: 400.
    """
    try:
        return repo.resolve(rev)
    except KeyError as error:
        raise HTTPException(404, error.args[0]) from error
    except ValueError as error:
        raise HTTPException(400 if HEX.fullmatch(rev) else 404, error.args[0]) from error


def _branch_tips(repo: Repo) -> dict[str, list[str]]:
    """Branch names per tip commit id, so the graph can label tips."""
    tips = defaultdict(list)
    for name in repo.branches():
        tips[repo.resolve(name)].append(name)
    return tips


def commit_json(commit: Commit, branches: list[str]) -> dict:
    return {
        "id": commit.id,
        "tree": commit.tree,
        "parents": list(commit.parents),
        "author": commit.author,
        "timestamp": commit.timestamp,
        "message": commit.message,
        "branches": branches,
    }


def instances_json(tree: Tree) -> list[dict]:
    """Every node of a tree, depth-first, with its pose in world coordinates (mm).

    A part's pose places its canonical (principal-axis) frame, which is
    the frame its mesh is served in: world transform x node frame, so a
    part shared by exports drawn along different axes still lands right.
    A subassembly's pose is its world transform.
    """
    world = world_transforms(tree.nodes)
    out = []
    for node in tree.nodes:
        pose = world[node.instance_id] if node.frame is None else world[node.instance_id] @ np.array(node.frame)
        out.append(
            {
                "id": node.instance_id,
                "name": node.name,
                "parent": node.parent,
                "part_ref": node.part_ref,
                "material": node.material,
                "pose": pose.tolist(),
            }
        )
    return out


def changelog_json(records: list[ChangeRecord], repo: Repo, a: str, b: str, tree_a: Tree, tree_b: Tree) -> dict:
    """The text report's summary and lines, each line with the instances its records touch on each side."""
    log = changelog(records, leaves(repo, a), leaves(repo, b))
    sections = []
    for section in log.sections:
        lines = []
        for line in section.lines:
            before: set[int] = set()
            after: set[int] = set()
            for record in line.records:
                touched_before, touched_after = touched(record, tree_a, tree_b)
                before |= touched_before
                after |= touched_after
            lines.append({"text": line.text, "before": sorted(before), "after": sorted(after)})
        sections.append({"kind": section.kind, "heading": section.heading, "lines": lines})
    return {"summary": log.summary, "sections": sections}


def _with_kinds(instances: list[dict], changes: dict[int, set[str]]) -> list[dict]:
    """Instances with `changes` (every record kind touching them, sorted) and the color `kind`."""
    out = []
    for instance in instances:
        found = changes.get(instance["id"], set())
        out.append({**instance, "kind": color_kind(found), "changes": sorted(found)})
    return out
