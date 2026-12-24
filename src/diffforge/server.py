"""Read-only HTTP API over one repository, for the viewer (Phase 2, part C1).

    diffforge serve [--port 8000]

Every route is a GET. The server reads commits, trees, parts and refs and
never writes them; the only file it writes is its own mesh cache.
Wherever a commit is named, a branch name or a unique commit id prefix is
accepted, as in the CLI.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException

from diffforge.match import world_transforms
from diffforge.model import Commit, Tree
from diffforge.store import Repo

HEX = re.compile(r"[0-9a-fA-F]+")


def create_app(path: str | Path) -> FastAPI:
    """The API for the repository at `path` (the directory holding .diffforge)."""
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
