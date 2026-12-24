"""Read-only HTTP API over one repository, for the viewer (Phase 2, part C1).

    diffforge serve [--port 8000]

Every route is a GET. The server reads commits, trees, parts and refs and
never writes them; the only file it writes is its own mesh cache.
Wherever a commit is named, a branch name or a unique commit id prefix is
accepted, as in the CLI.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI, HTTPException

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
