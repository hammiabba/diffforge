"""Every committed STEP fixture is reproduced byte for byte by its generator.

Each generator runs in a fresh process, as it would from the command line:
OCC numbers assembly usage occurrences with a counter that lives for the
whole process, so a file's bytes depend on what the same process wrote
before it. Running in-process after other exports would give other ids.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
GENERATORS = ["make_parts", "make_drive_plate", "make_diff_cases", "make_match_cases", "make_subassembly_cases"]
# Exported from Fusion 360, not generated.
NOT_GENERATED = {"test-part-fusion.step"}


def _regenerate(module: str, root: Path) -> Path:
    """Run `module` against copies of the generator scripts under `root`; return its output dir."""
    out = root / "fixtures"
    out.mkdir()
    for script in FIXTURES.glob("*.py"):
        shutil.copy(script, out / script.name)
    env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.run([sys.executable, "-m", f"fixtures.{module}"], cwd=root, env=env, check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory) -> dict[str, Path]:
    return {module: _regenerate(module, tmp_path_factory.mktemp(module)) for module in GENERATORS}


@pytest.mark.parametrize("module", GENERATORS)
def test_generator_reproduces_committed_files(module, regenerated):
    written = sorted(regenerated[module].glob("*.step"))
    assert written, f"{module} wrote no STEP files"
    for path in written:
        committed = FIXTURES / path.name
        assert committed.exists(), f"{path.name} is generated but not committed"
        assert path.read_bytes() == committed.read_bytes(), f"{path.name} differs from the committed file"


def test_every_committed_step_file_has_a_generator(regenerated):
    generated = {p.name for out in regenerated.values() for p in out.glob("*.step")}
    committed = {p.name for p in FIXTURES.glob("*.step")}
    assert committed - generated == NOT_GENERATED
