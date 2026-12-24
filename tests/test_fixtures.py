"""Every committed STEP fixture is reproduced by its generator.

On the platform the fixtures were generated on (step_header.GENERATED_ON)
the comparison is byte for byte. On any other platform the C math library
can round differently in the last bit, so there the files are compared as
STEP tokens: strings, entity references and punctuation exactly, numbers
within STEP_NUMBER_TOL. Line breaks are ignored, since OCC wraps lines by
length and a number printed with more digits moves the break.

Each generator runs in a fresh process, as it would from the command line:
OCC numbers assembly usage occurrences with a counter that lives for the
whole process, so a file's bytes depend on what the same process wrote
before it. Running in-process after other exports would give other ids.
"""

import difflib
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fixtures.step_header import GENERATED_ON

FIXTURES = Path(__file__).parent / "fixtures"
GENERATORS = [
    "make_parts",
    "make_drive_plate",
    "make_diff_cases",
    "make_match_cases",
    "make_subassembly_cases",
    "make_merge_cases",
    "make_interference_cases",
    "make_calibration_set",
]
# Exported from Fusion 360, not generated.
NOT_GENERATED = {"test-part-fusion.step"}

# Relative and absolute (mm for lengths). Cross-platform differences seen
# so far are about 1e-16 on values that are zero, and the last printed digit.
STEP_NUMBER_TOL = 1e-12
SAME_PLATFORM = f"{platform.system()} {platform.machine()}" == GENERATED_ON

_TOKEN = re.compile(
    r"'(?:[^']|'')*'"  # string, '' escapes a quote
    r"|#\d+"  # entity reference
    r"|[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?"  # number
    r"|[A-Za-z_][A-Za-z0-9_]*"  # keyword
    r"|\S"  # punctuation
)
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?")


def _regenerate(module: str, root: Path) -> Path:
    """Run `module` against copies of the generator scripts under `root`; return its output dir."""
    out = root / "fixtures"
    out.mkdir()
    for script in FIXTURES.glob("*.py"):
        shutil.copy(script, out / script.name)
    env = {**os.environ, "PYTHONPATH": str(root)}
    subprocess.run([sys.executable, "-m", f"fixtures.{module}"], cwd=root, env=env, check=True, capture_output=True)
    return out


def _same_tokens(a: Path, b: Path) -> bool:
    tokens_a, tokens_b = _TOKEN.findall(a.read_text()), _TOKEN.findall(b.read_text())
    if len(tokens_a) != len(tokens_b):
        return False
    for x, y in zip(tokens_a, tokens_b):
        if x == y:
            continue
        if not (_NUMBER.fullmatch(x) and _NUMBER.fullmatch(y)):
            return False
        if not math.isclose(float(x), float(y), rel_tol=STEP_NUMBER_TOL, abs_tol=STEP_NUMBER_TOL):
            return False
    return True


def test_same_tokens_ignores_last_bit_noise_and_line_breaks(tmp_path):
    a, b, c = tmp_path / "a.step", tmp_path / "b.step", tmp_path / "c.step"
    a.write_text("#1 = CARTESIAN_POINT('',(2.7,8.6E-17,\n  40.));\n")
    b.write_text("#1 = CARTESIAN_POINT('',(2.7,1.3E-16,40.));\n")
    c.write_text("#1 = CARTESIAN_POINT('',(2.7,1.E-03,40.));\n")
    assert _same_tokens(a, b)
    assert not _same_tokens(a, c)
    c.write_text("#2 = CARTESIAN_POINT('',(2.7,8.6E-17,40.));\n")
    assert not _same_tokens(a, c)


def _first_differences(committed: Path, regenerated: Path, limit: int = 12) -> str:
    lines = difflib.unified_diff(
        committed.read_text().splitlines(), regenerated.read_text().splitlines(), "committed", "regenerated", n=0, lineterm=""
    )
    return "\n".join(list(lines)[:limit])


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory) -> dict[str, Path]:
    return {module: _regenerate(module, tmp_path_factory.mktemp(module)) for module in GENERATORS}


def _outputs(out: Path) -> list[Path]:
    """Everything a generator wrote, relative to its fixtures dir."""
    return sorted(
        p.relative_to(out)
        for p in out.rglob("*")
        if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts
    )


@pytest.mark.parametrize("module", GENERATORS)
def test_generator_reproduces_committed_files(module, regenerated):
    out = regenerated[module]
    written = _outputs(out)
    assert written, f"{module} wrote nothing"
    for name in written:
        path, committed = out / name, FIXTURES / name
        assert committed.exists(), f"{name} is generated but not committed"
        same = path.read_bytes() == committed.read_bytes() if SAME_PLATFORM else _same_tokens(committed, path)
        if not same:
            pytest.fail(f"{name} differs from the committed file:\n{_first_differences(committed, path)}")


def test_every_committed_step_file_has_a_generator(regenerated):
    generated = {str(p) for out in regenerated.values() for p in _outputs(out) if p.suffix == ".step"}
    committed = {str(p.relative_to(FIXTURES)) for p in FIXTURES.rglob("*.step")}
    assert committed - generated == NOT_GENERATED
