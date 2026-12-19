"""Checks on the repository itself."""

import runpy
import shutil
import subprocess

import pytest
from dotenv import dotenv_values

from trading_desk.core.config import ROOT, Keys


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def test_no_private_files_are_tracked():
    r = git("ls-files")
    if r.returncode:
        pytest.skip("not a git checkout")
    private = [
        f
        for f in r.stdout.splitlines()
        if f in {".env", "BACKLOG.md", "docs/skills.md"}
        or f.startswith(("data/", "mlruns/"))
        or f.endswith((".sqlite", ".pyc"))
    ]
    assert private == []


@pytest.mark.parametrize("path", [".env", "data/bars.parquet", "mlruns/0", "live.sqlite", "BACKLOG.md"])
def test_private_paths_are_ignored(path):
    if git("rev-parse").returncode:
        pytest.skip("not a git checkout")
    assert git("check-ignore", "--no-index", "-q", path).returncode == 0


def test_no_source_file_is_ignored():
    if git("rev-parse").returncode:
        pytest.skip("not a git checkout")
    files = [str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")]
    assert files
    assert git("check-ignore", "--no-index", *files).stdout == ""


def test_env_example_lists_every_key_without_values():
    example = dotenv_values(ROOT / ".env.example")
    assert set(example) == {name.upper() for name in Keys.model_fields}
    assert not any(example.values())


def test_the_diagram_is_up_to_date(tmp_path):
    script = shutil.copy(ROOT / "docs/gen_architecture.py", tmp_path)
    runpy.run_path(str(script))
    fresh = (tmp_path / "architecture.svg").read_text(encoding="utf-8")
    assert fresh == (ROOT / "docs/architecture.svg").read_text(encoding="utf-8")
