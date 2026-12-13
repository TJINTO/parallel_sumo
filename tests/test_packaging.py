from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest


def test_wheel_includes_map_view(tmp_path):
    pytest.importorskip("wheel")
    project = Path(__file__).resolve().parents[1]
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(project / name, tmp_path / name)
    shutil.copytree(
        project / "src", tmp_path / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps", ".", "-w", "dist"],
        cwd=tmp_path, check=True, capture_output=True, timeout=60,
    )
    with ZipFile(next((tmp_path / "dist").glob("*.whl"))) as wheel:
        assert "parallel_sumo_open/map.view.xml" in wheel.namelist()
