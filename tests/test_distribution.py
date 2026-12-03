"""Verify distribution boundaries and imports from an installed wheel."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def _run(code, *, cwd, env=None):
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=cwd, env=env,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_distribution_contains_only_public_source_and_runs_without_checkout(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "MANIFEST.in", "README.md"):
        shutil.copy2(ROOT / name, source / name)
    for name in ("utility", "tests"):
        shutil.copytree(
            ROOT / name, source / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    # Unrelated local files must stay out of both distribution formats.
    private = source / "local_notes"
    private.mkdir()
    (private / "notes.txt").write_text("local-only sentinel", encoding="utf-8")
    _run(
        "import setuptools.build_meta as backend; "
        "backend.build_wheel('dist'); backend.build_sdist('dist')",
        cwd=source,
    )

    expected_modules = {
        path.relative_to(source).as_posix()
        for path in (source / "utility").rglob("*.py")
    }
    assert all(not Path(name).name.startswith("test_") for name in expected_modules)
    assert all(Path(name).parent.as_posix() in {
        "utility", "utility/methods", "utility/experiments"
    } for name in expected_modules)

    wheel = next((source / "dist").glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert {name for name in names if name.startswith("utility/")} == expected_modules
        assert all(name.startswith("utility/") or ".dist-info/" in name for name in names)

    sdist = next((source / "dist").glob("*.tar.gz"))
    with tarfile.open(sdist) as archive:
        paths = [Path(member.name).parts[1:] for member in archive.getmembers() if member.isfile()]
        assert paths
        for parts in paths:
            assert parts[0] in {
                "utility", "tests", "README.md", "pyproject.toml", "MANIFEST.in",
                "PKG-INFO", "setup.cfg", "multi_target_scaling.egg-info",
            }, parts
            if parts[0] == "utility":
                assert Path(*parts).as_posix() in expected_modules | {
                    "utility/README.md", "utility/methods/README.md",
                    "utility/experiments/README.md",
                }
        assert any(parts[0] == "tests" for parts in paths)

    installed = tmp_path / "installed"
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-compile",
         "--no-index", "--target", str(installed), str(wheel)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    env = os.environ.copy()
    env["PYTHONPATH"] = str(installed)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["INSTALLED_UTILITY_ROOT"] = str(installed)
    _run(
        """
import importlib
import importlib.metadata
import os
from pathlib import Path
import pkgutil
import numpy as np
import utility
from utility.methods import tscp_prediction, unscaled_prediction
from utility.experiments import fit_point_model, predict_absolute_residuals
from sklearn.linear_model import LinearRegression

installed = Path(os.environ['INSTALLED_UTILITY_ROOT']).resolve()
assert Path(utility.__file__).resolve().is_relative_to(installed)
for module in pkgutil.walk_packages(utility.__path__, prefix='utility.'):
    imported = importlib.import_module(module.name)
    assert Path(imported.__file__).resolve().is_relative_to(installed)
assert importlib.metadata.version('multi-target-scaling') == '0.1.0'
scores = np.array([[.1, .2], [.2, .1], [.3, .4], [.4, .3], [.5, .6]])
assert unscaled_prediction(scores, alpha=.4).upper.shape == (2,)
assert tscp_prediction(scores, alpha=.4).upper.shape == (2,)
x = np.arange(12, dtype=float).reshape(6, 2)
y = np.column_stack((x[:, 0] + 1, 2 * x[:, 1]))
fitted = fit_point_model(x, y, estimator=LinearRegression())
predictions, residuals = predict_absolute_residuals(fitted, x, y)
assert predictions.shape == residuals.shape == y.shape
assert np.max(residuals) < 1e-10
""",
        cwd=tmp_path, env=env,
    )
