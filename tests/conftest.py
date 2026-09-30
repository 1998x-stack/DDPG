"""Shared pytest fixtures, markers, and helpers for the DDPG test suite.

Test categorization is defined by *directory location*, and every collected
test is tagged automatically with the matching marker:

    tests/unit/        -> ``unit``        (fast, isolated components)
    tests/integration/ -> ``integration`` (cross-component collaboration)
    tests/regression/  -> ``regression``  (locked-in behavior / reproducibility)
    tests/e2e/         -> ``e2e``         (full CLI pipeline, real subprocess)

Markers are registered in ``pyproject.toml`` so ``pytest -m`` works and no
unknown-marker warnings are emitted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ddpg.config import Config

# Path fragment -> pytest marker applied to every test collected under it.
_DIR_MARKERS: dict[str, str] = {
    "tests/unit": "unit",
    "tests/integration": "integration",
    "tests/regression": "regression",
    "tests/e2e": "e2e",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-tag each test with the marker for the directory it lives in."""
    for item in items:
        path_str = str(item.path).replace("\\", "/")
        for fragment, marker in _DIR_MARKERS.items():
            if f"/{fragment}/" in f"/{path_str}/":
                item.add_marker(getattr(pytest.mark, marker))
                break


@pytest.fixture
def tiny_cfg() -> Config:
    """A minimal Config that keeps integration/regression runs fast."""
    return Config(
        hidden_sizes=[8],
        capacity=256,
        batch_size=8,
        gamma=0.99,
        actor_lr=1e-3,
        critic_lr=1e-3,
        tau=1e-2,
        iterations=3,
        episodes=2,
        seed=42,
        print_interval=1,
        device="cpu",
    )


@pytest.fixture
def tmp_project(tmp_path, monkeypatch) -> Path:
    """Redirect the working directory to a temp dir for artifact-writing tests.

    Artifacts are written relative to ``os.getcwd()`` (``data/``, ``figures/``,
    ``logs/``), so this keeps the real repo tree clean.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path