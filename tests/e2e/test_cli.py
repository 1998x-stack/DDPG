"""End-to-end tests: run the real CLI (``python main.py``) in a subprocess and
verify the full pipeline — training, JSON rewards, PNG figure, log file.

These tests are the slowest in the suite (each spawns a fresh Python that loads
PyTorch/Gymnasium); they are tagged ``e2e`` and can be skipped with
``pytest -m "not e2e"``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_PY = REPO_ROOT / "main.py"
PYTHON = sys.executable

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Headless-safe matplotlib + force unbuffered stdout so logs flush reliably.
_SUBPROC_ENV = {**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}


def _main(*args: str, cwd: Path, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PYTHON, str(MAIN_PY), *args],
        cwd=str(cwd),
        env=_SUBPROC_ENV,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,  # exit codes are asserted per-test
    )


@pytest.fixture
def workspace(tmp_path):
    return tmp_path


def test_cli_end_to_end_produces_all_artifacts(workspace):
    ret = _main(
        "--env-name", "Pendulum-v1",
        "--hidden-sizes", "8", "8",
        "--capacity", "256",
        "--batch-size", "8",
        "--iterations", "2",
        "--episodes", "2",
        "--seed", "42",
        cwd=workspace,
    )
    assert ret.returncode == 0, f"stdout:\n{ret.stdout}\nstderr:\n{ret.stderr}"

    tag = "Pendulum_seed42_bs8"
    rewards = workspace / "data" / f"{tag}_rewards.json"
    figure = workspace / "figures" / f"{tag}.png"
    log = workspace / "logs" / f"{tag}.log"

    # --- JSON rewards artifact: {env_name: [per-episode rewards]} ---
    assert rewards.exists(), f"missing {rewards}; got {sorted(workspace.rglob('*'))}"
    payload = json.loads(rewards.read_text())
    assert list(payload) == ["Pendulum-v1"]
    episode_rewards = payload["Pendulum-v1"]
    assert isinstance(episode_rewards, list)
    assert len(episode_rewards) == 2  # matches --episodes 2
    assert all(isinstance(r, float) for r in episode_rewards)

    # --- PNG figure: a real, non-trivial PNG file ---
    assert figure.exists(), f"missing {figure}"
    assert figure.stat().st_size > 0
    assert figure.read_bytes().startswith(PNG_MAGIC)

    # --- Log file: produced by loguru with per-episode progress ---
    assert log.exists() and log.stat().st_size > 0
    assert "Episode 0:" in log.read_text()


def test_cli_reproducible_across_two_subprocess_runs(workspace):
    """The same CLI args must produce byte-identical reward artifacts."""
    args = ("--env-name", "Pendulum-v1", "--batch-size", "8", "--iterations", "1",
            "--episodes", "2", "--seed", "3")
    r1 = _main(*args, cwd=workspace)
    assert r1.returncode == 0
    p1 = workspace / "data" / "Pendulum_seed3_bs8_rewards.json"
    data1 = p1.read_bytes()

    r2 = _main(*args, cwd=workspace)
    assert r2.returncode == 0
    data2 = (workspace / "data" / "Pendulum_seed3_bs8_rewards.json").read_bytes()
    assert data1 == data2


def test_cli_help_lists_every_flag(workspace):
    ret = _main("--help", cwd=workspace)
    assert ret.returncode == 0
    for flag in ("--env-name", "--hidden-sizes", "--capacity", "--batch-size", "--gamma",
                 "--actor-lr", "--critic-lr", "--tau", "--iterations", "--episodes",
                 "--seed", "--device", "--print-interval"):
        assert flag in ret.stdout, f"{flag} missing from --help"


def test_cli_fails_cleanly_on_unknown_environment(workspace):
    ret = _main("--env-name", "DefinitelyNotAnEnv-v0", cwd=workspace)
    assert ret.returncode != 0
    assert "DefinitelyNotAnEnv" in ret.stderr