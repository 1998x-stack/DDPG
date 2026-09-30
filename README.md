# DDPG

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/1998x-stack/DDPG/actions/workflows/ci.yml/badge.svg)](https://github.com/1998x-stack/DDPG/actions/workflows/ci.yml)

A productized [Deep Deterministic Policy Gradient (DDPG)](https://arxiv.org/abs/1509.02971)
implementation for **continuous control** tasks in [Gymnasium](https://gymnasium.farama.org/),
built in a CleanRL style: a small, readable `src/ddpg/` package with tests.

## Overview

DDPG is an off-policy actor-critic algorithm for environments with
continuous action spaces (e.g. Pendulum, MuJoCo). An **actor** maps states to
deterministic actions while a **critic** estimates the Q-value, and both are
stabilized with soft (Polyak) target updates and a replay buffer.

## Features

- **Actor-Critic** — deterministic policy actor and Q-value critic networks with
  configurable hidden-layer sizes.
- **Target networks** — Polyak (soft) target updates with coefficient `tau` for stable training.
- **Exploration (OrnsteinNoise)** — Ornstein-Uhlenbeck process generating temporally correlated exploration noise.
- **Replay buffer** — large-capacity experience replay for off-policy learning.
- **Continuous control** — works with any Gymnasium environment with a `Box` action space.
- **Reproducible** — seeds Python, NumPy, and PyTorch RNGs; logs and artifacts are
  named with an environment/seed/batch-size suffix.

## Install

```bash
git clone https://github.com/1998x-stack/DDPG.git
cd DDPG
pip install -e .
```

Install development dependencies (linter + test runner):

```bash
pip install -e ".[dev]"
```

Requires **Python 3.9+**. PyTorch and Gymnasium are installed automatically.

## Usage

Train the DDPG agent on `Pendulum-v1`:

```bash
python main.py --env-name Pendulum-v1 --episodes 200 --iterations 100 --batch-size 128 --seed 42
```

After training, per-episode rewards are written to
`data/{env}_{seed}_bs{batch}_rewards.json` and a reward curve is saved to
`figures/{tag}.png`.

### CLI flags

| Flag | Default | Description |
| ---- | ------- | ----------- |
| `--env-name` | `Pendulum-v1` | Gymnasium environment identifier |
| `--hidden-sizes` | `64 64` | Hidden layer sizes for actor and critic |
| `--capacity` | `100000` | Replay buffer capacity |
| `--batch-size` | `128` | Minibatch size sampled from the replay buffer |
| `--gamma` | `0.99` | Discount factor for future rewards |
| `--actor-lr` | `1e-4` | Learning rate for the actor network |
| `--critic-lr` | `1e-3` | Learning rate for the critic network |
| `--tau` | `1e-3` | Soft-target update coefficient |
| `--iterations` | `100` | Gradient steps per episode |
| `--episodes` | `200` | Number of training episodes |
| `--seed` | `42` | Random seed for reproducibility |
| `--device` | `cpu` | Torch device (`cpu`, `cuda`, `mps`, ...) |
| `--print-interval` | `10` | Print progress every N episodes |

Run `python main.py --help` for the full up-to-date list.

## Project structure

```
.
├── main.py                 # CLI entry point: parse args, train, save artifacts
├── pyproject.toml          # Packaging, ruff, pytest config
├── src/ddpg/
│   ├── __init__.py         # Package exports
│   ├── agent.py            # DDPGAgent: actor, critic, target nets, update step
│   ├── buffer.py           # ReplayBuffer: experience storage and sampling
│   ├── config.py           # Config dataclass + argparse CLI + random_seed
│   ├── models.py           # Actor and Critic network definitions
│   ├── train.py            # Training loop
│   └── visualizer.py       # Reward plotting (matplotlib)
├── tests/                  # pytest suite, organized by category:
│   ├── conftest.py         #   fixtures + automatic category markers
│   ├── unit/               #   isolated component tests
│   ├── integration/        #   component collaboration + real learning
│   ├── regression/         #   locked-in behavior / reproducibility
│   └── e2e/                #   full CLI pipeline via real subprocess
├── data/                   # reward artifacts (gitignored)
├── figures/                # reward figures (gitignored)
└── logs/                   # training logs (gitignored)
```

## Testing

```bash
pip install -e ".[dev]"
python -m pytest -q      # or: ruff check src main.py tests
```

The suite is organized into four categories (also registered as pytest
markers, applied automatically by directory):

| Category | Directory | Marker | What it covers |
|----------|-----------|--------|----------------|
| Unit     | `tests/unit/`   | `unit`        | Isolated components: buffer, networks, config, OU noise, agent methods |
| Integration | `tests/integration/` | `integration` | Components cooperating: full training loop on `Pendulum-v1`, real learning on a synthetic control task, artifact (PNG) generation |
| Regression | `tests/regression/` | `regression` | Locked-in behavior: bitwise reproducibility under a seed, exact Polyak/TD math, action-bound and dtype contracts, artifact naming |
| E2E      | `tests/e2e/`    | `e2e`         | The real CLI (`python main.py`) run in a subprocess: exit code, JSON rewards, PNG figure, log file |

Run a single category (or skip the slower real-process tests):

```bash
python -m pytest -m unit            # only unit tests
python -m pytest -m "not e2e"     # fast suite (52 tests)
python -m pytest -m e2e             # only the CLI end-to-end tests
```

CI runs linting and the full suite (including e2e); see
`.github/workflows/ci.yml`.

## Verification / evidence

A short smoke run on `Pendulum-v1` (3 episodes, batch size 32, seed 42)
confirms the pipeline runs end-to-end. **It is not converged** — only a quick
sanity check of training, logging, and artifact generation.

```bash
python main.py --env-name Pendulum-v1 --episodes 3 --iterations 100 --batch-size 32 --seed 42
```

The resulting artifacts (`data/Pendulum_seed42_bs32_rewards.json` and
`figures/Pendulum_seed42_bs32.png`) are gitignored. CI runs linting and the
full test suite; see `.github/workflows/ci.yml`.

## Architecture

DDPG maintains four neural networks: an actor and a critic, plus soft-updated
copies (target networks) used to stabilize the target Q-values. At each step:

1. The actor selects a deterministic action plus exploration noise (see [OrnsteinNoise](src/ddpg/agent.py)).
2. The transition is stored in the replay buffer.
3. A minibatch is sampled; the critic is trained to minimize the temporal-difference
   error against the target networks.
4. The actor is trained with the deterministic policy gradient to maximize the
   critic's estimate.
5. Target networks are Polyak-updated: `target = tau * local + (1 - tau) * target`.

## Roadmap

- [x] Core DDPG agent, replay buffer, and continuous-control training loop
- [x] CLI configuration, reproducible seeding, and artifact (-json/-png) output
- [x] Test suite and CI
- [ ] Larger-scale evaluation on MuJoCo environments and hyperparameter tuning
- [ ] Convergence benchmarks and learning-curve comparison vs. baselines

## License

[MIT](LICENSE)