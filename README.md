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
- **TD3-style twin critics** — a second critic whose `min`-Q target removes the
  overestimation bias that makes plain DDPG unstable (Fujimoto et al., 2018).
- **Target-policy smoothing** — clipped Gaussian noise on target actions
  regularizes the Q function against narrow overfitting peaks.
- **Delayed policy updates** — the actor and target networks update every
  `policy_frequency` gradient steps instead of every step.
- **Warmup** — the first `learning-starts` env steps collect uniformly random
  transitions before any gradient update.
- **Annealed exploration** — Ornstein-Uhlenbeck noise decays linearly from
  `noise-std` to `noise-std-final` over training, so the policy can settle.
- **Deterministic evaluation** — after training, the noise-free policy is scored
  and logged, giving an honest measure of learned ability.
- **Target networks** — Polyak (soft) target updates with coefficient `tau` for stable training.
- **Exploration (OrnsteinNoise)** — Ornstein-Uhlenbeck process generating temporally correlated exploration noise.
- **Replay buffer** — large-capacity experience replay for off-policy learning.
- **Continuous control** — works with any Gymnasium environment with a `Box` action space.
- **Reproducible** — seeds Python, NumPy, and PyTorch RNGs (plus the env action
  space for warmup); logs and artifacts are named with an
  environment/seed/batch-size suffix.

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
| `--iterations` | `100` | Gradient steps per env step |
| `--episodes` | `200` | Number of training episodes |
| `--learning-starts` | `1000` | Env steps of random warmup before learning |
| `--policy-frequency` | `2` | Gradient steps between actor/target updates |
| `--policy-noise` | `0.2` | Target-policy smoothing noise std |
| `--noise-clip` | `0.5` | Target-policy smoothing noise clip |
| `--noise-std` | `0.2` | Initial exploration-noise std |
| `--noise-std-final` | `0.02` | Final (annealed) exploration-noise std |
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
│   ├── agent.py            # DDPGAgent: twin actor/critic + targets, smoothing, update step
│   ├── buffer.py           # ReplayBuffer: experience storage and sampling
│   ├── config.py           # Config dataclass + argparse CLI + random_seed
│   ├── models.py           # Actor and Critic network definitions
│   ├── train.py            # Training loop, noise annealing, deterministic evaluation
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

DDPG maintains five neural networks: an actor and two critics (plus their
soft-updated target copies) — the twin-critic `min` target removes
overestimation bias. At each step:

1. During warmup, actions are drawn uniformly at random; afterwards the actor
   selects a deterministic action plus annealed OU exploration noise (see [OrnsteinNoise](src/ddpg/agent.py)).
2. The transition is stored in the replay buffer.
3. A minibatch is sampled; both critics are trained to minimize the temporal-difference
   error against the `min` of the twin target networks (with target-policy smoothing).
4. Every `policy_frequency` gradient steps, the actor is trained with the
   deterministic policy gradient to maximize the critic's estimate, and all target
   networks are Polyak-updated: `target = tau * local + (1 - tau) * target`.

## Roadmap

- [x] Core DDPG agent, replay buffer, and continuous-control training loop
- [x] CLI configuration, reproducible seeding, and artifact (-json/-png) output
- [x] Test suite and CI
- [ ] Larger-scale evaluation on MuJoCo environments and hyperparameter tuning
- [ ] Convergence benchmarks and learning-curve comparison vs. baselines

## License

[MIT](LICENSE)