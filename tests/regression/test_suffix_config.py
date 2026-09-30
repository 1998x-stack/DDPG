"""Regression tests: artifact naming contract (Config.suffix) and CLI wiring."""

import pytest

from ddpg.config import Config


def test_default_suffix_format():
    assert Config().suffix() == "Pendulum_seed42_bs128"


def test_suffix_env_prefix_strips_version_tag():
    assert Config(env_name="Pendulum-v1", seed=42, batch_size=128).suffix() == "Pendulum_seed42_bs128"


def test_suffix_uses_last_path_segment():
    # The suffix convention keeps only the final segment of the env identifier.
    assert Config(env_name="custom/driver-v2", seed=7, batch_size=16).suffix() == "driver_seed7_bs16"


def test_suffix_appends_only_nondefault_gamma_and_tau():
    assert Config(env_name="Pendulum-v1", seed=1, batch_size=32, gamma=0.95).suffix() == "Pendulum_seed1_bs32_g0.95"
    assert Config(env_name="Pendulum-v1", seed=1, batch_size=32, tau=5e-3).suffix() == "Pendulum_seed1_bs32_tau0.005"
    # both deviating -> correctly ordered: seed, batch, gamma, tau
    assert Config(env_name="Pendulum-v1", seed=1, batch_size=32, gamma=0.9, tau=5e-3).suffix() == \
        "Pendulum_seed1_bs32_g0.9_tau0.005"


def test_cli_defaults_match_dataclass_defaults():
    cli = Config.parse_args([])
    dc = Config()
    for field, v in dc.__dict__.items():
        # max/min action are filled at runtime, not via CLI.
        if field not in ("max_action", "min_action"):
            assert getattr(cli, field) == v, field


def test_cli_parses_custom_values():
    cfg = Config.parse_args(["--env-name", "MountainCarContinuous-v0", "--batch-size", "64", "--seed", "0"])
    assert cfg.env_name == "MountainCarContinuous-v0"
    assert cfg.batch_size == 64
    assert cfg.seed == 0


def test_cli_rejects_unknown_flag():
    with pytest.raises(SystemExit):
        Config.parse_args(["--definitely-not-a-flag"])


def test_parse_args_returns_config_instance():
    assert isinstance(Config.parse_args([]), Config)