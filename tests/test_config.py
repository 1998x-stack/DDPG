from ddpg.config import Config, random_seed


def test_defaults():
    c = Config()
    assert c.env_name == "Pendulum-v1"
    assert c.gamma == 0.99
    assert c.actor_lr == 1e-4


def test_suffix():
    c = Config(env_name="Pendulum-v1", seed=42, batch_size=128)
    s = c.suffix()
    assert "Pendulum" in s and "seed42" in s and "bs128" in s


def test_argparse_override():
    c = Config.parse_args(["--env-name", "MountainCarContinuous-v0", "--batch-size", "64"])
    assert c.env_name == "MountainCarContinuous-v0" and c.batch_size == 64