"""Integration tests: artifact generation (reward plots) used by main.py."""

from ddpg.visualizer import plot_rewards

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_plot_rewards_writes_valid_png(tmp_path):
    rewards = [float(i) for i in range(10)]
    out = tmp_path / "curve.png"
    plot_rewards(rewards, str(out), smooth=2)
    assert out.exists()
    assert out.read_bytes().startswith(PNG_MAGIC)


def test_plot_rewards_flat_input(tmp_path):
    out = tmp_path / "flat.png"
    plot_rewards([0.0, 0.0, 0.0], str(out), smooth=1)
    assert out.stat().st_size > 0


def test_plot_rewards_single_value(tmp_path):
    out = tmp_path / "single.png"
    plot_rewards([-3.14], str(out), smooth=1)
    assert out.exists() and out.stat().st_size > 0


def test_plot_rewards_does_not_write_to_cwd_by_default(tmp_path, monkeypatch):
    """plot_rewards only writes to the explicit out_path, never beside it."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "fig.png"
    plot_rewards([1.0, 2.0, 3.0], str(out), smooth=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fig.png"]