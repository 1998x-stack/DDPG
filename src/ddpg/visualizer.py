from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_rewards(rewards: list[float], out_path: str, smooth: int = 1) -> None:
    """Plot per-episode rewards (with optional rolling smoothing) to `out_path`."""
    df = pd.DataFrame(rewards, columns=["reward"])
    if smooth > 1:
        df["reward"] = df["reward"].rolling(window=smooth, center=True).mean()
    sns.lineplot(data=df, color="blue", linewidth=2.5)
    plt.xlabel("Episodes", fontsize=14, labelpad=15)
    plt.ylabel("Cumulative Reward", fontsize=14, labelpad=15)
    plt.title("Cumulative Reward vs Episodes", fontsize=16, pad=20)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()