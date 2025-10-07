from __future__ import annotations

from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt


def plot_training_curve(
    stats: Dict[str, Iterable[float]],
    *,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
) -> plt.Axes:
    """Plot episode returns and moving average from training statistics."""
    axis = ax or plt.gca()
    returns = list(stats["returns"])
    moving_average = list(stats["moving_average"])

    axis.plot(returns, label="Episode return", alpha=0.5)
    axis.plot(moving_average, label="Moving average (100 episodes)", linewidth=2)
    axis.set_xlabel("Episode")
    axis.set_ylabel("Return")
    axis.set_title("REINFORCE training on CartPole-v1")
    axis.legend()
    axis.figure.tight_layout()

    if show and ax is None:
        plt.show()

    return axis
