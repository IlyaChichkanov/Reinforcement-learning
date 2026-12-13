"""draw_cart(state,ax=None), plot_learning(runs,methods), plot_motion(runs)."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

COLORS = {"DQN": "#4C72B0", "PPO": "#55A868", "TD3": "#DD8452"}


def draw_cart(state, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 2.4))
    x, v = state
    ax.axhline(0, color="#888888")
    ax.axvline(0, color="#55A868", ls="--", label="цель x = 0")
    ax.add_patch(Rectangle((x - 0.12, 0.04), 0.24, 0.15, color="#4C72B0"))
    ax.annotate(
        "",
        xy=(x + v, 0.32),
        xytext=(x, 0.32),
        arrowprops={"arrowstyle": "->", "color": "#C44E52"},
    )
    ax.set(
        xlim=(-2, 2),
        ylim=(-0.15, 0.65),
        xlabel="Положение x",
        title=f"x = {x:.2f}, скорость v = {v:.2f}",
    )
    ax.set_yticks([])
    ax.legend()
    return ax


def plot_learning(runs, methods):
    _, axes = plt.subplots(
        1,
        2 if len(methods) > 1 else 1,
        figsize=(11, 4) if len(methods) > 1 else (8, 4),
        squeeze=False,
    )
    for ax in axes[0]:
        for method in methods:
            h = np.array([r["scores"] for r in runs if r["method"] == method])
            ax.plot(h[0, :, 0], h[:, :, 1].T, color=COLORS[method], alpha=0.22)
            ax.plot(
                h[0, :, 0],
                np.median(h[:, :, 1], axis=0),
                color=COLORS[method],
                label=method,
                lw=2.5,
            )
        ax.set(
            xlabel="Шаги сбора переходов",
            ylabel="Средняя сумма наград на шести стартах",
        )
        ax.legend()
        ax.grid(alpha=0.2)
    if len(methods) > 1:
        axes[0, 1].set(
            xlim=(8000, 16000),
            ylim=(-25, 0),
            title="Увеличение второй половины обучения",
        )
    axes[0, 0].figure.tight_layout()
    return axes[0, 0]


def plot_motion(runs):
    _, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for r in runs:
        if r["seed"] != 0:
            continue
        trace = r["final"]["trace"]
        s = np.asarray(trace["states"])
        for ax, values in zip(axes, (s[:, 0], s[:, 1], trace["forces"])):
            ax.plot(values, label=r["method"], color=COLORS[r["method"]])
    for ax, label in zip(axes, ("Положение x", "Скорость v", "Усилие u")):
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].legend()
    axes[-1].set_xlabel("Шаг эпизода")
    axes[0].figure.tight_layout()
    return axes
