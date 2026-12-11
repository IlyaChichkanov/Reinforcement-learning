"""Рисунки лекции. plot_torques, plot_actor_step, plot_smoothing и
plot_learning принимают ax=None и возвращают ось.
save_demo(runs, path) сохраняет GIF с первым тестовым стартом запуска 0.
"""
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


BLUE, GREEN, ORANGE, RED, GREY = "#4C72B0", "#55A868", "#DD8452", "#C44E52", "#888888"


def plot_torques(ax=None):
    """Один переход из горизонтального положения с нулевой скоростью."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.3))
    env = gym.make("Pendulum-v1")
    env.reset(seed=0)
    torques = np.array([-2., -1., 0., 1., 2.])
    speeds = []
    for torque in torques:
        env.unwrapped.state = np.array([np.pi / 2, 0.0])
        state, *_ = env.step(np.array([torque], dtype=np.float32))
        speeds.append(state[2])
    env.close()
    ax.plot(torques, speeds, color=GREEN, marker="o", lw=2.3, ms=8)
    for torque, speed in zip(torques, speeds):
        ax.annotate(f"{speed:.2f}", (torque, speed), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=12)
    ax.set(xticks=torques, ylim=(0.35, 1.2),
           xlabel="Момент, Н·м", ylabel="Скорость после шага, рад/с")
    ax.grid(alpha=0.25)
    return ax


def plot_actor_step(ax=None):
    """Учебная кривая Q для одного состояния и касательная в u = 0.2."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5))
    u = np.linspace(-2, 2, 300)
    q = -40 - 20 * (u - 0.6) ** 2
    ax.plot(u, q, color=BLUE, lw=2.5)
    ax.scatter([0.2, 0.6], [-43.2, -40], c=[RED, GREEN], zorder=3)
    ax.annotate("актор сейчас: 0.2", (0.2, -43.2), (-1.4, -42), fontsize=12,
                arrowprops={"arrowstyle": "->", "color": RED})
    ax.annotate("максимум при u = 0.6", (0.6, -40), (0.8, -79), fontsize=12,
                arrowprops={"arrowstyle": "->", "color": GREEN})
    ax.set(xlabel="Момент, Н·м", ylabel="Оценка критика Q", ylim=(-155, -26))
    ax.grid(alpha=0.25)
    return ax


def plot_smoothing(ax=None):
    """Одна учебная функция Q. Точки показывают соседей узкого пика."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.2))
    def q(action):
        return (-60 + 10 * np.exp(-((action - 0.3) / 0.45) ** 2)
                + 18 * np.exp(-((action - 1.4) / 0.06) ** 2))

    u = np.linspace(-2, 2, 500)
    nearby = np.array([1.2, 1.4, 1.6])
    ax.plot(u, q(u), color=BLUE, lw=2.4)
    ax.scatter(nearby, q(nearby), c=[ORANGE, RED, ORANGE], zorder=3)
    ax.annotate("команда 1.4", (1.4, q(1.4)), (0.33, -41.7), fontsize=12,
                arrowprops={"arrowstyle": "->", "color": RED})
    ax.annotate("соседи 1.2 и 1.6", (1.2, q(1.2)), (0, -56), fontsize=12,
                arrowprops={"arrowstyle": "->", "color": ORANGE})
    ax.set(xlabel="Момент в следующем состоянии, Н·м",
           ylabel="Оценка критика Q", ylim=(-63, -38))
    ax.grid(alpha=0.25)
    return ax


def plot_learning(runs, ax=None):
    """Толстые линии — медианы, тонкие — отдельные запуски."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    for method, color in (("DDPG", GREY), ("TD3", BLUE)):
        histories = np.array([run["scores"] for run in runs if run["method"] == method])
        steps = histories[0, :, 0]
        scores = histories[:, :, 1]
        ax.plot(steps, scores.T, color=color, alpha=0.22, lw=1)
        ax.plot(steps, np.median(scores, axis=0), color=color, lw=2.6, label=method)
    ax.set(xlabel="Шаги обучения в среде", ylabel="Средняя награда на 5 стартах")
    ax.legend()
    ax.grid(alpha=0.25)
    return ax


def save_demo(runs, path):
    """Завершённые эпизоды на одном старте, без шума в действиях."""
    demos = {run["method"]: run["demo"] for run in runs if run["seed"] == 0}
    frames = list(range(0, 200, 5)) + [200] * 8
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.06, top=0.82)
    rods = []
    for ax, method in zip(axes, ("DDPG", "TD3")):
        ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", title=method)
        ax.axis("off")
        ax.plot([0, 0], [0, 1], "--", color=GREEN, lw=1.8)
        rod, = ax.plot([0, 0], [0, 1], "o-", color=BLUE, lw=3.2, ms=9)
        rods.append(rod)
    heading = fig.suptitle("", fontsize=12)

    def draw(frame):
        for ax, rod, method in zip(axes, rods, ("DDPG", "TD3")):
            demo = demos[method]
            angle = demo["angle"][frame]
            rod.set_data([0, np.sin(angle)], [0, np.cos(angle)])
            if frame == 200:
                ax.set_title(f"{method} · сумма наград {demo['reward']:.0f}")
        heading.set_text(f"Один тестовый старт · шаг {frame} из 200")

    animation = FuncAnimation(fig, draw, frames=frames, interval=120, repeat=False)
    animation.save(path, writer=PillowWriter(fps=8), dpi=85)
    plt.close(fig)
