"""Рисунки лекции 10.

draw_state(state, ax=None) рисует наблюдение Pendulum-v1.
plot_actor_update(critic, states, before, after, ax=None) показывает
настоящую кривую критика для первого состояния и обновление актора.
plot_learning(runs, ax=None) показывает пять фиксированных тестовых стартов.
save_demo(runs, path) сохраняет GIF на общем старте.
"""
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Arc, FancyArrowPatch
import numpy as np
import torch


BLUE, GREEN, ORANGE, RED, GREY = "#4C72B0", "#55A868", "#DD8452", "#C44E52", "#888888"


def draw_state(state, ax=None):
    """Вертикаль вверх соответствует нулевому углу среды."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.8, 3.8))
    cosine, sine, speed = state
    angle = np.degrees(np.arctan2(sine, cosine))
    ax.plot([0, 0], [0, 1], "--", color=GREEN, lw=2)
    ax.plot([0, -sine], [0, cosine], "o-", color=BLUE, lw=4, ms=11)
    ax.add_patch(Arc((0, 0), 0.65, 0.65, theta1=90,
                     theta2=90 + angle, color=ORANGE, lw=2))
    ax.text(-0.49, 0.43, f"{angle:.1f}°", fontsize=13, color=ORANGE)
    ax.text(-0.15, 1.12, "цель — вертикально вверх", color=GREEN, fontsize=12)
    ax.text(1.05, 0.72, f"cos φ = {cosine:.3f}\nsin φ = {sine:.3f}\nскорость = {speed:.3f} рад/с",
            fontsize=12, linespacing=1.6)
    ax.add_patch(FancyArrowPatch((-0.57, 0.55), (-0.8, 0.2),
                                connectionstyle="arc3,rad=0.25",
                                arrowstyle="-|>", mutation_scale=16, color=GREY))
    ax.text(-1.1, -0.02, "положительный\nмомент", fontsize=11, color=GREY)
    ax.set(xlim=(-1.2, 2.45), ylim=(-0.25, 1.35), aspect="equal")
    ax.axis("off")
    return ax


def plot_actor_update(critic, states, before, after, ax=None):
    """График вычисляется тем же критиком, который участвовал в обновлении."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.8))
    left = max(-2.0, min(before, after) - 0.15)
    right = min(2.0, max(before, after) + 0.15)
    actions = torch.linspace(left, right, 201).reshape(-1, 1)
    with torch.no_grad():
        tiled_states = states[:1].repeat(len(actions), 1)
        q = critic(torch.cat((tiled_states, actions), dim=1)).squeeze().numpy()
        selected = torch.tensor([[before], [after]], dtype=states.dtype)
        chosen_q = critic(torch.cat((states[:1].repeat(2, 1), selected), dim=1)).squeeze().numpy()
    ax.plot(actions.numpy().ravel(), q, color=BLUE, lw=2.3)
    ax.scatter([before, after], chosen_q, c=[RED, GREEN], s=55, zorder=3)
    ax.annotate(f"до {before:.3f}", (before, chosen_q[0]), xytext=(0.04, 0.25),
                textcoords="axes fraction", fontsize=12, color=RED,
                arrowprops={"arrowstyle": "->", "color": RED})
    ax.annotate(f"после {after:.3f}", (after, chosen_q[1]), xytext=(0.62, 0.78),
                textcoords="axes fraction", fontsize=12, color=GREEN,
                arrowprops={"arrowstyle": "->", "color": GREEN})
    ax.set(xlabel="Команда u в том же состоянии, Н·м", ylabel="Текущая оценка Q(s, u)",
           title="Окрестность команды — один шаг обучения актора")
    ax.grid(alpha=0.25)
    return ax


def plot_learning(runs, ax=None):
    """Толстые линии — медианы, тонкие — отдельные запуски."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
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
    """Запуск 0 обоих методов на старте 10004, без шума в действиях."""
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
            rod.set_data([0, -np.sin(angle)], [0, np.cos(angle)])
            if frame == 200:
                ax.set_title(f"{method} · сумма наград {demo['reward']:.0f}")
        heading.set_text(f"Один тестовый старт · шаг {frame} из 200")

    animation = FuncAnimation(fig, draw, frames=frames, interval=120, repeat=False)
    animation.save(path, writer=PillowWriter(fps=8), dpi=85)
    plt.close(fig)
