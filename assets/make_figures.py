"""Генерация иллюстраций для лекций курса.

Запуск из корня репозитория:

    python assets/make_figures.py

Все картинки рисуются в matplotlib без внешних зависимостей, поэтому их можно
перегенерировать после правок (например, если поменялась программа курса).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
DPI = 160

# Нейтральная палитра
C_AGENT = "#4C72B0"
C_ENV = "#55A868"
C_REWARD = "#DD8452"
C_TEXT = "#222222"
C_GREY = "#888888"
C_LIGHT = "#F2F2F2"
C_ACCENT = "#C44E52"
C_PURPLE = "#8172B2"
C_TEAL = "#64B5CD"


def _box(ax, xy, w, h, text, color, fontsize=13, text_color="white", weight="bold", radius=0.03):
    patch = FancyBboxPatch(
        xy, w, h, boxstyle=f"round,pad=0.01,rounding_size={radius}",
        linewidth=0, facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, weight=weight)


def _arrow(ax, p0, p1, color, text=None, text_offset=(0, 0), fontsize=12, rad=0.0, lw=2.5):
    arr = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=22, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if text:
        mx, my = (p0[0] + p1[0]) / 2 + text_offset[0], (p0[1] + p1[1]) / 2 + text_offset[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=fontsize, color=color, weight="bold")


def agent_env_loop():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, (0.08, 0.35), 0.28, 0.3, "Агент\n(политика π)", C_AGENT, fontsize=15)
    _box(ax, (0.64, 0.35), 0.28, 0.3, "Среда\n(P, R)", C_ENV, fontsize=15)

    # действие: агент -> среда (верхняя дуга)
    _arrow(ax, (0.36, 0.58), (0.64, 0.58), C_AGENT, rad=-0.45, lw=3)
    ax.text(0.5, 0.86, "действие $a_t$", ha="center", fontsize=14, color=C_AGENT, weight="bold")

    # состояние и награда: среда -> агент (нижняя дуга)
    _arrow(ax, (0.64, 0.42), (0.36, 0.42), C_ENV, rad=-0.45, lw=3)
    ax.text(0.5, 0.12, "наблюдение $s_{t+1}$, награда $r_{t+1}$",
            ha="center", fontsize=14, color=C_ENV, weight="bold")

    ax.text(0.5, 0.5, "$t \\to t+1$", ha="center", va="center", fontsize=13, color=C_GREY)
    fig.tight_layout()
    fig.savefig(OUT / "agent_env_loop.png", dpi=DPI)
    plt.close(fig)


def ml_paradigms():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    titles = ["Supervised learning", "Unsupervised learning", "Reinforcement learning"]
    colors = [C_AGENT, C_PURPLE, C_REWARD]
    lines = [
        ["Дано: пары (x, y)", "Учитель говорит\nправильный ответ", "Цель: предсказывать y",
         "Данные фиксированы, i.i.d."],
        ["Дано: только x", "Учителя нет", "Цель: найти структуру\n(кластеры, плотность)",
         "Данные фиксированы, i.i.d."],
        ["Дано: среда, с которой\nможно взаимодействовать", "Обратная связь — награда:\nчисло, часто с задержкой",
         "Цель: максимизировать\nсуммарную награду", "Данные порождает сам агент"],
    ]
    for ax, title, color, body in zip(axes, titles, colors, lines):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        _box(ax, (0.03, 0.82), 0.94, 0.15, title, color, fontsize=14)
        y = 0.7
        for i, t in enumerate(body):
            ax.text(0.5, y, t, ha="center", va="top", fontsize=11.5,
                    color=C_TEXT if i < 3 else C_GREY, style="normal" if i < 3 else "italic")
            y -= 0.19
    fig.tight_layout()
    fig.savefig(OUT / "ml_paradigms.png", dpi=DPI)
    plt.close(fig)


def rl_timeline():
    events = [
        (1992, "TD-Gammon", "нейросеть + TD(λ) играет\nв нарды на уровне чемпионов"),
        (2013, "DQN (Atari)", "одна сеть учится играть\nв 49 игр по пикселям"),
        (2016, "AlphaGo", "победа над Ли Седолем;\nGo считался «нерешаемым»"),
        (2017, "AlphaZero", "self-play с нуля:\nшахматы, сёги, Go"),
        (2019, "OpenAI Five,\nAlphaStar", "Dota 2 и StarCraft II\nна уровне профессионалов"),
        (2022, "ChatGPT / RLHF", "RL на человеческих\nпредпочтениях для LLM"),
        (2024, "o1, DeepSeek-R1", "RL на проверяемых наградах:\nмодели учатся рассуждать"),
    ]
    n = len(events)
    fig, ax = plt.subplots(figsize=(14, 4.8))
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")
    ax.plot([-0.5, n - 0.5], [0, 0], color=C_GREY, lw=2.5, zorder=1)
    for i, (year, name, desc) in enumerate(events):
        s_ = 1 if i % 2 == 0 else -1
        ax.plot([i, i], [0, 0.35 * s_], color=C_GREY, lw=1.5, zorder=1)
        ax.scatter([i], [0], s=110, color=C_ACCENT, zorder=3)
        ax.text(i, -0.17 * s_, str(year), ha="center", va="center", fontsize=11, color=C_TEXT)
        ax.text(i, 0.45 * s_, name, ha="center", va="bottom" if s_ > 0 else "top",
                fontsize=12.5, weight="bold", color=C_AGENT)
        ax.text(i, 0.95 * s_, desc, ha="center", va="bottom" if s_ > 0 else "top",
                fontsize=10, color=C_TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "rl_timeline.png", dpi=DPI)
    plt.close(fig)


def rl_taxonomy():
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, (0.38, 0.86), 0.24, 0.1, "Методы RL", C_TEXT, fontsize=15)

    # уровень 1
    _box(ax, (0.03, 0.62), 0.2, 0.1, "Табличные\n(недели 1-4)", C_GREY, fontsize=11)
    _box(ax, (0.27, 0.62), 0.28, 0.1, "Model-free deep RL", C_AGENT, fontsize=12)
    _box(ax, (0.59, 0.62), 0.18, 0.1, "Model-based\n(недели 11-12)", C_ENV, fontsize=11)
    _box(ax, (0.8, 0.62), 0.18, 0.1, "Трансформеры,\noffline (неделя 16)", C_PURPLE, fontsize=11)
    for x in (0.13, 0.41, 0.68, 0.89):
        _arrow(ax, (0.5, 0.86), (x, 0.72), C_GREY, lw=1.5)

    # табличные
    ax.text(0.13, 0.55, "бандиты, Cross-Entropy,\nDP, Monte Carlo, TD,\nSARSA, Q-learning", ha="center", va="top",
            fontsize=10, color=C_TEXT)
    # model-based
    ax.text(0.68, 0.55, "Dyna, MBPO,\nMuZero, Dreamer", ha="center", va="top", fontsize=10, color=C_TEXT)
    # offline
    ax.text(0.89, 0.55, "Decision Transformer,\nTrajectory Transformer,\nACT", ha="center", va="top", fontsize=10, color=C_TEXT)

    # уровень 2 под model-free
    _box(ax, (0.2, 0.36), 0.14, 0.09, "Value-based\n(нед. 5-6)", C_TEAL, fontsize=10, text_color=C_TEXT)
    _box(ax, (0.34, 0.36), 0.14, 0.09, "Policy-based\n(нед. 7, 9)", C_TEAL, fontsize=10, text_color=C_TEXT)
    _box(ax, (0.48, 0.36), 0.14, 0.09, "Actor-Critic\n(нед. 8-10)", C_TEAL, fontsize=10, text_color=C_TEXT)
    for x in (0.27, 0.41, 0.55):
        _arrow(ax, (0.41, 0.62), (x, 0.45), C_GREY, lw=1.5)
    ax.text(0.27, 0.32, "DQN, Double DQN,\nDueling, Rainbow", ha="center", va="top", fontsize=9.5, color=C_TEXT)
    ax.text(0.41, 0.32, "REINFORCE,\nTRPO, PPO", ha="center", va="top", fontsize=9.5, color=C_TEXT)
    ax.text(0.55, 0.32, "A2C, DDPG,\nTD3, SAC", ha="center", va="top", fontsize=9.5, color=C_TEXT)

    # нижняя полоса: расширения
    _box(ax, (0.03, 0.04), 0.95, 0.12,
         "Расширения: иерархический RL (нед. 13)  ·  проектная работа (нед. 14)  ·  multi-agent RL (нед. 15)  ·  "
         "трансформеры в RL (нед. 16)",
         C_LIGHT, fontsize=10.5, text_color=C_TEXT, weight="normal")

    fig.tight_layout()
    fig.savefig(OUT / "rl_taxonomy.png", dpi=DPI)
    plt.close(fig)


def _grid_world(ax, cell=1.0, x0=0.0, y0=0.0, numbers=False):
    """Карта клетчатого мира 3 x 4: стена, выход +1, яма -1, старт. Возвращает функцию «центр клетки»."""
    layout = ["...G", ".#.X", "S..."]
    colors = {".": "#ffffff", "S": "#f2f2f2", "#": "#555555", "G": "#a9dfa9", "X": "#f3a9a9"}
    for r, row in enumerate(layout):
        for c, ch in enumerate(row):
            x, y = x0 + c * cell, y0 + (len(layout) - 1 - r) * cell
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor=colors[ch], edgecolor="black", lw=1.2))
            if ch == "G":
                ax.text(x + cell / 2, y + cell / 2, "+1", ha="center", va="center", fontsize=17, weight="bold", color="#2f6b2f")
            if ch == "X":
                ax.text(x + cell / 2, y + cell / 2, "−1", ha="center", va="center", fontsize=17, weight="bold", color="#9b2f2f")
            if ch == "S":
                ax.text(x + cell / 2, y + cell / 2, "старт", ha="center", va="center", fontsize=10, color=C_GREY)
            if numbers and ch != "#":
                ax.text(x + 0.07 * cell, y + 0.88 * cell, str(r * 4 + c), ha="left", va="center", fontsize=9, color=C_GREY)
    return lambda r, c: (x0 + (c + 0.5) * cell, y0 + (len(layout) - 0.5 - r) * cell)


def mdp_gridworld():
    """Клетчатый мир: состояние — клетка, действие — направление, ветер сносит вбок."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.set_xlim(-0.2, 4.2); ax.set_ylim(-1.9, 3.3); ax.axis("off"); ax.set_aspect("equal")
    center = _grid_world(ax)
    x, y = center(2, 1)                                       # агент в нижнем ряду
    ax.scatter([x], [y - 0.16], s=340, color=C_AGENT, zorder=3)
    for dx, dy in [(0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3)]:
        _arrow(ax, (x, y - 0.16), (x + dx, y - 0.16 + dy), C_AGENT, lw=1.8)
    ax.text(x + 0.40, y + 0.12, "$a$", fontsize=14, color=C_AGENT, weight="bold")
    ax.text(2.0, -0.55, "Состояние — клетка, действие — одно из четырёх направлений.", ha="center", fontsize=11.5, color=C_TEXT)
    ax.text(2.0, -0.95, "Награда: −0.04 за каждый шаг (чтобы не гулять вечно), +1 за выход, −1 за яму.", ha="center", fontsize=11.5, color=C_TEXT)
    ax.text(2.0, -1.35, "Ветер: с вероятностью 0.8 идём куда хотели, по 0.1 — вбок;\nв стену или за край — остаёмся на месте.", ha="center", fontsize=11.5, color=C_TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "mdp_gridworld.png", dpi=DPI)
    plt.close(fig)


def gridworld_rules():
    """Правила мира лекции 2 крупно: карта с номерами клеток, легенда и веер ветра."""
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.set_xlim(0, 12.5); ax.set_ylim(-0.5, 5.0); ax.axis("off"); ax.set_aspect("equal")
    _grid_world(ax, cell=1.15, x0=0.2, y0=0.9, numbers=True)
    ax.text(2.5, 4.65, "Мир: 3 × 4 клетки", ha="center", fontsize=13.5, weight="bold", color=C_TEXT)
    ax.text(2.5, 0.45, "эпизод кончается в зелёной или красной клетке", ha="center", fontsize=11, color=C_GREY)
    lines = [
        ("Состояние", "номер клетки, 0…11 (клетка 5 — стена)"),
        ("Действие", "← ↓ → ↑ — попытка шагнуть в эту сторону"),
        ("Награда", "−0.04 за шаг, +1 за выход, −1 за яму"),
        ("Ветер", "0.8 — куда просили, по 0.1 — вбок"),
        ("Стена и край", "шаг в них оставляет агента на месте"),
    ]
    for i, (name, text) in enumerate(lines):
        y = 4.6 - 0.6 * i
        ax.text(5.0, y, name, ha="left", va="center", fontsize=12.5, weight="bold", color=C_AGENT)
        ax.text(7.05, y, text, ha="left", va="center", fontsize=12.5, color=C_TEXT)
    bx, by = 8.6, 0.2
    ax.text(bx, by + 1.38, "просим «вверх» — а получается так:", ha="center", fontsize=11.5, color=C_TEXT, weight="bold")
    ax.scatter([bx], [by], s=300, color=C_AGENT, zorder=3)
    for dx, dy, p, ha, off in [(0.0, 1.05, "0.8", "left", (0.22, -0.2)), (-1.25, 0.3, "0.1", "right", (-0.18, 0.06)),
                               (1.25, 0.3, "0.1", "left", (0.18, 0.06))]:
        _arrow(ax, (bx, by + 0.12), (bx + dx, by + 0.12 + dy), C_ENV, lw=2.4)
        ax.text(bx + dx + off[0], by + 0.12 + dy + off[1], p, ha=ha, va="center", fontsize=12.5, color=C_ENV, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "gridworld_rules.png", dpi=DPI)
    plt.close(fig)


def v_vs_q():
    """Разница между V и Q на том же лабиринте: одно число в клетке против четырёх."""
    import sys
    sys.path.insert(0, str(OUT.parent / "02-environments" / "lecture"))
    from gridworld import GridWorld, mdp_matrices, solve_q_star, ARROWS          # noqa: E402
    from gridworld_plots import plot_values, plot_q                              # noqa: E402

    env = GridWorld()
    P, R = mdp_matrices(env)
    Q = solve_q_star(P, R)
    V = Q.max(axis=1)
    fig = plt.figure(figsize=(13, 5.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.15], hspace=0.22, wspace=0.12)
    ax_v, ax_q = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    plot_values(V, env, ax=ax_v, title="$V(s)$ — насколько хороша клетка")
    plot_q(Q, env, ax=ax_q, title="$Q(s, a)$ — насколько хорош каждый шаг из клетки")
    cell = 9
    best = int(Q[cell].argmax())
    ax_text = fig.add_subplot(gs[1, :]); ax_text.axis("off")
    ax_text.set_xlim(0, 1); ax_text.set_ylim(0, 1)
    ax_text.text(0.25, 0.92, "одно число на клетку", ha="center", fontsize=12, color=C_AGENT, weight="bold")
    ax_text.text(0.25, 0.55, "«сколько соберу, если я здесь\nи дальше играю хорошо»", ha="center", fontsize=11.5, color=C_TEXT)
    ax_text.text(0.75, 0.92, "четыре числа на клетку", ha="center", fontsize=12, color=C_AGENT, weight="bold")
    ax_text.text(0.75, 0.55, "«сколько соберу, если сделаю именно это действие,\nа дальше играю хорошо»", ha="center",
                 fontsize=11.5, color=C_TEXT)
    link = (f"Связь: $V(s) = \\max_a Q(s,a)$. В клетке {cell}: "
            + ", ".join(f"{ARROWS[a]} {Q[cell, a]:+.2f}" for a in range(4))
            + f"   →   лучшее {ARROWS[best]} {Q[cell, best]:+.2f} = $V$({cell})")
    ax_text.text(0.5, 0.22, link, ha="center", fontsize=12, color=C_TEXT)
    ax_text.text(0.5, -0.02, "Из $Q$ стратегия получается сразу: выбирай наибольшее число. "
                            "Из $V$ — только если знаешь, куда ведут действия.",
                 ha="center", fontsize=12.5, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / "v_vs_q.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def v_q_link():
    """Связь Q и V для произвольной стратегии: ходы чередуются — в состоянии выбирает π, после действия среда."""
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7.2); ax.axis("off")
    ax.text(6.5, 6.95, "Ценность стратегии $\\pi$: до выбора действия и после",
            ha="center", va="center", fontsize=14.5, weight="bold", color=C_TEXT)

    # пояснения слева: чей сейчас ход
    _box(ax, (0.25, 5.0), 3.4, 1.0, "ход агента:\nдействие выбирает $\\pi$\n→ усредняем по $\\pi(a|s)$", C_AGENT,
         fontsize=11.5, radius=0.02)
    _box(ax, (0.25, 3.0), 3.4, 1.0, "ход среды:\nисход выбирает ветер\n→ усредняем по $p(s'|s,a)$", C_ENV,
         fontsize=11.5, radius=0.02)

    # состояние s
    ax.scatter([8.0], [6.1], s=2000, color=C_AGENT, zorder=3)
    ax.text(8.0, 6.1, "$s$", ha="center", va="center", fontsize=16, color="white", weight="bold", zorder=4)
    ax.text(8.75, 6.1, "$V^\\pi(s)$ — мы здесь, действие ещё не выбрано", ha="left", va="center",
            fontsize=12, color=C_TEXT)

    # три действия, вероятности по стратегии
    acts = [(5.0, "$Q^\\pi(s, a_1)$", "0.5", (6.35, 5.80)), (8.0, "$Q^\\pi(s, a_2)$", "0.3", (8.55, 5.58)),
            (11.0, "$Q^\\pi(s, a_3)$", "0.2", (9.65, 5.80))]
    for x, label, prob, (lx, ly) in acts:
        _arrow(ax, (8.0 + (x - 8.0) * 0.12, 5.85), (x, 5.45), C_AGENT, lw=2.0)
        ax.text(lx, ly, "$\\pi = $ " + prob, ha="center", va="center", fontsize=10.5, color=C_AGENT, weight="bold")
        _box(ax, (x - 0.95, 4.75), 1.9, 0.62, label, C_AGENT, fontsize=12, radius=0.02)
    ax.text(1.95, 4.5, "вероятности $\\pi(a|s)$ —\nэто и есть стратегия", ha="center", va="center",
            fontsize=11, color=C_AGENT, weight="bold")

    # исходы среды у одного из действий
    outs = [(5.6, "0.8", 0.0), (8.0, "0.1", 0.32), (10.4, "0.1", 0.0)]
    for x, p_text, dx in outs:
        _arrow(ax, (8.0 + (x - 8.0) * 0.12, 4.65), (x, 3.95), C_ENV, lw=2.0)
        ax.text(8.0 + (x - 8.0) * 0.58 + dx, 4.36, p_text, ha="center", va="center", fontsize=11.5,
                color=C_ENV, weight="bold")
        ax.scatter([x], [3.5], s=1500, color=C_ENV, zorder=3)
        ax.text(x, 3.5, "$s'$", ha="center", va="center", fontsize=14, color="white", weight="bold", zorder=4)
        ax.text(x, 2.85, "$V^\\pi(s')$", ha="center", va="center", fontsize=12, color=C_TEXT)
    ax.text(12.1, 3.5, "по дороге получаем\nнаграду $r$", ha="center", va="center", fontsize=11, color=C_REWARD)

    # две связи внизу
    links = [(0.4, C_AGENT, "Связь 1: смотрим до выбора действия",
              "$V^\\pi(s) \\; = \\; \\sum_a \\pi(a | s)\\, Q^\\pi(s, a)$"),
             (6.9, C_ENV, "Связь 2: смотрим после выбора действия",
              "$Q^\\pi(s, a) \\; = \\; \\sum_{s'} p(s' | s, a)\\,[\\, r + \\gamma V^\\pi(s') \\,]$")]
    for x, color, head, formula in links:
        ax.text(x + 2.85, 1.85, head, ha="center", va="center", fontsize=12, color=color, weight="bold")
        ax.add_patch(FancyBboxPatch((x, 0.5), 5.7, 1.05, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=C_LIGHT, linewidth=0))
        ax.text(x + 2.85, 1.02, formula, ha="center", va="center", fontsize=14, color=C_TEXT)
    ax.text(6.5, 0.1, "Обе связи следуют прямо из определения ценности — это просто усреднение по тому, что может случиться",
            ha="center", va="center", fontsize=11.5, color=C_GREY)
    fig.savefig(OUT / "v_q_link.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def pi_star_collapse():
    """Для жадной детерминированной стратегии усреднение по π превращается в максимум."""
    fig, ax = plt.subplots(figsize=(12.6, 5.0))
    ax.set_xlim(0, 12.6); ax.set_ylim(0, 5.0); ax.axis("off")
    ax.text(6.3, 4.75, "Одна и та же формула $V(s) = \\sum_a \\pi(a|s)\\, Q(s,a)$ — две стратегии",
            ha="center", va="center", fontsize=14, weight="bold", color=C_TEXT)

    qs = ["+3", "+10", "−1"]
    panels = [(0.3, C_AGENT, "произвольная $\\pi$: кидаем кубик", ["0.5", "0.3", "0.2"],
               "$V^\\pi(s) = 0.5\\cdot 3 + 0.3\\cdot 10 + 0.2\\cdot(-1) = +4.3$", "среднее"),
              (6.6, C_ACCENT, "жадная $\\pi^*$: всё на лучшее действие", ["0", "1", "0"],
               "$V^*(s) = 0\\cdot 3 + 1\\cdot 10 + 0\\cdot(-1) = +10 = \\max_a Q$", "максимум")]
    for x0, color, head, probs, result, tag in panels:
        ax.add_patch(FancyBboxPatch((x0, 0.95), 5.7, 3.35, boxstyle="round,pad=0.02,rounding_size=0.04",
                                    facecolor="white", linewidth=2.0, edgecolor=color))
        ax.text(x0 + 2.85, 3.95, head, ha="center", va="center", fontsize=12.5, color=color, weight="bold")
        ax.text(x0 + 1.05, 3.45, "$\\pi(a|s)$", ha="center", va="center", fontsize=11, color=C_GREY)
        ax.text(x0 + 2.55, 3.45, "$Q(s,a)$", ha="center", va="center", fontsize=11, color=C_GREY)
        for i, (prob, q) in enumerate(zip(probs, qs)):
            y = 2.95 - i * 0.5
            best = i == 1
            ax.text(x0 + 0.35, y, f"$a_{i+1}$", ha="center", va="center", fontsize=11.5, color=C_TEXT)
            ax.text(x0 + 1.05, y, prob, ha="center", va="center", fontsize=12, color=color,
                    weight="bold" if (tag == "максимум" and best) or tag == "среднее" else "normal")
            ax.text(x0 + 2.55, y, q, ha="center", va="center", fontsize=12,
                    color=C_ACCENT if best else C_TEXT, weight="bold" if best else "normal")
            # полоска-вес
            w = float(prob) * 1.9
            if w > 0.01:
                ax.add_patch(Rectangle((x0 + 3.3, y - 0.14), w, 0.28, facecolor=color, edgecolor="none", alpha=0.55))
        ax.text(x0 + 2.85, 1.35, result, ha="center", va="center", fontsize=11.5, color=C_TEXT)

    ax.text(6.3, 0.45, "Оптимальная стратегия детерминирована и жадна, поэтому "
                       "$\\sum_a \\pi^*(a|s)\\, Q^*(s,a) = \\max_a Q^*(s,a)$",
            ha="center", va="center", fontsize=12.5, color=C_ACCENT, weight="bold")
    ax.text(6.3, 0.08, "Связь для оптимальной стратегии — частный случай связи для произвольной, а не отдельное определение",
            ha="center", va="center", fontsize=11, color=C_GREY)
    fig.savefig(OUT / "pi_star_collapse.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def bellman_substitution():
    """Подстановка связи 1 в связь 2: сначала уравнение для заданной стратегии, затем уравнение оптимальности."""
    fig, ax = plt.subplots(figsize=(14, 6.0))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.0); ax.axis("off")
    ax.text(7.0, 5.72, "Подставим связь 1 в связь 2 — и функция выразится через себя же",
            ha="center", va="center", fontsize=14, weight="bold", color=C_TEXT)

    rows = [(3.75, C_AGENT, "для любой стратегии $\\pi$",
             "$Q^\\pi(s,a) = \\sum_{s'} p\\,[\\, r + \\gamma\\, V^\\pi(s') \\,]$",
             "$Q^\\pi(s,a) = \\sum_{s'} p\\,[\\, r + \\gamma \\sum_{a'} \\pi(a'|s')\\, Q^\\pi(s',a') \\,]$",
             "вместо $V^\\pi(s')$ подставили $\\sum_{a'} \\pi(a'|s') Q^\\pi(s',a')$  →  уравнение Беллмана для стратегии $\\pi$"),
            (1.65, C_ACCENT, "для оптимальной $\\pi^*$",
             "$Q^*(s,a) = \\sum_{s'} p\\,[\\, r + \\gamma\\, V^*(s') \\,]$",
             "$Q^*(s,a) = \\sum_{s'} p\\,[\\, r + \\gamma\\, \\max_{a'} Q^*(s',a') \\,]$",
             "то же самое, но усреднение по $\\pi^*$ схлопнулось в максимум  →  уравнение оптимальности")]
    for y, color, tag, left, right, caption in rows:
        ax.text(0.3, y + 1.22, tag, ha="left", va="center", fontsize=12, color=color, weight="bold")
        ax.add_patch(FancyBboxPatch((0.3, y), 4.7, 1.0, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=C_LIGHT, linewidth=0))
        ax.text(2.65, y + 0.5, left, ha="center", va="center", fontsize=12.5, color=C_TEXT)
        _arrow(ax, (5.15, y + 0.5), (6.15, y + 0.5), color, lw=2.4)
        ax.add_patch(FancyBboxPatch((6.3, y), 7.4, 1.0, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor="white", linewidth=2.2, edgecolor=color))
        ax.text(10.0, y + 0.5, right, ha="center", va="center", fontsize=13, color=C_TEXT)
        ax.text(7.0, y - 0.28, caption, ha="center", va="center", fontsize=11, color=C_GREY)

    ax.text(7.0, 0.75, "Слева и справа — одна и та же неизвестная функция. Это и есть уравнение Беллмана.",
            ha="center", va="center", fontsize=12.5, color=C_ACCENT, weight="bold")
    ax.text(7.0, 0.36, "Отличие двух уравнений ровно одно: $\\sum_{a'} \\pi(a'|s')$ против $\\max_{a'}$",
            ha="center", va="center", fontsize=11, color=C_GREY)
    ax.text(7.0, 0.02, "Так же подставляется и наоборот: "
                       "$V^\\pi(s) = \\sum_a \\pi(a|s) \\sum_{s'} p\\,[r + \\gamma V^\\pi(s')]$,   "
                       "$V^*(s) = \\max_a \\sum_{s'} p\\,[r + \\gamma V^*(s')]$",
            ha="center", va="center", fontsize=10.5, color=C_GREY)
    fig.savefig(OUT / "bellman_substitution.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def course_map():
    blocks = [
        ("Основы", C_GREY, ["1. Знакомство с RL", "2. Ключевые понятия,\n    построение среды",
                            "3. Алгоритмы RL:\n    value based", "4. Алгоритмы RL:\n    policy based"]),
        ("Deep RL", C_AGENT, ["5. Введение в Deep RL", "6. DQN", "7. Deep Policy Gradient", "8. Actor-Critic"]),
        ("Продвинутые методы", C_ENV, ["9. TRPO → PPO", "10. DDPG → TD3 → LSTM-TD3",
                                       "11. Model-based RL, ч. 1", "12. Model-based RL, ч. 2"]),
        ("Расширения и проект", C_REWARD, ["13. Иерархический RL", "14. Проектная работа:\n      выбор темы",
                                          "15. Multi-agent RL", "16. Трансформеры в RL,\n      защита проектов"]),
    ]
    fig, ax = plt.subplots(figsize=(14, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w = 0.225
    gap = 0.03
    for k, (title, color, items) in enumerate(blocks):
        x = 0.01 + k * (w + gap)
        _box(ax, (x, 0.85), w, 0.12, title, color, fontsize=13.5)
        ax.add_patch(FancyBboxPatch((x, 0.04), w, 0.75, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    linewidth=1.5, edgecolor=color, facecolor="white"))
        y = 0.69
        for item in items:
            ax.text(x + 0.015, y, item, ha="left", va="center", fontsize=11.5, color=C_TEXT, linespacing=1.4)
            y -= 0.175
        if k < len(blocks) - 1:
            ax.text(x + w + gap / 2, 0.91, "→", ha="center", va="center", fontsize=18, color=C_GREY)
    fig.tight_layout()
    fig.savefig(OUT / "course_map.png", dpi=DPI)
    plt.close(fig)


def rl_origins():
    """Две ветки, из которых вырос RL: психология обучения и оптимальное управление."""
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # верхняя ветка: психология
    _box(ax, (0.01, 0.80), 0.2, 0.11, "Психология\nобучения", C_REWARD, fontsize=12.5)
    psych = [
        (0.24, "1890-1900-е\nПавлов", "условный рефлекс:\nстимул → реакция"),
        (0.43, "1898-1911\nТорндайк", "закон эффекта:\nдействие с приятным\nпоследствием повторяется"),
        (0.62, "1930-50-е\nСкиннер", "оперантное обусловливание,\nтермин «подкрепление»\n(reinforcement)"),
    ]
    for x, name, desc in psych:
        _box(ax, (x, 0.80), 0.16, 0.11, name, C_LIGHT, fontsize=10.5, text_color=C_TEXT)
        ax.text(x + 0.08, 0.77, desc, ha="center", va="top", fontsize=9, color=C_TEXT)
    for x0, x1 in ((0.21, 0.24), (0.40, 0.43), (0.59, 0.62)):
        _arrow(ax, (x0, 0.855), (x1, 0.855), C_GREY, lw=1.5)

    # нижняя ветка: оптимальное управление и ранний ИИ
    _box(ax, (0.01, 0.30), 0.2, 0.11, "Оптимальное\nуправление и ИИ", C_AGENT, fontsize=12.5)
    ctrl = [
        (0.24, "1950-е\nБеллман", "динамическое\nпрограммирование,\nмарковские процессы решений"),
        (0.43, "1954-61\nМинский", "обучающаяся машина\nSNARC; проблема\ncredit assignment"),
        (0.62, "1970-80-е\nКлопф, Саттон,\nБарто", "«гедонистические» нейроны,\nactor-critic,\nTD-обучение (1988)"),
    ]
    for x, name, desc in ctrl:
        _box(ax, (x, 0.30), 0.16, 0.11, name, C_LIGHT, fontsize=10.5, text_color=C_TEXT)
        ax.text(x + 0.08, 0.27, desc, ha="center", va="top", fontsize=9, color=C_TEXT)
    for x0, x1 in ((0.21, 0.24), (0.40, 0.43), (0.59, 0.62)):
        _arrow(ax, (x0, 0.355), (x1, 0.355), C_GREY, lw=1.5)

    # слияние
    _box(ax, (0.82, 0.50), 0.17, 0.16, "Reinforcement\nLearning\n1980-90-е", C_ENV, fontsize=12.5)
    ax.text(0.99, 0.47, "Q-learning (Уоткинс, 1989),\nTD-Gammon (Тезауро, 1992),\n"
                         "учебник Саттона и Барто (1998)", ha="right", va="top", fontsize=9, color=C_TEXT)
    _arrow(ax, (0.78, 0.855), (0.86, 0.67), C_REWARD, rad=-0.2, lw=2.2)
    _arrow(ax, (0.78, 0.355), (0.815, 0.53), C_AGENT, rad=-0.25, lw=2.2)

    ax.text(0.5, 0.03,
            "Слово «подкрепление» пришло из психологии; математика (ценность состояния, уравнения Беллмана) — "
            "из теории управления.\nRL как отдельная область появился, когда эти две линии соединились.",
            ha="center", va="bottom", fontsize=10, color=C_GREY, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "rl_origins.png", dpi=DPI)
    plt.close(fig)

def markov_chain():
    """Марковская цепь «день студента»: 4 состояния, вероятности переходов на стрелках."""
    import numpy as np
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")

    pos = {"Лекция": (0.2, 0.72), "Соцсети": (0.2, 0.22), "Сон": (0.62, 0.22), "Экзамен\nсдан": (0.62, 0.72)}
    colors = {"Лекция": C_AGENT, "Соцсети": C_ACCENT, "Сон": C_PURPLE, "Экзамен\nсдан": C_ENV}
    r = 0.09
    for name, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), r, facecolor=colors[name], edgecolor="white", lw=2, zorder=3))
        ax.text(x, y, name, ha="center", va="center", fontsize=11, color="white", weight="bold", zorder=4)

    def edge(a, b, p, rad=0.0, off=(0, 0)):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        dx, dy = x1 - x0, y1 - y0
        d = (dx ** 2 + dy ** 2) ** 0.5
        p0 = (x0 + dx / d * r, y0 + dy / d * r)
        p1 = (x1 - dx / d * r, y1 - dy / d * r)
        arr = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=18, lw=2, color=C_GREY,
                              connectionstyle=f"arc3,rad={rad}", zorder=2)
        ax.add_patch(arr)
        mx, my = (p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1]
        ax.text(mx, my, p, ha="center", va="center", fontsize=11, color=C_TEXT, weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=5)

    edge("Лекция", "Соцсети", "0.5", rad=0.3, off=(-0.05, 0))
    edge("Соцсети", "Лекция", "0.3", rad=0.3, off=(0.05, 0))
    edge("Лекция", "Экзамен\nсдан", "0.3", off=(0, 0.04))
    edge("Лекция", "Сон", "0.2", rad=0.15, off=(0.06, 0.03))
    edge("Соцсети", "Сон", "0.7", off=(0, -0.04))
    edge("Сон", "Лекция", "1.0", rad=0.15, off=(-0.06, -0.03))

    # петля у «Экзамен сдан» (терминальное состояние)
    ax.annotate("", xy=(0.66, 0.815), xytext=(0.58, 0.815),
                arrowprops=dict(arrowstyle="-|>", color=C_GREY, lw=2, connectionstyle="arc3,rad=-1.8"))
    ax.text(0.62, 0.93, "1.0", ha="center", va="center", fontsize=11, color=C_TEXT, weight="bold")

    ax.text(0.97, 0.5,
            "Марковская цепь:\nсостояния + вероятности\nпереходов между ними.\n\n"
            "Из каждого состояния\nсумма исходящих\nвероятностей равна 1.",
            ha="right", va="center", fontsize=10.5, color=C_TEXT, linespacing=1.5)
    fig.tight_layout()
    fig.savefig(OUT / "markov_chain.png", dpi=DPI)
    plt.close(fig)


def cem_loop():
    """Три шага метода Cross-Entropy: сыграть -> отобрать элиту -> подстроить политику."""
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.16)
    ax.axis("off")

    panels = [(0.03, "1. Сыграть", C_AGENT), (0.37, "2. Отобрать элиту", C_ENV),
              (0.71, "3. Подстроить политику", C_REWARD)]
    pw = 0.26
    for x0, title, color in panels:
        _box(ax, (x0, 0.83), pw, 0.11, title, color, fontsize=13)

    # Облако эпизодов: y — return. Большинство внизу, несколько удачных вверху.
    n = 34
    xs = rng.uniform(0.04, 0.24, n)
    ys = np.concatenate([rng.uniform(0.30, 0.45, n - 4), rng.uniform(0.62, 0.72, 4)])
    thr = 0.55

    # Панель 1: все эпизоды одинаковым цветом
    ax.scatter(xs + 0.005, ys, s=42, color=C_AGENT, alpha=0.85, zorder=3)
    ax.text(0.16, 0.20, "$K$ эпизодов\nтекущей политикой", ha="center", va="top",
            fontsize=10.5, color=C_TEXT, linespacing=1.5)
    ax.annotate("", xy=(0.028, 0.72), xytext=(0.028, 0.30),
                arrowprops=dict(arrowstyle="-|>", color=C_GREY, lw=1.6))
    ax.text(0.019, 0.51, "return", ha="center", va="center", fontsize=9.5,
            color=C_GREY, rotation=90)

    # Панель 2: те же точки, порог, элита выделена
    xs2 = xs + 0.34
    elite = ys >= thr
    ax.scatter(xs2[~elite], ys[~elite], s=38, color=C_GREY, alpha=0.35, zorder=3)
    ax.scatter(xs2[elite], ys[elite], s=95, color=C_ENV, alpha=0.95, zorder=4,
               edgecolors="white", linewidths=1.2)
    ax.plot([0.37, 0.63], [thr, thr], ls="--", lw=1.8, color=C_ACCENT, zorder=2)
    ax.text(0.632, thr, "порог", ha="left", va="center", fontsize=10,
            color=C_ACCENT, weight="bold")
    ax.text(0.50, 0.20, "квантиль уровня $q$:\nоставляем только лучшие", ha="center", va="top",
            fontsize=10.5, color=C_TEXT, linespacing=1.5)

    # Панель 3: строка политики до и после
    for x0, label, probs, color in [(0.74, "было", [0.25, 0.25, 0.25, 0.25], C_GREY),
                                    (0.87, "стало", [0.05, 0.70, 0.15, 0.10], C_REWARD)]:
        ax.text(x0 + 0.045, 0.70, label, ha="center", va="bottom", fontsize=10.5,
                color=C_TEXT, weight="bold")
        for k, pr in enumerate(probs):
            h = pr * 0.42
            ax.add_patch(Rectangle((x0 + k * 0.024, 0.26), 0.019, h,
                                   facecolor=color, edgecolor="none"))
        ax.text(x0 + 0.045, 0.235, "←  ↓  →  ↑", ha="center", va="top", fontsize=10,
                color=C_GREY)
    ax.text(0.86, 0.16, "частоты действий элиты\nстановятся новой политикой", ha="center",
            va="top", fontsize=10.5, color=C_TEXT, linespacing=1.5)

    # Возврат к шагу 1 — дугой поверх панелей, чтобы не задевать подписи
    _arrow(ax, (0.90, 0.96), (0.13, 0.96), C_GREY, rad=0.10, lw=2.0)
    ax.text(0.515, 1.11, "и снова, уже с новой политикой", ha="center", va="center",
            fontsize=11.5, color=C_GREY, weight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "cem_loop.png", dpi=DPI)
    plt.close(fig)


def env_anatomy():
    """Устройство среды Gymnasium: что должен реализовать класс gym.Env."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.03, 0.06), 0.94, 0.88, boxstyle="round,pad=0.01,rounding_size=0.03",
                                linewidth=2, edgecolor=C_ENV, facecolor="white"))
    ax.text(0.5, 0.88, "class MyEnv(gym.Env)", ha="center", va="center", fontsize=15, weight="bold", color=C_ENV,
            family="monospace")
    rows = [
        ("observation_space", "что видит агент: Discrete(16), Box(low, high, shape), Dict, ...", C_AGENT),
        ("action_space", "что агент может делать: Discrete(4), Box(-1, 1, (2,)), ...", C_AGENT),
        ("reset(seed)", "начать эпизод, вернуть obs, info; seed задаёт self.np_random", C_ENV),
        ("step(action)", "один шаг: вернуть obs, reward, terminated, truncated, info", C_ENV),
        ("render() / close()", "картинка или текст для человека; освободить ресурсы", C_GREY),
    ]
    y = 0.72
    for name, desc, color in rows:
        _box(ax, (0.06, y - 0.05), 0.40, 0.10, name, color, fontsize=10.5, radius=0.02)
        ax.text(0.49, y, desc, ha="left", va="center", fontsize=11, color=C_TEXT)
        y -= 0.145
    fig.tight_layout()
    fig.savefig(OUT / "env_anatomy.png", dpi=DPI)
    plt.close(fig)


def wrapper_onion():
    """Обёртки: среда как луковица. gym.make сам добавляет три стандартных слоя."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    layers = [
        ("RecordEpisodeStatistics", C_PURPLE, "ваша обёртка: складывает return и длину эпизода в info"),
        ("TimeLimit(max_episode_steps=500)", C_REWARD, "обрывает эпизод: truncated=True"),
        ("OrderEnforcing", C_TEAL, "ругается, если step() вызван до reset()"),
        ("PassiveEnvChecker", C_TEAL, "проверяет типы наблюдений и наград"),
        ("CartPoleEnv", C_ENV, "сама среда: env.unwrapped"),
    ]
    n = len(layers)
    for i, (name, color, _) in enumerate(layers):
        pad = 0.035 * i
        ax.add_patch(FancyBboxPatch((0.04 + pad, 0.06 + pad * 1.6), 0.50 - 2 * pad, 0.86 - pad * 3.2,
                                    boxstyle="round,pad=0.01,rounding_size=0.03",
                                    linewidth=2.5, edgecolor=color, facecolor="white"))
        top = 0.06 + pad * 1.6 + 0.86 - pad * 3.2
        ax.text(0.29, top - 0.035, name, ha="center", va="center", fontsize=9.5,
                color=color, weight="bold", family="monospace")
    ax.text(0.29, 0.42, "obs, reward,\nterminated, truncated", ha="center", va="center", fontsize=9, color=C_GREY)
    y = 0.84
    for name, color, desc in layers:
        ax.text(0.58, y, "■", color=color, fontsize=14, va="center")
        ax.text(0.61, y, desc, fontsize=11, va="center", color=C_TEXT)
        y -= 0.13
    ax.text(0.58, 0.14, "gym.make(...) добавляет три нижних слоя сам,\nостальные — вы, снаружи внутрь",
            fontsize=10.5, color=C_GREY, va="center")
    fig.tight_layout()
    fig.savefig(OUT / "wrapper_onion.png", dpi=DPI)
    plt.close(fig)


def reward_types():
    """Разреженная и плотная награда на одной траектории."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    t = np.arange(0, 21)
    sparse = np.zeros_like(t, dtype=float); sparse[-1] = 1.0
    path = np.array([20, 19, 18, 17, 16, 15, 16, 17, 16, 15, 14, 13, 12, 11, 10, 8, 6, 4, 3, 1, 0])
    dist = path / 20                                # расстояние до цели (с небольшим крюком)
    dense = np.append(dist[:-1] - dist[1:], 0.0) - 0.02   # приближение к цели минус штраф за шаг
    dense[-1] += 1.0
    for ax, y, title, color in ((axes[0], sparse, "разреженная: 0, 0, 0, ..., 1", C_REWARD),
                                (axes[1], dense, "плотная: подсказка на каждом шаге", C_AGENT)):
        ax.bar(t, y, color=color, width=0.8)
        ax.set_title(title, fontsize=12); ax.set_xlabel("шаг эпизода"); ax.set_ylabel("награда")
        ax.axhline(0, color=C_GREY, lw=0.8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "reward_types.png", dpi=DPI)
    plt.close(fig)



def observation_vs_state():
    """Состояние и наблюдение: два разных состояния могут выглядеть одинаково."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # два состояния слева
    _box(ax, (0.04, 0.60), 0.24, 0.26, "Состояние A\nшест падает вправо,\nугол +3°", C_ENV, fontsize=10.5, radius=0.02)
    _box(ax, (0.04, 0.14), 0.24, 0.26, "Состояние B\nшест возвращается,\nугол +3°", C_ENV, fontsize=10.5, radius=0.02)
    # датчик
    _box(ax, (0.40, 0.37), 0.20, 0.26, "Датчик\n(только угол)", C_GREY, fontsize=11, radius=0.02)
    _arrow(ax, (0.28, 0.73), (0.40, 0.55), C_GREY, lw=2)
    _arrow(ax, (0.28, 0.27), (0.40, 0.45), C_GREY, lw=2)
    # наблюдение справа
    _box(ax, (0.72, 0.37), 0.24, 0.26, "Наблюдение\n«угол = +3°»", C_AGENT, fontsize=11, radius=0.02)
    _arrow(ax, (0.60, 0.50), (0.72, 0.50), C_AGENT, lw=2.5)
    ax.text(0.84, 0.28, "одно и то же —\nа действия нужны разные", ha="center", va="top", fontsize=10.5,
            color=C_ACCENT, weight="bold")
    ax.text(0.5, 0.06, "Лекарства: добавить в наблюдение историю (стек кадров, разность) или дать агенту память",
            ha="center", va="center", fontsize=10.5, color=C_TEXT)
    ax.text(0.5, 0.95, "Наблюдение ≠ состояние: частичная наблюдаемость (POMDP)", ha="center", va="center",
            fontsize=13, weight="bold", color=C_TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "observation_vs_state.png", dpi=DPI)
    plt.close(fig)


def action_spaces():
    """Четыре типа пространств действий с примерами."""
    cards = [
        ("Discrete(n)", C_AGENT, "одно из n действий",
         "4 направления в GridWorld\n18 кнопок Atari\nход в шахматах (с маской)"),
        ("Box(low, high, shape)", C_ENV, "вектор вещественных чисел",
         "момент на суставе робота\nугол руля и газ\nобъём заявки на бирже"),
        ("MultiDiscrete([n1, n2])", C_PURPLE, "несколько дискретных сразу",
         "кнопка + направление\nв Dota: «что» + «куда»"),
        ("Dict / Tuple", C_REWARD, "составное действие",
         "{move: Discrete(4),\n fire: Discrete(2)}"),
    ]
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    w, gap = 0.225, 0.028
    for k, (name, color, sub, examples) in enumerate(cards):
        x = 0.01 + k * (w + gap)
        _box(ax, (x, 0.74), w, 0.2, name, color, fontsize=12, radius=0.02)
        ax.add_patch(FancyBboxPatch((x, 0.05), w, 0.64, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    linewidth=1.5, edgecolor=color, facecolor="white"))
        ax.text(x + w / 2, 0.60, sub, ha="center", va="center", fontsize=11, color=color, weight="bold")
        ax.text(x + w / 2, 0.42, examples, ha="center", va="center", fontsize=10.5, color=C_TEXT, linespacing=1.5)
        ax.text(x + w / 2, 0.12, ["табличные, DQN, PPO", "policy gradient, DDPG/TD3/SAC, PPO",
                                  "чаще всего сводят к Discrete", "сводят к одному из двух"][k],
                ha="center", va="center", fontsize=9.5, color=C_GREY, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "action_spaces.png", dpi=DPI)
    plt.close(fig)


def policy_types():
    """Политика: таблица или функция, детерминированная или стохастическая."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # слева: табличная политика
    ax = axes[0]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.95, "Табличная: π[s, a]", ha="center", va="center", fontsize=13, weight="bold", color=C_AGENT)
    rows = [("s = 0", [0.7, 0.1, 0.1, 0.1]), ("s = 1", [0.0, 0.0, 1.0, 0.0]), ("s = 2", [0.25, 0.25, 0.25, 0.25]),
            ("...", None)]
    ax.text(0.30, 0.82, "←", ha="center", fontsize=12); ax.text(0.45, 0.82, "↓", ha="center", fontsize=12)
    ax.text(0.60, 0.82, "→", ha="center", fontsize=12); ax.text(0.75, 0.82, "↑", ha="center", fontsize=12)
    y = 0.70
    for name, probs in rows:
        ax.text(0.12, y, name, ha="center", va="center", fontsize=11, family="monospace", color=C_TEXT)
        if probs is not None:
            for j, p in enumerate(probs):
                ax.add_patch(Rectangle((0.24 + 0.15 * j, y - 0.05), 0.12, 0.10, facecolor=C_AGENT, alpha=0.15 + 0.85 * p,
                                       edgecolor="white"))
                ax.text(0.30 + 0.15 * j, y, f"{p:.2f}", ha="center", va="center", fontsize=9.5,
                        color="white" if p > 0.5 else C_TEXT)
        y -= 0.15
    ax.text(0.5, 0.12, "s = 1: детерминированная строка\ns = 2: ещё ничего не выучено", ha="center", va="center",
            fontsize=10, color=C_GREY)
    # справа: параметрическая
    ax = axes[1]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.95, "Параметрическая: π_θ(a | s) = softmax(f_θ(s))", ha="center", va="center", fontsize=13,
            weight="bold", color=C_ENV)
    _box(ax, (0.02, 0.42), 0.20, 0.16, "s\n(вектор,\nкартинка)", C_GREY, fontsize=9.5, radius=0.02)
    _box(ax, (0.32, 0.36), 0.30, 0.28, "f_θ\nлинейная модель\nили нейросеть", C_ENV, fontsize=10.5, radius=0.02)
    _box(ax, (0.72, 0.42), 0.26, 0.16, "softmax →\nπ(a | s)", C_AGENT, fontsize=10.5, radius=0.02)
    _arrow(ax, (0.22, 0.50), (0.32, 0.50), C_GREY, lw=2)
    _arrow(ax, (0.62, 0.50), (0.72, 0.50), C_GREY, lw=2)
    ax.text(0.5, 0.20, "обучаем веса θ градиентом (неделя 5);\nобобщает на невиденные состояния",
            ha="center", va="center", fontsize=10, color=C_GREY)
    fig.tight_layout()
    fig.savefig(OUT / "policy_types.png", dpi=DPI)
    plt.close(fig)



def return_recursion():
    """Return одного эпизода клетчатого мира: награды, веса γ^t и подсчёт G_t с конца."""
    gamma = 0.95
    cells = [8, 4, 0, 1, 2, 3]
    rewards = [-0.04, -0.04, -0.04, -0.04, 0.96]          # последний шаг: −0.04 за шаг и +1 за выход
    G = [0.0] * len(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        G[t] = rewards[t] + (gamma * G[t + 1] if t + 1 < len(rewards) else 0.0)
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    xs = np.linspace(0.08, 0.92, len(cells))
    for i, (x, c) in enumerate(zip(xs, cells)):
        color = C_ENV if c == 3 else C_AGENT
        ax.add_patch(FancyBboxPatch((x - 0.045, 0.74), 0.09, 0.16, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    linewidth=0, facecolor=color))
        ax.text(x, 0.82, f"клетка\n{c}" + (" (+1)" if c == 3 else ""), ha="center", va="center",
                fontsize=9.5, color="white", weight="bold")
        if i < len(rewards):
            _arrow(ax, (x + 0.05, 0.82), (xs[i + 1] - 0.05, 0.82), C_GREY, lw=1.5)
            ax.text((x + xs[i + 1]) / 2, 0.67, f"$r_{i}$ = {rewards[i]:+.2f}", ha="center", va="center",
                    fontsize=10.5, color=C_REWARD if rewards[i] > 0 else C_GREY,
                    weight="bold" if rewards[i] > 0 else "normal")
            ax.text((x + xs[i + 1]) / 2, 0.58, f"вес $\\gamma^{i}$ = {gamma ** i:.2f}", ha="center", va="center",
                    fontsize=8.5, color=C_GREY)
    ax.text(0.5, 0.96, "один эпизод: из старта вверх и направо к выходу", ha="center", va="center",
            fontsize=12, color=C_TEXT)
    ax.plot([0.02, 0.98], [0.49, 0.49], color=C_GREY, lw=0.8, ls=":")
    for i in range(len(rewards)):
        xm = (xs[i] + xs[i + 1]) / 2
        ax.add_patch(FancyBboxPatch((xm - 0.055, 0.29), 0.11, 0.12, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    linewidth=0, facecolor=C_ACCENT if i == 0 else C_LIGHT))
        ax.text(xm, 0.35, f"$G_{i}$ = {G[i]:+.3f}", ha="center", va="center", fontsize=10,
                color="white" if i == 0 else C_TEXT, weight="bold")
        if i + 1 < len(rewards):
            xn = (xs[i + 1] + xs[i + 2]) / 2
            _arrow(ax, (xn - 0.06, 0.35), (xm + 0.06, 0.35), C_ACCENT, lw=1.3)
            ax.text((xm + xn) / 2, 0.23, f"× $\\gamma$ + $r_{i}$", ha="center", va="center", fontsize=8.5, color=C_ACCENT)
    ax.text(0.5, 0.11, "return $G_t$ — сумма наград с шага $t$ с весами $\\gamma^k$. Считаем справа налево:  "
            "$G_4 = r_4 = 0.96$,  $G_3 = r_3 + \\gamma G_4 = 0.87$, …", ha="center", va="center", fontsize=11, color=C_TEXT)
    ax.text(0.5, 0.02, "в общем виде   $G_t = r_t + \\gamma\\, G_{t+1}$", ha="center", va="center",
            fontsize=13, color=C_ACCENT, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "return_recursion.png", dpi=DPI)
    plt.close(fig)


def from_episodes_to_steps():
    """Мост от лекции 1: Cross-Entropy оценивает эпизод целиком, а хочется оценивать каждый шаг."""
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.8); ax.axis("off")
    ax.text(3.0, 4.55, "Лекция 1: Cross-Entropy", ha="center", fontsize=13.5, weight="bold", color=C_TEXT)
    steps = [("сыграть 200\nэпизодов", C_AGENT), ("отобрать 30%\nлучших", C_ENV), ("повторять их\nдействия", C_PURPLE)]
    for i, (text, color) in enumerate(steps):
        _box(ax, (0.3 + i * 1.95, 3.2), 1.6, 0.95, text, color, fontsize=10.5, radius=0.02)
        if i < 2:
            _arrow(ax, (1.95 + i * 1.95, 3.67), (2.2 + i * 1.95, 3.67), C_GREY, lw=1.8)
    ax.plot([5.4, 5.7, 5.7, 1.1], [3.67, 3.67, 2.82, 2.82], color=C_GREY, lw=1.5)
    _arrow(ax, (1.1, 2.82), (1.1, 3.15), C_GREY, lw=1.5)
    ax.text(3.4, 2.62, "и так 25 раз", ha="center", fontsize=10.5, color=C_GREY)
    ax.text(3.0, 2.3, "оценка эпизода — одно число: дошёл или не дошёл", ha="center", fontsize=11, color=C_GREY)
    # правая часть: проблема
    ax.text(9.6, 4.55, "Что с этим не так", ha="center", fontsize=13.5, weight="bold", color=C_TEXT)
    n = 24
    for i in range(n):
        bad = i == 17
        ax.add_patch(Rectangle((6.5 + i * 0.26, 3.35), 0.22, 0.6, facecolor=C_ACCENT if bad else C_ENV,
                               edgecolor="none"))
    ax.text(6.5 + 17 * 0.26 + 0.11, 4.12, "одна ошибка", ha="center", fontsize=10, color=C_ACCENT, weight="bold")
    ax.text(9.6, 3.0, "эпизод = 100 шагов. Он «плохой» — выбрасываем целиком,\nвместе с 99 верными шагами",
            ha="center", fontsize=11, color=C_TEXT)
    _arrow(ax, (9.6, 2.5), (9.6, 1.85), C_ACCENT, lw=2.2)
    _box(ax, (6.3, 0.75), 6.6, 1.0, "Хотим оценивать не эпизод, а шаг:\nнасколько хорошо сделать это действие в этой клетке?",
         C_ACCENT, fontsize=12, radius=0.02)
    ax.text(3.0, 1.25, "сегодня: как такую оценку\nпосчитать и как из неё\nсразу получить стратегию",
            ha="center", fontsize=11.5, color=C_TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "from_episodes_to_steps.png", dpi=DPI)
    plt.close(fig)


def two_equations():
    """Два вопроса — два уравнения Беллмана: max по действиям против усреднения по стратегии."""
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.0); ax.axis("off")
    blocks = [
        (0.3, C_ACCENT, "Вопрос 1: как ходить лучше всего?",
         "$Q^*(s,a) = \\mathbb{E}\\,[\\,r + \\gamma\\, \\max_{a'} Q^*(s',a')\\,]$",
         "$\\max$: дальше агент выберет\nсамое выгодное действие",
         "ответ: оптимальная стратегия\n$\\pi^*(s) = \\arg\\max_a Q^*(s,a)$"),
        (6.8, C_AGENT, "Вопрос 2: насколько хороша стратегия $\\pi$?",
         "$V^\\pi(s) = \\sum_a \\pi(a|s)\\, \\mathbb{E}\\,[\\,r + \\gamma\\, V^\\pi(s')\\,]$",
         "$\\sum_a \\pi(a|s)$: дальше агент\nсделает то, что велит $\\pi$",
         "ответ: оценка стратегии —\nсравнить две, улучшить одну"),
    ]
    for x, color, head, formula, note, answer in blocks:
        _box(ax, (x, 4.05), 5.9, 0.75, head, color, fontsize=12.5, radius=0.02)
        ax.add_patch(FancyBboxPatch((x, 2.85), 5.9, 1.0, boxstyle="round,pad=0.02,rounding_size=0.03",
                                    facecolor=C_LIGHT, linewidth=0))
        ax.text(x + 2.95, 3.35, formula, ha="center", va="center", fontsize=14, color=C_TEXT)
        ax.text(x + 2.95, 2.25, note, ha="center", va="center", fontsize=11, color=color)
        _arrow(ax, (x + 2.95, 1.85), (x + 2.95, 1.35), C_GREY, lw=1.8)
        ax.text(x + 2.95, 0.95, answer, ha="center", va="center", fontsize=11.5, color=C_TEXT)
    ax.text(6.5, 0.15, "Отличие ровно одно:   $\\max_a$   против   $\\sum_a \\pi(a|s)$", ha="center", va="center",
            fontsize=13, color=C_ACCENT, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "two_equations.png", dpi=DPI)
    plt.close(fig)


def q_choice():
    """Принцип оптимальности Беллмана на пальцах: известны Q*(s, a) для трёх действий — выбираем наибольшее."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.scatter([0.16], [0.56], s=2600, color=C_AGENT, zorder=3)
    ax.text(0.16, 0.56, "s", ha="center", va="center", fontsize=18, color="white", weight="bold", zorder=4)
    items = [(0.86, "a = 0", "$Q^*(s, 0) = +3$", "больше +3 отсюда не набрать", C_GREY),
             (0.56, "a = 1", "$Q^*(s, 1) = +10$", "есть стратегия, которая набирает +10", C_ACCENT),
             (0.26, "a = 2", "$Q^*(s, 2) = -1$", "в среднем потеряем 1", C_GREY)]
    for y, name, q, note, color in items:
        _arrow(ax, (0.21, 0.56 + (y - 0.56) * 0.25), (0.36, y), color, lw=3.5 if color == C_ACCENT else 1.8)
        ax.text(0.28, 0.56 + (y - 0.56) * 0.62 + 0.04, name, ha="center", va="center", fontsize=10, color=color)
        _box(ax, (0.37, y - 0.08), 0.24, 0.16, q, color, fontsize=13, radius=0.02)
        ax.text(0.64, y, note, ha="left", va="center", fontsize=10.5, color=C_TEXT if color == C_ACCENT else C_GREY)
    ax.text(0.5, 0.0, "жадный выбор $\\pi^*(s) = \\arg\\max_a Q^*(s, a)$: здесь $a = 1$.\nЛучше по определению $Q^*$ не бывает.",
            ha="center", va="bottom", fontsize=11, color=C_ACCENT, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "q_choice.png", dpi=DPI)
    plt.close(fig)


def lottery_mdp():
    """MDP «Колобок и лотерея» из учебника ШАД: одно состояние, два действия, редкий большой выигрыш."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.scatter([0.16], [0.60], s=5200, color=C_AGENT, zorder=3)
    ax.text(0.16, 0.60, "s:\nу киоска", ha="center", va="center", fontsize=12, color="white", weight="bold", zorder=4)
    # действие «купить билет» — точка, из которой среда выбирает исход
    ax.scatter([0.46], [0.60], s=380, color=C_TEXT, zorder=3)
    _arrow(ax, (0.215, 0.60), (0.435, 0.60), C_REWARD, lw=3)
    ax.text(0.33, 0.68, "«купить билет»\n$r = -10$", ha="center", va="center", fontsize=11, color=C_REWARD, weight="bold")
    ax.add_patch(FancyArrowPatch((0.46, 0.635), (0.185, 0.675), arrowstyle="-|>", mutation_scale=22, lw=2.2, color=C_ENV,
                                 connectionstyle="arc3,rad=0.6"))
    ax.text(0.34, 0.92, "с вероятностью $p$ — проиграл,\nснова у киоска ($s' = s$)", ha="center", va="center", fontsize=10, color=C_ENV)
    _arrow(ax, (0.475, 0.575), (0.66, 0.40), C_ENV, lw=2.2)
    ax.text(0.62, 0.55, "с вероятностью $1-p$ —\nвыигрыш", ha="center", va="center", fontsize=10, color=C_ENV)
    _box(ax, (0.67, 0.30), 0.28, 0.16, "выигрыш: +1000\n(эпизод окончен)", C_ENV, fontsize=11.5, radius=0.02)
    # действие «не покупать»
    _arrow(ax, (0.16, 0.48), (0.16, 0.24), C_GREY, lw=2.0)
    ax.text(0.175, 0.36, "«не покупать»: $r = 0$", ha="left", va="center", fontsize=10.5, color=C_GREY, weight="bold")
    _box(ax, (0.02, 0.06), 0.28, 0.14, "ушёл домой\n(эпизод окончен)", C_GREY, fontsize=11, radius=0.02)
    ax.text(0.66, 0.16, "$Q^*(s, \\text{купить}) = -10 + \\gamma\\,[\\,p \\cdot \\max(Q^*(s, \\text{купить}),\\, 0) + (1-p)\\cdot 1000\\,]$",
            ha="center", va="center", fontsize=10.5, color=C_ACCENT, weight="bold")
    ax.text(0.66, 0.06, "($Q^*(s, \\text{не покупать}) = 0$; при $\\gamma = 1$ и $p = 0.99$ решение $Q^*(s, \\text{купить}) = 0$)",
            ha="center", va="center", fontsize=9.5, color=C_GREY)
    fig.tight_layout()
    fig.savefig(OUT / "lottery_mdp.png", dpi=DPI)
    plt.close(fig)


def vi_update():
    """Одна строка кода value iteration и формула, которую она считает, часть в часть."""
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.4); ax.axis("off")
    C_R, C_G, C_P = C_REWARD, C_PURPLE, C_ENV
    ax.text(6.5, 5.05, "Одна итерация: формула и код — это одно и то же", ha="center", fontsize=14,
            weight="bold", color=C_TEXT)

    # формула по частям, чтобы куски стояли ровно над кусками кода
    parts_formula = [(1.05, "$Q_{k+1}(s,a)\;=$", C_TEXT), (3.45, "$r(s,a)$", C_R),
                     (5.0, "$+\;\\gamma$", C_G), (6.55, "$\\sum_{s'} p(s'|s,a)\\, V_k(s')$", C_P)]
    parts_code = [(1.05, "Q_new", C_TEXT), (2.55, "=", C_TEXT), (3.45, "R", C_R),
                  (4.55, "+", C_TEXT), (5.0, "GAMMA", C_G), (6.0, "*", C_TEXT), (6.75, "(P @ V)", C_P)]
    for x, text, color in parts_formula:
        ax.text(x, 4.15, text, ha="left", va="center", fontsize=16, color=color)
    ax.add_patch(FancyBboxPatch((0.7, 2.85), 11.6, 0.85, boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=C_LIGHT, linewidth=0))
    for x, text, color in parts_code:
        ax.text(x, 3.28, text, ha="left", va="center", fontsize=15, color=color,
                family="monospace", weight="bold" if color != C_TEXT else "normal")
    for x0, x1 in [(3.45, 3.45), (5.0, 5.0), (6.55, 6.75)]:
        ax.plot([x0 + 0.15, x1 + 0.15], [3.95, 3.75], color=C_GREY, lw=1, ls=":")

    ax.text(1.0, 2.35, "$V_k$ — лучшее, что обещает текущее приближение:", ha="left", fontsize=12, color=C_TEXT)
    ax.text(8.0, 2.35, "V = Q.max(axis=1)", ha="left", fontsize=13, color=C_TEXT, family="monospace")
    ax.text(8.0, 1.95, "(максимум по действиям — по второй оси)", ha="left", fontsize=10, color=C_GREY)

    rows = [("R", "(12, 4)", "награда за шаг для каждой пары «клетка, действие»", C_R),
            ("V", "(12,)", "по одному числу на клетку", C_P),
            ("P", "(12, 4, 12)", "вероятности: куда попадём из каждой пары", C_P),
            ("P @ V", "(12, 4)", "средняя ценность следующей клетки", C_P),
            ("Q_new", "(12, 4)", "48 чисел — всё приближение целиком", C_TEXT)]
    ax.text(1.0, 1.45, "формы массивов", ha="left", fontsize=12, weight="bold", color=C_AGENT)
    for i, (name, shape, text, color) in enumerate(rows):
        y = 1.05 - 0.26 * i
        ax.text(1.0, y, name, ha="left", va="center", fontsize=11.5, color=color, family="monospace", weight="bold")
        ax.text(2.6, y, shape, ha="left", va="center", fontsize=11.5, color=C_TEXT, family="monospace")
        ax.text(4.6, y, text, ha="left", va="center", fontsize=11.5, color=C_GREY)
    ax.text(12.3, 0.55, "одна строка пересчитывает\nвсе 48 чисел сразу", ha="right", va="center",
            fontsize=12.5, color=C_ACCENT, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "vi_update.png", dpi=DPI)
    plt.close(fig)


def policy_iteration_loop():
    """Зачем оценивать стратегию: цикл «оценил — улучшил» (policy iteration, неделя 3)."""
    fig, ax = plt.subplots(figsize=(12.5, 3.9))
    ax.set_xlim(0, 12.5); ax.set_ylim(0.7, 4.6); ax.axis("off")
    ax.text(4.6, 4.3, "Зачем считать ценность стратегии", ha="center", fontsize=14, weight="bold", color=C_TEXT)
    _box(ax, (0.5, 2.4), 3.5, 1.1, "Оценить\n$V^\\pi$, $Q^\\pi$ для текущей $\\pi$", C_AGENT, fontsize=12.5, radius=0.02)
    _box(ax, (5.2, 2.4), 3.5, 1.1, "Улучшить\n$\\pi \\leftarrow \\arg\\max_a Q^\\pi$", C_ENV, fontsize=12.5, radius=0.02)
    _arrow(ax, (4.1, 2.95), (5.1, 2.95), C_GREY, lw=2.2)
    ax.plot([6.95, 6.95, 2.25, 2.25], [2.35, 1.75, 1.75, 2.35], color=C_GREY, lw=1.8)
    _arrow(ax, (2.25, 1.9), (2.25, 2.35), C_GREY, lw=1.8)
    ax.text(4.6, 1.5, "повторяем, пока стратегия меняется — это policy iteration, неделя 3",
            ha="center", fontsize=11.5, color=C_GREY)
    ax.text(4.6, 0.95, "новая стратегия гарантированно не хуже старой", ha="center", fontsize=12,
            color=C_TEXT, weight="bold")
    _box(ax, (9.3, 2.05), 2.9, 1.8, "на нашем мире:\n\nслучайная  −0.67\n↓ один шаг\nжадная  +0.50",
         C_ACCENT, fontsize=12, radius=0.02)
    ax.text(10.75, 1.6, "(это уже оптимум)", ha="center", fontsize=10.5, color=C_GREY)
    fig.tight_layout()
    fig.savefig(OUT / "policy_iteration_loop.png", dpi=DPI)
    plt.close(fig)


def bellman_family():
    """Одно уравнение — весь курс: какие методы что подставляют в уравнение Беллмана."""
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, (0.30, 0.42), 0.40, 0.18, "Уравнение Беллмана\n$Q(s,a) = \\mathbb{E}\\,[\\,r + \\gamma\\, Q(s', a')\\,]$", C_TEXT, fontsize=13)
    items = [
        ((0.02, 0.76), "Динамическое\nпрограммирование (нед. 3)", C_ENV, "знаем $p(s'|s,a)$ и $r$: решаем\nуравнение простой итерацией"),
        ((0.36, 0.76), "Monte-Carlo (нед. 3)", C_AGENT, "вместо $\\mathbb{E}$ — среднее\nпо целым эпизодам"),
        ((0.70, 0.76), "Q-learning, SARSA, TD\n(нед. 3)", C_AGENT, "вместо $\\mathbb{E}$ — один переход $(s, a, r, s')$:\nсдвигаемся к таргету $r + \\gamma Q(s', a')$"),
        ((0.02, 0.06), "DQN (нед. 6)", C_PURPLE, "вместо таблицы $Q$ — нейросеть,\nневязка уравнения — функция потерь"),
        ((0.36, 0.06), "Actor-Critic, PPO\n(нед. 8–9)", C_PURPLE, "критик учит $Q$ или $V$ по Беллману,\nактор улучшает стратегию"),
        ((0.70, 0.06), "Model-based (нед. 11–12)", C_REWARD, "учим $p(s'|s,a)$ и $r$ по данным,\nдальше как в DP"),
    ]
    for (x, y), name, color, desc in items:
        _box(ax, (x, y), 0.28, 0.12, name, color, fontsize=11, radius=0.02)
        ax.text(x + 0.14, y - 0.035 if y > 0.5 else y + 0.155, desc, ha="center", va="top" if y > 0.5 else "bottom",
                fontsize=9.5, color=C_TEXT)
        cx, cy = x + 0.14, (y if y > 0.5 else y + 0.12)
        _arrow(ax, (0.5, 0.60 if y > 0.5 else 0.42), (cx, cy + (0 if y > 0.5 else 0.0)), C_GREY, lw=1.2)
    fig.tight_layout()
    fig.savefig(OUT / "bellman_family.png", dpi=DPI)
    plt.close(fig)


# ---- лекция 3: обучение без модели ---------------------------------------------------------------


def value_meaning():
    """Ценность = средний return: V(s) — из клетки по стратегии, Q(s, a) — то же с заданным первым шагом."""
    import sys
    sys.path.insert(0, str(OUT.parent / "02-environments" / "lecture"))
    from gridworld import GridWorld, mdp_matrices, solve_q_star, discounted_return    # noqa: E402
    from gridworld_plots import draw_grid                                            # noqa: E402

    env = GridWorld()
    Q = solve_q_star(*mdp_matrices(env))
    pi = Q.argmax(axis=1)

    def episode(seed, first=None):                    # эпизод из старта по π*; first — заданный первый шаг
        env.reset(seed=seed)
        s, states, rewards = env.start, [env.start], []
        for t in range(60):
            s, r, terminated, _, _ = env.step(int(first if t == 0 and first is not None else pi[s]))
            states.append(s); rewards.append(r)
            if terminated:
                break
        return states, rewards

    def center(s):
        r, c = divmod(s, env.n_cols)
        return c + 0.5, r + 0.5

    def route(ax, cells, color, lw=3.0):
        for a, b in zip(cells[:-1], cells[1:]):
            end = env.is_terminal(b)                  # в клетке выхода стоит «+1» — не наезжаем на надпись
            ax.add_patch(FancyArrowPatch(center(a), center(b), arrowstyle="-|>", mutation_scale=16, lw=lw,
                                         color=color, shrinkA=9, shrinkB=24 if end else 9))

    rows = [(None, [11, 2, 5, 1], "$V(8)$ — сколько в среднем соберём из старта",
             f"по тысячам эпизодов:  $V^*(8)$ = {Q[8].max():+.2f}"),
            (2, [2, 8, 7, 4], "$Q(8, →)$ — то же, но первый шаг задан: «вправо»",
             f"по тысячам эпизодов:  $Q^*(8, →)$ = {Q[8, 2]:+.2f}  — меньше $V^*(8)$:\nшаг вправо из старта не лучший")]
    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.65], hspace=0.3, wspace=0.04)
    fig.suptitle("Ценность — это средний return:  $G = r_0 + \\gamma r_1 + \\gamma^2 r_2 + \\dots$",
                 fontsize=14.5, weight="bold", color=C_TEXT, y=0.99)
    for i, (first, seeds, head, exact) in enumerate(rows):
        ax_map, ax_txt = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
        draw_grid(env, ax_map, start_label=False)
        ax_map.text(0.5, 2.85, "старт", ha="center", va="center", fontsize=8.5, color=C_GREY)
        if first is None:
            route(ax_map, [8, 4, 0, 1, 2, 3], C_AGENT)
            ax_map.set_title("обычный путь стратегии: вверх и вправо", fontsize=10, color=C_GREY)
        else:
            route(ax_map, [8, 9], C_ACCENT, lw=3.4)
            ax_map.add_patch(FancyArrowPatch((1.5, 2.62), (0.5, 2.62), arrowstyle="-|>", mutation_scale=14, lw=1.8,
                                             color=C_GREY, linestyle="--", shrinkA=9, shrinkB=9))
            route(ax_map, [8, 4, 0, 1, 2, 3], C_AGENT)
            ax_map.set_title("красный шаг задан, дальше — по стратегии", fontsize=10, color=C_GREY)
        ax_txt.set_xlim(0, 1); ax_txt.set_ylim(0, 1); ax_txt.axis("off")
        ax_txt.text(0.03, 0.95, head, ha="left", va="center", fontsize=13, weight="bold", color=C_TEXT)
        returns = []
        for k, seed in enumerate(seeds):
            states, rewards = episode(seed, first)
            G = discounted_return(rewards)
            returns.append(G)
            y = 0.79 - 0.115 * k
            ax_txt.text(0.03, y, f"эпизод {k + 1}", ha="left", va="center", fontsize=11, color=C_TEXT)
            for t, r in enumerate(rewards):                  # каждый шаг — квадратик, последний — выход
                last = t == len(rewards) - 1
                color = (C_ENV if r > 0 else C_ACCENT) if last else ("#c9c9c9" if not (first is not None and t == 0) else C_ACCENT)
                ax_txt.add_patch(Rectangle((0.19 + t * 0.036, y - 0.035), 0.03, 0.07, facecolor=color, edgecolor="none"))
            ax_txt.text(0.19 + len(rewards) * 0.036 + 0.02, y, f"{len(rewards)} шагов,  G = {G:+.2f}",
                        ha="left", va="center", fontsize=11.5, color=C_TEXT, weight="bold")
        ax_txt.text(0.03, 0.24, f"среднее четырёх:  {np.mean(returns):+.2f}", ha="left", va="center", fontsize=12.5,
                    color=C_AGENT, weight="bold")
        ax_txt.text(0.03, 0.07, exact, ha="left", va="center", fontsize=11.5, color=C_ACCENT)
    fig.text(0.5, -0.01, "квадратик — шаг: серый — по стратегии (−0.04), красный — заданный первый, зелёный — вход в выход (+1).\n"
             "Ветер удлиняет одни эпизоды и укорачивает другие, поэтому ценность — среднее по многим", ha="center", fontsize=11, color=C_GREY)
    fig.savefig(OUT / "value_meaning.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _four_cases_layout(fig, gs, head_y, letter="V"):
    """Подписи столбцов (стратегия) и строк (среда) для картинок 2 × 2 лекции 3; letter — V или Q."""
    axes = [[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)]
    for j, text in enumerate([f"стратегия «бросаю кубик»:  ${letter}^\\pi$", f"лучшая стратегия:  ${letter}^*$"]):
        box = axes[0][j].get_position()
        fig.text((box.x0 + box.x1) / 2, head_y, text, ha="center", va="center", fontsize=14, weight="bold",
                 color=C_AGENT if j == 0 else C_ACCENT)
    for i, text in enumerate(["с ветром\n0.8 / 0.1 / 0.1", "без ветра"]):
        box = axes[i][0].get_position()
        fig.text(0.015, (box.y0 + box.y1) / 2, text, ha="left", va="center", fontsize=13, weight="bold", color=C_ENV)
    return axes


def values_four_cases():
    """V^π «кубика» против V* — в мире с ветром и без: ценность зависит и от стратегии, и от среды."""
    import sys
    sys.path.insert(0, str(OUT.parent / "02-environments" / "lecture"))
    from gridworld import GridWorld, mdp_matrices, solve_q_star, uniform_policy, ARROWS, GAMMA    # noqa: E402
    from gridworld_plots import plot_values                                                   # noqa: E402

    fig = plt.figure(figsize=(12.5, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.1, left=0.14, right=0.98, top=0.9, bottom=0.2)
    axes = _four_cases_layout(fig, gs, head_y=0.95)
    captions = {(0, 0): "среднее по кубику и по ветру", (0, 1): "лучшее действие, среднее по ветру",
                (1, 0): "среднее только по кубику", (1, 1): "никаких средних: один лучший путь"}
    start_star = {}
    for i, noise in enumerate([0.1, 0.0]):
        env = GridWorld(noise=noise)
        P, R = mdp_matrices(env)
        Q_star = solve_q_star(P, R)
        pol = uniform_policy(env)
        Q_pi = np.zeros_like(Q_star)
        for _ in range(3000):                                   # оценка стратегии, как в лекции 2
            Q_pi = R + GAMMA * (P @ (pol * Q_pi).sum(axis=1))
        for j, V in enumerate([(pol * Q_pi).sum(axis=1), Q_star.max(axis=1)]):
            ax = axes[i][j]
            plot_values(V, env, ax=ax, text_y=0.3 if j else 0.5, fontsize=10.5 if j else 11.5)
            if j:                                               # стрелки лучшей стратегии; при ничьей — обе
                for s in range(env.n_states):
                    if env.is_wall(s) or env.is_terminal(s):
                        continue
                    r, c = divmod(s, env.n_cols)
                    best = "".join(ARROWS[a] for a in range(4) if Q_star[s, a] >= Q_star[s].max() - 1e-9)
                    ax.text(c + 0.5, r + 0.6, best, ha="center", va="center", fontsize=15, color="#222")
                start_star[noise] = V[env.start]
            ax.text(2.0, 3.28, f"{captions[i, j]}   ·   старт {V[env.start]:+.2f}", ha="center", va="top",
                    fontsize=11.5, color=C_TEXT)
    notes = [("$V^\\pi \\leq V^*$ в каждой клетке: лучшая стратегия по определению не хуже любой другой", C_TEXT),
             ("Кубику ветер не мешает: он и так ходит куда попало, поэтому левые карты одинаковы", C_TEXT),
             (f"Без ветра $V^*$(старт) = {start_star[0.0]:+.2f} — это return одного лучшего пути из 5 шагов; "
              f"с ветром путь в среднем длиннее: {start_star[0.1]:+.2f}", C_ACCENT)]
    for k, (text, color) in enumerate(notes):
        fig.text(0.5, 0.115 - 0.042 * k, text, ha="center", va="center", fontsize=12, color=color,
                 weight="bold" if color == C_ACCENT else "normal")
    fig.savefig(OUT / "values_four_cases.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def where_we_average():
    """Откуда разница между V^π и V*, с ветром и без: где в дереве стоит среднее, а где максимум."""
    fig = plt.figure(figsize=(13, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.08, left=0.13, right=0.99, top=0.9, bottom=0.15)
    axes = _four_cases_layout(fig, gs, head_y=0.94)
    formulas = {(0, 0): ("$V^\\pi(s) = \\sum_a \\pi(a|s) \\sum_{s'} p(s'|s,a)\\,[\\,r + \\gamma V^\\pi(s')\\,]$",
                         "среднее по стратегии и по ветру", C_AGENT),
                (0, 1): ("$V^*(s) = \\max_a \\sum_{s'} p(s'|s,a)\\,[\\,r + \\gamma V^*(s')\\,]$",
                         "максимум по действиям, среднее по ветру", C_ACCENT),
                (1, 0): ("$V^\\pi(s) = \\sum_a \\pi(a|s)\\,[\\,r + \\gamma V^\\pi(s'_a)\\,]$",
                         "среднее только по стратегии", C_AGENT),
                (1, 1): ("$V^*(s) = \\max_a\\,[\\,r + \\gamma V^*(s'_a)\\,]$",
                         "никаких средних: лучший путь", C_ACCENT)}
    xs = [1.6, 3.85, 6.15, 8.4]
    best = 3                                                    # какое действие «лучшее» на рисунке
    for i, windy in enumerate([True, False]):
        for j, optimal in enumerate([False, True]):
            ax = axes[i][j]
            ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
            ax.scatter([5], [5.3], s=900, color=C_AGENT, zorder=3)
            ax.text(5, 5.3, "$s$", ha="center", va="center", fontsize=15, color="white", weight="bold", zorder=4)
            for k, (x, arrow) in enumerate(zip(xs, "←↓→↑")):
                on = not optimal or k == best
                color = (C_ACCENT if optimal else C_AGENT) if on else "#cccccc"
                ax.plot([5, x], [5.05, 3.95], color=color, lw=2.6 if on else 1.0, ls="-" if on else (0, (3, 3)), zorder=1)
                ax.scatter([x], [3.85], s=70, color=C_TEXT if on else "#cccccc", zorder=3)
                ax.text(x - 0.32, 3.95, arrow, ha="center", va="center", fontsize=13, color=C_TEXT if on else "#bbbbbb")
                if not optimal:
                    ax.text((5 + x) / 2 + (0.18 if x > 5 else -0.18), 4.55, "¼", ha="center", va="center",
                            fontsize=12, color=C_AGENT, weight="bold")
                elif on:
                    ax.text((5 + x) / 2 + 0.55, 4.55, "max", ha="center", va="center", fontsize=12, color=C_ACCENT,
                            weight="bold")
                outs = [(-0.55, "0.8"), (0.0, "0.1"), (0.55, "0.1")] if windy else [(0.0, "1")]
                for dx, p in outs:
                    ax.plot([x, x + dx], [3.75, 2.75], color=C_ENV if on else "#dddddd", lw=1.8 if on else 0.8, zorder=1)
                    ax.scatter([x + dx], [2.6], s=150, facecolor="white", edgecolor=C_ENV if on else "#cccccc",
                               lw=1.5, zorder=3)
                    show_p = windy and on and (optimal or k == 0)
                    if show_p:
                        ax.text(x + dx, 2.22, p, ha="center", va="center", fontsize=10, color=C_ENV, weight="bold")
            formula, caption, color = formulas[i, j]
            ax.text(5, 1.3, formula, ha="center", va="center", fontsize=13.5, color=C_TEXT)
            ax.text(5, 0.5, caption, ha="center", va="center", fontsize=12.5, color=color, weight="bold")
    fig.text(0.5, 0.115, "ход агента: синие рёбра — среднее по стратегии, красное — максимум;   ход среды: зелёные рёбра — исход выбирает ветер",
             ha="center", fontsize=12, color=C_TEXT)
    fig.text(0.5, 0.075, "Без ветра у каждого действия один исход $s'_a$, и среднее по ветру исчезает. "
             "Отличие $V^\\pi$ от $V^*$ — всегда в одном месте: среднее по стратегии или максимум.",
             ha="center", fontsize=12, color=C_TEXT)
    fig.text(0.5, 0.035, "Для $Q$ то же самое:  $Q^\\pi(s,a)$ — первый шаг $a$, дальше по $\\pi$;   "
             "$Q^*(s,a)$ — первый шаг $a$, дальше лучшим образом", ha="center", fontsize=12, color=C_GREY)
    fig.savefig(OUT / "where_we_average.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _q_tables(noise):
    """Q^π «кубика» и Q* для клетчатого мира с заданной силой ветра."""
    import sys
    sys.path.insert(0, str(OUT.parent / "02-environments" / "lecture"))
    from gridworld import GridWorld, mdp_matrices, solve_q_star, uniform_policy, GAMMA    # noqa: E402
    env = GridWorld(noise=noise)
    P, R = mdp_matrices(env)
    pol = uniform_policy(env)
    Q_pi = np.zeros(P.shape[:2])
    for _ in range(3000):                                       # оценка стратегии, как в лекции 2
        Q_pi = R + GAMMA * (P @ (pol * Q_pi).sum(axis=1))
    return env, Q_pi, solve_q_star(P, R)


def q_four_cases():
    """Q^π «кубика» против Q* — в мире с ветром и без: четыре числа в клетке."""
    tables = {noise: _q_tables(noise) for noise in (0.1, 0.0)}
    from gridworld_plots import plot_q                         # noqa: E402  (путь к модулям добавил _q_tables)
    from gridworld import GAMMA                                 # noqa: E402
    fig = plt.figure(figsize=(13.5, 10.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.08, left=0.14, right=0.99, top=0.9, bottom=0.22)
    axes = _four_cases_layout(fig, gs, head_y=0.95, letter="Q")
    captions = {(0, 0): "среднее по ветру, потом по кубику", (0, 1): "среднее по ветру, потом максимум",
                (1, 0): "только среднее по кубику", (1, 1): "никаких средних"}
    for i, noise in enumerate([0.1, 0.0]):
        env, Q_pi, Q_star = tables[noise]
        for j, Q in enumerate([Q_pi, Q_star]):
            ax = axes[i][j]
            plot_q(Q, env, ax=ax)
            for t in ax.texts:                                  # числа в треугольниках покрупнее
                if t.get_fontsize() < 7:
                    t.set_fontsize(7.5)
            ax.text(2.0, 3.28, f"{captions[i, j]}   ·   Q(8, ↑) = {Q[8, 3]:+.2f}", ha="center", va="top",
                    fontsize=11.5, color=C_TEXT)
    _, Qp_wind, _ = tables[0.1]
    _, Qp_calm, Qs_calm = tables[0.0]
    V_calm = Qs_calm.max(axis=1)
    notes = [("$Q^\\pi \\leq Q^*$ для каждой клетки и каждого действия", C_TEXT, "normal"),
             ("В отличие от $V^\\pi$, у кубика $Q^\\pi$ с ветром и без разное: первый шаг задан, "
              f"и куда он приведёт, решает ветер.  $Q^\\pi(6, ↑)$:  {Qp_wind[6, 3]:+.2f}  против  {Qp_calm[6, 3]:+.2f}",
              C_TEXT, "normal"),
             (f"Без ветра $Q^*(s,a) = r + \\gamma\\, V^*(s'_a)$:   $Q^*(8, →)$ = −0.04 + {GAMMA}·({V_calm[9]:+.2f}) "
              f"= {Qs_calm[8, 2]:+.2f}", C_ACCENT, "bold")]
    for k, (text, color, weight) in enumerate(notes):
        fig.text(0.5, 0.125 - 0.042 * k, text, ha="center", va="center", fontsize=12, color=color, weight=weight)
    fig.savefig(OUT / "q_four_cases.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def q_where_we_average():
    """Деревья для Q: действие уже сделано, поэтому сначала ход среды, потом ход агента в s'."""
    fig = plt.figure(figsize=(13, 9.8))
    gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.08, left=0.13, right=0.99, top=0.9, bottom=0.18)
    axes = _four_cases_layout(fig, gs, head_y=0.94, letter="Q")
    formulas = {(0, 0): ("$Q^\\pi(s,a) = \\sum_{s'} p(s'|s,a)\\,[\\,r + \\gamma \\sum_{a'} \\pi(a'|s')\\, Q^\\pi(s',a')\\,]$",
                         "среднее по ветру, потом по стратегии", C_AGENT),
                (0, 1): ("$Q^*(s,a) = \\sum_{s'} p(s'|s,a)\\,[\\,r + \\gamma \\max_{a'}\\, Q^*(s',a')\\,]$",
                         "среднее по ветру, потом максимум", C_ACCENT),
                (1, 0): ("$Q^\\pi(s,a) = r + \\gamma \\sum_{a'} \\pi(a'|s'_a)\\, Q^\\pi(s'_a,a')$",
                         "только среднее по стратегии", C_AGENT),
                (1, 1): ("$Q^*(s,a) = r + \\gamma \\max_{a'}\\, Q^*(s'_a,a')$",
                         "никаких средних: лучшее продолжение", C_ACCENT)}
    best = 3                                                    # какое действие в s' «лучшее» на рисунке
    for i, windy in enumerate([True, False]):
        for j, optimal in enumerate([False, True]):
            ax = axes[i][j]
            ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
            _box(ax, (4.2, 5.0), 1.6, 0.62, "$s,\\ a$", C_AGENT, fontsize=14, radius=0.08)
            outs = [(2.0, "0.8"), (5.0, "0.1"), (8.0, "0.1")] if windy else [(5.0, "")]
            spread = [-0.9, -0.3, 0.3, 0.9] if windy else [-2.4, -0.8, 0.8, 2.4]
            for g, (x, p) in enumerate(outs):
                ax.plot([5, x], [4.98, 3.95], color=C_ENV, lw=2.4, zorder=1)
                if p:
                    ax.text((5 + x) / 2 + (0.35 if x == 5 else (-0.3 if x < 5 else 0.3)), 4.55 if x != 5 else 4.45,
                            p, ha="center", va="center", fontsize=11, color=C_ENV, weight="bold")
                ax.scatter([x], [3.75], s=520, color=C_ENV, zorder=3)
                ax.text(x, 3.75, "$s'$", ha="center", va="center", fontsize=12, color="white", weight="bold", zorder=4)
                for k, (dx, arrow) in enumerate(zip(spread, "←↓→↑")):
                    on = not optimal or k == best
                    color = (C_ACCENT if optimal else C_AGENT) if on else "#cccccc"
                    ax.plot([x, x + dx], [3.52, 2.6], color=color, lw=2.4 if on else 1.0,
                            ls="-" if on else (0, (3, 3)), zorder=1)
                    ax.scatter([x + dx], [2.55], s=45, color=C_TEXT if on else "#cccccc", zorder=3)
                    ax.text(x + dx, 2.2, arrow, ha="center", va="center", fontsize=11 if windy else 13,
                            color=C_TEXT if on else "#bbbbbb")
                    label_here = g == 0 or not windy
                    if label_here and not optimal and (not windy or k in (0, 3)):
                        ax.text(x + dx * 0.55 + (-0.22 if dx < 0 else 0.22), 3.1, "¼", ha="center", va="center",
                                fontsize=11, color=C_AGENT, weight="bold")
                    if label_here and optimal and on:
                        ax.text(x + dx * 0.55 + 0.45, 3.1, "max", ha="center", va="center", fontsize=11,
                                color=C_ACCENT, weight="bold")
            formula, caption, color = formulas[i, j]
            ax.text(5, 1.3, formula, ha="center", va="center", fontsize=13, color=C_TEXT)
            ax.text(5, 0.5, caption, ha="center", va="center", fontsize=12.5, color=color, weight="bold")
    fig.text(0.5, 0.145, "ход среды: зелёные рёбра — исход выбирает ветер;   "
             "ход агента в $s'$: синие рёбра — среднее по стратегии, красное — максимум",
             ha="center", fontsize=12, color=C_TEXT)
    fig.text(0.5, 0.105, "У $Q$ первый ход уже сделан, поэтому дерево начинается со среды. "
             "Отличие $Q^\\pi$ от $Q^*$ — снова в одном месте: что делаем в $s'$.",
             ha="center", fontsize=12, color=C_TEXT)
    fig.text(0.5, 0.065, "Правые части станут целями обучения:  SARSA учит $Q^\\pi$,  Q-learning учит $Q^*$  (разделы 6–7)",
             ha="center", fontsize=12, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / "q_where_we_average.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _inline(ax, x, y, pieces, **kw):
    """Кусочки текста разного цвета подряд в одну строку, начиная с x. Возвращает правый край."""
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    for text, color in pieces:
        t = ax.text(x, y, text, color=color, ha="left", va="baseline", **kw)
        x = inv.transform((t.get_window_extent(renderer=renderer).x1, 0))[0]
    return x


def pe_update():
    """evaluate_policy по строкам: ход агента (среднее по π) и ход среды (среднее по ветру) — формула и код."""
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.4); ax.axis("off")
    ax.text(6.5, 6.05, "Оценка стратегии: две формулы — две строки кода", ha="center", fontsize=14.5,
            weight="bold", color=C_TEXT)
    math, code = dict(fontsize=17), dict(fontsize=15, family="monospace", weight="bold")
    rows = [(4.75, C_AGENT, "шаг 1: ход агента", "усредняем по стратегии",
             [("$V_k(s) \\;=\\; $", C_TEXT), ("$\\sum_a \\pi(a|s)$", C_AGENT), ("$\\,Q_k(s,a)$", C_TEXT)],
             [("V = ", C_TEXT), ("(policy", C_AGENT), (" * Q)", C_TEXT), (".sum(axis=1)", C_AGENT)]),
            (2.6, C_ENV, "шаг 2: ход среды", "усредняем по ветру",
             [("$Q_{k+1}(s,a) \\;=\\; $", C_TEXT), ("$r(s,a)$", C_REWARD), ("$\\;+\\;\\gamma$", C_PURPLE),
              ("$\\,\\sum_{s'} p(s'|s,a)\\, V_k(s')$", C_ENV)],
             [("Q = ", C_TEXT), ("R", C_REWARD), (" + ", C_TEXT), ("GAMMA", C_PURPLE), (" * ", C_TEXT),
              ("(P @ V)", C_ENV)])]
    for y, color, head, sub, formula, line in rows:
        ax.text(0.3, y + 0.15, head, ha="left", va="center", fontsize=13, weight="bold", color=color)
        ax.text(0.3, y - 0.3, sub, ha="left", va="center", fontsize=11, color=color)
        _inline(ax, 3.4, y + 0.25, formula, **math)
        ax.add_patch(FancyBboxPatch((3.25, y - 0.95), 9.4, 0.72, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=C_LIGHT, linewidth=0))
        _inline(ax, 3.4, y - 0.68, line, **code)
    ax.text(6.5, 3.55, "↓  повторяем, начиная с $Q_0 = 0$", ha="center", va="center", fontsize=11.5, color=C_GREY)

    shapes = [("policy", "(12, 4)", "π(a|s): строка — клетка, в строке вероятности действий, сумма 1", C_AGENT),
              ("policy * Q", "(12, 4)", "поэлементно: каждое Q(s, a) умножено на свою вероятность", C_TEXT),
              (".sum(axis=1)", "(12,)", "сумма по действиям — одно число V(s) на клетку", C_AGENT),
              ("P @ V", "(12, 4)", "средняя ценность следующей клетки для каждой пары (s, a)", C_ENV)]
    for k, (name, shape, text, color) in enumerate(shapes):
        y = 0.95 - 0.3 * k
        ax.text(0.3, y, name, ha="left", va="center", fontsize=11.5, color=color, family="monospace", weight="bold")
        ax.text(2.55, y, shape, ha="left", va="center", fontsize=11.5, color=C_TEXT, family="monospace")
        ax.text(3.9, y, text, ha="left", va="center", fontsize=11.5, color=C_GREY)
    ax.text(12.5, 4.16, "в value iteration эта строка другая:\nV = Q.max(axis=1)", ha="right", va="center",
            fontsize=11, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / "pe_update.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def recap_week2():
    """Лекция 2 на одной картинке: модель → уравнение → итерации → ответ. Сегодня убираем первый блок."""
    fig, ax = plt.subplots(figsize=(13.5, 4.9))
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 4.9); ax.axis("off")
    ax.text(6.75, 4.6, "Лекция 2 на одной картинке", ha="center", fontsize=14.5, weight="bold", color=C_TEXT)
    steps = [
        (C_ENV, "Модель среды", "$p(s'|s,a)$  и  $r(s,a)$", "ветер 0.8 / 0.1 / 0.1,\n−0.04 за шаг, ±1 в конце"),
        (C_TEXT, "Уравнение Беллмана", "$Q^* = \\sum_{s'} p\\,[\\,r + \\gamma\\, \\max_{a'}\\, Q^*\\,]$",
         "неизвестное стоит\nпо обе стороны"),
        (C_AGENT, "Простая итерация", "$Q_{k+1}$ = правая часть от $Q_k$", "value iteration: ценность\nрасходится от выхода волной"),
        (C_PURPLE, "Ответ", "$\\pi^*(s) = \\arg\\max_a Q^*(s,a)$", "из старта +0.50\n(случайная стратегия −0.67)"),
    ]
    w, gap, y0, h = 2.95, 0.43, 2.15, 1.55
    for i, (color, head, formula, caption) in enumerate(steps):
        x = 0.25 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.01,rounding_size=0.06", linewidth=0, facecolor=color))
        ax.text(x + w / 2, y0 + h * 0.70, head, ha="center", va="center", fontsize=12.5, color="white", weight="bold")
        ax.text(x + w / 2, y0 + h * 0.32, formula, ha="center", va="center", fontsize=11.5, color="white")
        ax.text(x + w / 2, y0 - 0.5, caption, ha="center", va="center", fontsize=10.5, color=C_GREY)
        if i < 3:
            _arrow(ax, (x + w + 0.05, y0 + h / 2), (x + w + gap - 0.05, y0 + h / 2), C_GREY, lw=2.2)
    # сегодня первого блока нет
    ax.add_patch(FancyBboxPatch((0.12, y0 - 0.13), w + 0.26, h + 0.26, boxstyle="round,pad=0.01,rounding_size=0.08",
                                linewidth=2.6, edgecolor=C_ACCENT, facecolor="none", linestyle="--"))
    ax.text(0.25 + w / 2, y0 + h + 0.32, "сегодня этого нет", ha="center", va="center", fontsize=12, color=C_ACCENT,
            weight="bold")
    ax.text(6.75, 0.55, "Сегодня: таблиц $p$ и $r$ нет — есть только env.step(a).  Остальные блоки останутся почти без изменений.",
            ha="center", va="center", fontsize=12.5, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / "recap_week2.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def model_vs_sample():
    """С моделью видны все исходы действия с вероятностями; без модели env.step показывает один исход."""
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.4); ax.axis("off")
    panels = [(0.2, "Лекция 2: модель известна", C_ENV), (6.8, "Сегодня: модели нет", C_AGENT)]
    for x0, head, color in panels:
        ax.text(x0 + 3.0, 5.1, head, ha="center", va="center", fontsize=13.5, weight="bold", color=color)
        root = (x0 + 1.0, 3.0)
        ax.scatter(*root, s=2300, color=C_AGENT, zorder=3)
        ax.text(*root, "$s, a$", ha="center", va="center", fontsize=14, color="white", weight="bold", zorder=4)
        known = x0 < 5
        for k, (y, p) in enumerate([(4.25, "0.8"), (3.0, "0.1"), (1.75, "0.1")]):
            end = (x0 + 4.1, y)
            sampled = known or k == 0
            c = C_ENV if sampled else "#bbbbbb"
            ax.add_patch(FancyArrowPatch((root[0] + 0.45, root[1] + (y - root[1]) * 0.15), (end[0] - 0.42, y),
                                         arrowstyle="-|>", mutation_scale=20, lw=2.4 if sampled else 1.6, color=c,
                                         linestyle="-" if sampled else (0, (4, 3))))
            ax.scatter(*end, s=1500, color=c, zorder=3)
            ax.text(*end, f"$s'_{k + 1}$", ha="center", va="center", fontsize=13, color="white", weight="bold", zorder=4)
            label = p if known else ("выпало" if k == 0 else "?")
            ax.text(x0 + 2.55, root[1] + (y - root[1]) * 0.62 + (0.2 if y >= root[1] else -0.3), label, ha="center",
                    va="center", fontsize=12, color=c, weight="bold")
        if known:
            ax.text(x0 + 3.0, 0.95, "$\\sum_{s'} p(s'|s,a)\\,[\\,r + \\gamma\\, V(s')\\,]$", ha="center", va="center",
                    fontsize=14, color=C_TEXT)
            ax.text(x0 + 3.0, 0.45, "среднее по всем исходам с их вероятностями", ha="center", va="center",
                    fontsize=11, color=C_GREY)
        else:
            ax.text(x0 + 3.0, 0.95, "env.step(a)  →  $(r,\\ s')$", ha="center", va="center", fontsize=14, color=C_TEXT)
            ax.text(x0 + 3.0, 0.45, "один исход за раз; вероятностей никто не скажет", ha="center", va="center",
                    fontsize=11, color=C_GREY)
    ax.plot([6.5, 6.5], [0.3, 5.2], color="#dddddd", lw=1.5)
    fig.savefig(OUT / "model_vs_sample.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def running_mean():
    """Среднее на ходу: сдвигаем оценку к новому наблюдению на долю α."""
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(0, 12); ax.set_ylim(-0.4, 5.0); ax.axis("off")
    ax.add_patch(FancyBboxPatch((1.6, 4.0), 8.8, 0.8, boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=C_LIGHT, linewidth=0))
    ax.text(6.0, 4.4, "новая оценка  =  старая  +  $\\alpha$ · (наблюдение − старая)", ha="center", va="center",
            fontsize=15, color=C_TEXT, weight="bold")

    def X(minutes):                                    # минуты → координата на рисунке
        return 1.0 + (minutes - 30) * 0.4
    ax.plot([X(30), X(55)], [2.0, 2.0], color=C_TEXT, lw=1.5)
    for m in range(30, 56, 5):
        ax.plot([X(m), X(m)], [1.92, 2.08], color=C_TEXT, lw=1.2)
        ax.text(X(m), 1.7, f"{m}", ha="center", va="center", fontsize=10.5, color=C_GREY)
    ax.text(X(55) + 0.25, 1.7, "мин", ha="left", va="center", fontsize=10.5, color=C_GREY)
    for minutes, color, label, dy in [(40, C_AGENT, "было: 40", 0.45), (50, C_REWARD, "сегодня ехали 50", 0.45),
                                      (42, C_ENV, "стало: 42", -0.75)]:
        ax.scatter([X(minutes)], [2.0], s=230, color=color, zorder=3)
        ax.text(X(minutes), 2.0 + dy, label, ha="center", va="center", fontsize=12, color=color, weight="bold")
    ax.add_patch(FancyArrowPatch((X(40), 3.05), (X(50), 3.05), arrowstyle="<|-|>", mutation_scale=16, lw=1.8, color=C_REWARD))
    ax.text(X(45), 3.35, "ошибка: 50 − 40 = 10", ha="center", va="center", fontsize=11.5, color=C_REWARD)
    _arrow(ax, (X(40), 2.0), (X(42) - 0.08, 2.0), C_ENV, lw=3.2)
    ax.text(X(41), 0.85, "сдвиг: $\\alpha$ · 10 = 2   ($\\alpha$ = 0.2)", ha="center", va="center", fontsize=11.5, color=C_ENV)
    ax.text(7.7, 1.05, "$\\alpha = 1/n$  →  ровно среднее всех дней", ha="left", va="center", fontsize=11.5, color=C_TEXT)
    ax.text(7.7, 0.6, "$\\alpha$ = const  →  свежие дни весят больше", ha="left", va="center", fontsize=11.5, color=C_TEXT)
    ax.text(6.0, -0.15, "Хранить все наблюдения не нужно: одно число и одна поправка после каждого нового",
            ha="center", va="center", fontsize=12, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / "running_mean.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def mc_vs_td():
    """Дорога на пару: Монте-Карло тянет прогнозы к факту в конце, TD — каждый прогноз к следующему."""
    stops = ["вышел\nиз дома", "автобус\nушёл", "сел\nв метро", "пересадка,\nдавка", "вышел\nиз метро", "в аудитории"]
    pred = [40, 48, 46, 52, 53]
    actual = 55
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), sharey=True)
    titles = ["Монте-Карло: доехали — тянем все прогнозы к факту", "TD: каждый прогноз тянем к следующему — сразу"]
    for ax, title, kind in zip(axes, titles, ["mc", "td"]):
        x = np.arange(len(pred))
        ax.plot(x, pred, "-o", color=C_AGENT, lw=2, ms=8, zorder=3, label="прогноз в этот момент")
        ax.plot([len(pred)], [actual], "*", color=C_ACCENT, ms=17, zorder=3, label="факт")
        for i, p in enumerate(pred):
            target = actual if kind == "mc" else (pred[i + 1] if i + 1 < len(pred) else actual)
            if abs(target - p) > 0.3:
                ax.annotate("", xy=(i + 0.12, target), xytext=(i + 0.12, p),
                            arrowprops=dict(arrowstyle="-|>", color=C_REWARD, lw=2.2, mutation_scale=16))
            if kind == "td" and i + 1 < len(pred):
                ax.plot([i + 0.12, i + 1], [target, target], color=C_REWARD, lw=1, ls=":")
        if kind == "mc":
            ax.axhline(actual, color=C_ACCENT, lw=1, ls="--")
            ax.text(0.0, actual + 0.6, "факт: 55 мин", color=C_ACCENT, fontsize=10.5)
        ax.set_xticks(range(len(stops))); ax.set_xticklabels(stops, fontsize=9.5)
        ax.set_title(title, fontsize=11.5, color=C_TEXT, weight="bold")
        ax.set_ylim(36, 59)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("прогноз: сколько займёт\nвся дорога, мин", fontsize=10.5)
    axes[0].legend(loc="lower right", fontsize=9.5, frameon=False)
    fig.text(0.5, -0.04, "оранжевые стрелки — куда сдвинется каждый прогноз после обновления",
             ha="center", fontsize=11, color=C_REWARD)
    fig.tight_layout()
    fig.savefig(OUT / "mc_vs_td.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def backup_diagrams():
    """Что использует одно обновление: DP — все исходы на шаг, MC — один путь до конца, TD — один шаг одного пути."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6))
    panels = [("Динамическое\nпрограммирование", C_ENV, "dp", "все исходы, один шаг\nнужна модель $p$"),
              ("Монте-Карло", C_AGENT, "mc", "один путь до конца эпизода\nждём конца"),
              ("TD", C_REWARD, "td", "один исход, один шаг\nобновляем сразу")]
    for ax, (head, color, kind, caption) in zip(axes, panels):
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-0.9, 5.2); ax.axis("off")
        ax.text(0, 5.0, head, ha="center", va="center", fontsize=13, weight="bold", color=color)
        levels = [[(0.0, 4.2)]]                                      # состояния и действия по уровням
        spreads = [1.0, 0.5, 0.25, 0.12]
        for spread in spreads:
            y = levels[-1][0][1] - 0.7
            levels.append([(x + d, y) for x, _ in levels[-1] for d in (-spread, spread)])
        on = {"dp": {(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (2, 3)},
              "mc": {(1, 0), (2, 0), (3, 0), (4, 0)},
              "td": {(1, 0), (2, 0)}}[kind]
        for lvl in range(1, len(levels)):
            for j, (x, y) in enumerate(levels[lvl]):
                px, py = levels[lvl - 1][j // 2]
                hot = (lvl, j) in on
                ax.plot([px, x], [py, y], color=color if hot else "#cccccc", lw=3.2 if hot else 1.0, zorder=1)
        for lvl, nodes in enumerate(levels):
            for j, (x, y) in enumerate(nodes):
                hot = lvl == 0 or (lvl, j) in on
                if lvl % 2 == 0:                                     # состояние — кружок
                    ax.scatter([x], [y], s=260 if lvl < 4 else 90, facecolor=color if hot else "white",
                               edgecolor=color if hot else "#bbbbbb", lw=1.5, zorder=3)
                else:                                                # действие — точка
                    ax.scatter([x], [y], s=55, color=C_TEXT if hot else "#bbbbbb", zorder=3)
        if kind == "mc":
            x_end = levels[4][0][0]
            ax.plot([x_end, x_end], [levels[4][0][1], 0.35], color=color, lw=3.2, ls=(0, (1, 2)), zorder=1)
            ax.add_patch(Rectangle((x_end - 0.17, 0.0), 0.34, 0.34, facecolor=color, zorder=3))
            ax.text(x_end + 0.3, 0.17, "конец\nэпизода", ha="left", va="center", fontsize=10, color=color)
        ax.text(0, -0.55, caption, ha="center", va="center", fontsize=11.5, color=C_TEXT)
    fig.text(0.5, 0.0, "○ — состояние,  • — действие.  Выделено то, что нужно для одного обновления.",
             ha="center", fontsize=11, color=C_GREY)
    fig.savefig(OUT / "backup_diagrams.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def vi_vs_q_learning(tag_q="сегодня: Q-learning", out_name="vi_vs_q_learning.png"):
    """Value iteration и Q-learning: та же цель из уравнения Беллмана, но среднее по исходам заменено одной попыткой."""
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 5.6); ax.axis("off")
    target = "$r + \\gamma\\, \\max_{a'}\\, Q(s', a')$"
    rows = [(4.05, C_ENV, "лекция 2: value iteration", "$Q(s,a) \\;\\leftarrow\\; \\sum_{s'} p(s'|s,a)\\,[$", "$]$",
             "нужна модель: среднее по всем $s'$ с весами $p$"),
            (1.85, C_AGENT, tag_q, "$Q(s,a) \\;\\leftarrow\\; Q(s,a) + \\alpha\\,[$",
             "$-\\; Q(s,a)\\,]$", "модель не нужна: $(s, a, r, s')$ — один переход из env.step,\n"
                                     "сдвигаемся к цели на долю $\\alpha$ (среднее на ходу)")]
    for y, color, tag, prefix, suffix, note in rows:
        ax.text(0.3, y + 0.75, tag, ha="left", va="center", fontsize=12.5, color=color, weight="bold")
        ax.text(6.05, y, prefix, ha="right", va="center", fontsize=17, color=C_TEXT)
        ax.add_patch(FancyBboxPatch((6.2, y - 0.38), 3.55, 0.76, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor="#fbe3d3", edgecolor=C_REWARD, linewidth=2.0))
        ax.text(7.97, y, target, ha="center", va="center", fontsize=17, color=C_TEXT)
        ax.text(9.9, y, suffix, ha="left", va="center", fontsize=17, color=C_TEXT)
        ax.text(0.3, y - 0.75, note, ha="left", va="center", fontsize=11, color=color)
    ax.text(7.97, 5.2, "цель (target) — одна и та же", ha="center", va="center", fontsize=12, color=C_REWARD,
            weight="bold")
    _arrow(ax, (7.97, 4.98), (7.97, 4.5), C_REWARD, lw=1.6)
    ax.text(6.75, 0.25, "Q-learning — это value iteration, где среднее по исходам заменено средним по попыткам",
            ha="center", va="center", fontsize=12.5, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / out_name, dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def eps_greedy():
    """ε-жадная стратегия: монетка решает, использовать лучшее известное действие или попробовать случайное."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.set_xlim(0, 7.6); ax.set_ylim(0.45, 4.25); ax.axis("off")
    ax.scatter([0.9], [2.5], s=1900, color=C_AGENT, zorder=3)
    ax.text(0.9, 2.5, "$s$", ha="center", va="center", fontsize=16, color="white", weight="bold", zorder=4)
    _arrow(ax, (1.35, 2.5), (2.2, 2.5), C_GREY, lw=2)
    ax.scatter([2.65], [2.5], s=2300, color=C_LIGHT, edgecolor=C_GREY, lw=1.5, zorder=3)
    ax.text(2.65, 2.5, "монетка", ha="center", va="center", fontsize=9.5, color=C_TEXT, zorder=4)
    _arrow(ax, (3.05, 2.75), (4.0, 3.55), C_ENV, lw=2.4)
    _arrow(ax, (3.05, 2.25), (4.0, 1.45), C_REWARD, lw=2.4)
    ax.text(3.35, 3.4, "$1-\\varepsilon$", ha="center", va="center", fontsize=13, color=C_ENV, weight="bold")
    ax.text(3.35, 1.6, "$\\varepsilon$", ha="center", va="center", fontsize=14, color=C_REWARD, weight="bold")
    _box(ax, (4.05, 3.15), 3.1, 0.85, "лучшее по $Q$:  $\\arg\\max_a Q(s,a)$", C_ENV, fontsize=10.5, radius=0.02)
    _box(ax, (4.05, 1.05), 3.1, 0.85, "случайное действие", C_REWARD, fontsize=12, radius=0.02)
    ax.text(5.6, 2.85, "использование", ha="center", va="center", fontsize=10.5, color=C_ENV)
    ax.text(5.6, 0.75, "исследование", ha="center", va="center", fontsize=10.5, color=C_REWARD)

    fig.savefig(OUT / "eps_greedy.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def sarsa_vs_q():
    """SARSA и Q-learning различаются одним: что стоит в цели вместо следующего действия."""
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 6.4); ax.axis("off")
    # пятёрка s, a, r, s', a'
    letters = [("$s$", C_AGENT), ("$a$", C_TEXT), ("$r$", C_REWARD), ("$s'$", C_AGENT), ("$a'$", C_TEXT)]
    for i, (text, color) in enumerate(letters):
        _box(ax, (3.85 + i * 1.2, 5.35), 0.9, 0.7, text, color, fontsize=16, radius=0.04)
        if i < 4:
            _arrow(ax, (4.78 + i * 1.2, 5.7), (5.02 + i * 1.2, 5.7), C_GREY, lw=1.5)
    ax.text(6.75, 5.05, "S – A – R – S – A: имя алгоритма — это пятёрка, по которой он учится",
            ha="center", va="center", fontsize=11, color=C_GREY)

    q_next = [0.40, 0.20, -1.00, 0.10]
    cols = [(0.3, C_AGENT, "Q-learning", "$r + \\gamma\\, \\max_{a'}\\, Q(s', a')$", 0,
             "как будто дальше играем идеально", "учит $Q^*$ — off-policy"),
            (7.0, C_REWARD, "SARSA", "$r + \\gamma\\, Q(s', a')$,  $a'$ — сделанное", 2,
             "учитывает, что сами иногда\nделаем случайные шаги", "учит $Q^\\pi$ своей $\\varepsilon$-жадной\nстратегии — on-policy")]
    for x0, color, name, target, pick, idea, kind in cols:
        ax.text(x0 + 3.1, 4.4, name, ha="center", va="center", fontsize=14, weight="bold", color=color)
        ax.add_patch(FancyBboxPatch((x0 + 0.2, 3.55), 5.8, 0.6, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=C_LIGHT, linewidth=0))
        ax.text(x0 + 3.1, 3.85, "цель:  " + target, ha="center", va="center", fontsize=13, color=C_TEXT)
        root = (x0 + 1.0, 2.0)
        ax.scatter(*root, s=1300, color=C_AGENT, zorder=3)
        ax.text(*root, "$s'$", ha="center", va="center", fontsize=13, color="white", weight="bold", zorder=4)
        for i, (arrow, qv) in enumerate(zip("↑→↓←", q_next)):
            y = 2.95 - 0.62 * i
            hot = i == pick
            ax.plot([root[0] + 0.35, x0 + 2.1], [root[1], y], color=color if hot else "#cccccc", lw=3 if hot else 1.2)
            ax.text(x0 + 2.3, y, f"{arrow}  $Q$ = {qv:+.2f}".replace("-", "−"), ha="left", va="center", fontsize=11.5,
                    color=C_TEXT if hot else C_GREY, weight="bold" if hot else "normal")
        ax.text(x0 + 4.35, 2.95 - 0.62 * pick, "← max" if pick == 0 else "← выпало (ε),\n    обрыв",
                ha="left", va="center", fontsize=10.5, color=color, weight="bold")
        ax.text(x0 + 3.1, 0.55, idea, ha="center", va="center", fontsize=11, color=C_TEXT)
        ax.text(x0 + 3.1, -0.15, kind, ha="center", va="center", fontsize=11, color=color, weight="bold")
    ax.plot([6.75, 6.75], [-0.4, 4.6], color="#dddddd", lw=1.5)
    fig.savefig(OUT / "sarsa_vs_q.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def on_off_policy():
    """Две роли стратегии: кто собирает данные и чью ценность учим. Совпадают — on-policy, разные — off-policy."""
    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    ax.set_xlim(0, 14.5); ax.set_ylim(0, 5.6); ax.axis("off")
    ax.text(7.25, 5.3, "У стратегии в обучении две роли", ha="center", va="center", fontsize=14.5, weight="bold",
            color=C_TEXT)
    heads = [(3.4, "кто ходит", "стратегия поведения"),
             (7.1, "что стоит в цели", "какое действие подставляем в $s'$"),
             (10.8, "чью ценность учим", "целевая стратегия")]
    for x, head, sub in heads:
        ax.text(x, 4.6, head, ha="center", va="center", fontsize=12, color=C_TEXT, weight="bold")
        ax.text(x, 4.25, sub, ha="center", va="center", fontsize=10.5, color=C_GREY)
    rows = [(3.15, "SARSA", "$r + \\gamma\\, Q(s', a')$", "$a'$ выбрала та же ε-жадная", "ε-жадная", C_AGENT,
             "одна и та же", "on-policy"),
            (1.75, "Q-learning", "$r + \\gamma\\, \\max_{a'}\\, Q(s', a')$", "max — это жадный выбор", "жадная", C_ACCENT,
             "разные", "off-policy")]
    for y, name, formula, note, target, color, verdict, term in rows:
        ax.text(0.2, y, name, ha="left", va="center", fontsize=13.5, weight="bold", color=C_TEXT)
        _box(ax, (2.1, y - 0.42), 2.6, 0.84, "ε-жадная", C_AGENT, fontsize=13, radius=0.05)
        _arrow(ax, (4.8, y), (5.25, y), C_GREY, lw=2)
        ax.add_patch(FancyBboxPatch((5.35, y - 0.52), 3.5, 1.04, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    facecolor=C_LIGHT, linewidth=0))
        ax.text(7.1, y + 0.16, formula, ha="center", va="center", fontsize=14, color=C_TEXT)
        ax.text(7.1, y - 0.28, note, ha="center", va="center", fontsize=10.5, color=color, weight="bold")
        _arrow(ax, (8.95, y), (9.4, y), C_GREY, lw=2)
        _box(ax, (9.5, y - 0.42), 2.6, 0.84, target, color, fontsize=13, radius=0.05)
        ax.text(12.4, y + 0.2, verdict, ha="left", va="center", fontsize=11.5, color=C_TEXT)
        ax.text(12.4, y - 0.2, term, ha="left", va="center", fontsize=14, weight="bold", color=color)
    ax.text(7.25, 0.62, "on-policy: учим ту стратегию, которой ходим — нужны её собственные свежие данные",
            ha="center", va="center", fontsize=11.5, color=C_AGENT, weight="bold")
    ax.text(7.25, 0.2, "off-policy: учим одну, ходим другой — данные может собирать кто угодно: "
            "другой агент, старая версия себя, буфер опыта (DQN, неделя 6)",
            ha="center", va="center", fontsize=11.5, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / "on_off_policy.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def value_based_map():
    """Итог лекции 3 одной таблицей: какой метод что знает, чего ждёт и к какой цели двигается."""
    rows = [("Value iteration", "DP", "да", "нет", "$\\sum_{s'} p\\,[\\,r + \\gamma\\, \\max_{a'}\\, Q(s',a')\\,]$", "$Q^*$", C_ENV),
            ("Policy iteration", "DP", "да", "нет", "оценить $\\pi$, взять жадную", "$Q^*$, $\\pi^*$", C_ENV),
            ("Монте-Карло", "оценка", "нет", "да", "$G$ — return до конца эпизода", "$V^\\pi$, $Q^\\pi$", C_AGENT),
            ("TD(0)", "оценка", "нет", "нет", "$r + \\gamma\\, V(s')$", "$V^\\pi$", C_AGENT),
            ("SARSA", "управление", "нет", "нет", "$r + \\gamma\\, Q(s', a')$", "$Q^\\pi$ ($\\varepsilon$-жадной)", C_REWARD),
            ("Q-learning", "управление", "нет", "нет", "$r + \\gamma\\, \\max_{a'}\\, Q(s', a')$", "$Q^*$", C_REWARD),
            ("Expected SARSA", "управление", "нет", "нет", "$r + \\gamma \\sum_{a'} \\pi(a'|s')\\, Q(s', a')$",
             "$Q^\\pi$", C_REWARD)]
    fig, ax = plt.subplots(figsize=(14, 6.0))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.0); ax.axis("off")
    cols = [0.2, 2.75, 4.35, 5.65, 7.05, 11.9]
    heads = ["метод", "задача", "нужна\nмодель", "ждём конца\nэпизода", "цель (target)", "что выучим"]
    for x, h in zip(cols, heads):
        ax.text(x, 5.35, h, ha="left", va="center", fontsize=11, color=C_GREY, weight="bold")
    for i, (name, task, model, wait, target, result, color) in enumerate(rows):
        y = 4.65 - 0.6 * i
        ax.add_patch(Rectangle((0.05, y - 0.27), 13.9, 0.54, facecolor=color, alpha=0.08, edgecolor="none"))
        ax.add_patch(Rectangle((0.05, y - 0.27), 0.08, 0.54, facecolor=color, edgecolor="none"))
        ax.text(cols[0] + 0.05, y, name, ha="left", va="center", fontsize=12, color=color, weight="bold")
        ax.text(cols[1], y, task, ha="left", va="center", fontsize=11, color=C_TEXT)
        for x, val in [(cols[2], model), (cols[3], wait)]:
            ax.text(x + 0.35, y, val, ha="center", va="center", fontsize=11.5,
                    color=C_ACCENT if val == "да" else C_ENV, weight="bold")
        ax.text(cols[4], y, target, ha="left", va="center", fontsize=12, color=C_TEXT)
        ax.text(cols[5], y, result, ha="left", va="center", fontsize=12, color=C_TEXT)
    ax.text(7.0, 0.22, "Всё без модели обновляется одинаково:   новая оценка = старая + $\\alpha$ · (цель − старая)",
            ha="center", va="center", fontsize=12.5, color=C_ACCENT, weight="bold")
    fig.savefig(OUT / "value_based_map.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ---- лекция 4: SARSA и прогулка по обрыву --------------------------------------------------------


def ql_recap():
    """Та же пара формул, что открывала Q-learning в лекции 3, с подписью-повторением для лекции 4."""
    vi_vs_q_learning(tag_q="лекция 3: Q-learning", out_name="ql_recap.png")


def update_shift():
    """Одно обновление на числовой прямой: старая оценка сдвигается к цели на долю α."""
    old, target, alpha = 0.30, 0.50, 0.1
    new = old + alpha * (target - old)

    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    ax.set_xlim(0.22, 0.60)
    ax.set_ylim(-0.9, 1.6)
    ax.axis("off")
    ax.axhline(0, color=C_GREY, lw=1.5, zorder=1)
    for x in (0.25, 0.35, 0.40, 0.45, 0.55):
        ax.plot([x, x], [-0.05, 0.05], color=C_GREY, lw=1)
        ax.text(x, -0.28, f"{x:.2f}", ha="center", va="top", fontsize=12, color=C_GREY)

    ax.plot([old], [0], "o", ms=13, color=C_AGENT, zorder=3)
    ax.text(old, 0.62, f"старая оценка\n$Q = {old:.2f}$", ha="center", va="bottom", fontsize=13,
            color=C_AGENT, weight="bold")
    ax.plot([target], [0], "o", ms=13, color=C_REWARD, zorder=3)
    ax.text(target, 0.62, f"цель\n$r + \\gamma\\, Q(s',a') = {target:.2f}$", ha="center", va="bottom",
            fontsize=13, color=C_REWARD, weight="bold")

    _arrow(ax, (old, -0.52), (target, -0.52), C_GREY, rad=0.0, lw=1.5)
    ax.text((old + target) / 2, -0.78, "до цели: $0.50 - 0.30 = 0.20$", ha="center", va="top",
            fontsize=12, color=C_GREY)
    _arrow(ax, (old, 0.3), (new, 0.08), C_ACCENT, rad=-0.45, lw=3)
    ax.plot([new], [0], "o", ms=9, color=C_ACCENT, zorder=4)
    ax.text(new + 0.004, 0.30, f"новая: ${new:.2f}$\nшаг $\\alpha \\cdot 0.20 = 0.02$",
            ha="left", va="bottom", fontsize=13, color=C_ACCENT, weight="bold")

    ax.text(0.41, 1.5, "$Q \\;\\leftarrow\\; Q + \\alpha\\,(\\mathrm{цель} - Q)$"
            "$\\;=\\; 0.30 + 0.1 \\cdot (0.50 - 0.30) \\;=\\; 0.32$",
            ha="center", va="top", fontsize=15, color=C_TEXT)
    fig.savefig(OUT / "update_shift.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _cliff_grid(ax):
    """Поле Cliff Walking 4 × 12 в тех же цветах, что draw_cliff из лекции."""
    rows, cols, goal = 4, 12, 47
    cliff = set(range(37, 47))
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in range(rows * cols):
        r, c = divmod(s, cols)
        color = "#f3a9a9" if s in cliff else "#a9dfa9" if s == goal else "#f2f2f2" if s == 36 else "white"
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor="#aaaaaa", lw=0.6))
    ax.text(0.5, 3.5, "S", ha="center", va="center", fontsize=14, weight="bold", color="#444444")
    ax.text(11.5, 3.5, "G", ha="center", va="center", fontsize=14, weight="bold", color="#2f6b2f")


def cliff_rules():
    """Правила обрыва и два пути-кандидата: короткий вдоль края (−13) и обход поверху (−17)."""
    edge = [36, 24] + list(range(25, 36)) + [47]                  # вдоль края: 13 шагов
    detour = [36, 24, 12] + list(range(0, 12)) + [23, 35, 47]     # поверху: 17 шагов

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    _cliff_grid(ax)
    ax.text(6.0, 3.5, "обрыв: награда $-100$ и возврат на старт", ha="center", va="center",
            fontsize=12, color="#9b2f2f")
    for i, (states, color, label) in enumerate(
            [(edge, C_AGENT, "вдоль края: 13 шагов, return $-13$"),
             (detour, C_REWARD, "в обход: 17 шагов, return $-17$")]):
        pts = np.array([divmod(s, 12) for s in states], float) + 0.5
        shift = (i - 0.5) * 0.16
        ax.plot(pts[:, 1] + shift, pts[:, 0] + shift, "-o", ms=4, lw=2.8, color=color, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=False, fontsize=12)
    ax.set_title("каждый шаг: награда $-1$  →  чем короче путь до G, тем больше return",
                 fontsize=13, pad=10)
    fig.savefig(OUT / "cliff_rules.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)



def td_loss():
    """То же обновление, что на update_shift, но как шаг спуска по параболе ошибки (цель − Q)²."""
    target, old, alpha = 0.50, 0.30, 0.1
    new = old + alpha * (target - old)
    L = lambda q: 0.5 * (target - q) ** 2

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    q = np.linspace(0.13, 0.87, 200)
    ax.plot(q, L(q), lw=2.5, color=C_GREY)
    ax.plot([target], [0], "o", ms=12, color=C_REWARD, zorder=4)
    ax.annotate(f"минимум — в цели {target:.2f}", xy=(target, 0.0008), xytext=(target + 0.06, 0.012),
                fontsize=13, color=C_REWARD, weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=C_REWARD, lw=1.8))
    ax.plot([old], [L(old)], "o", ms=12, color=C_AGENT, zorder=4)
    ax.text(old - 0.025, L(old) + 0.005, f"сейчас: $Q = {old:.2f}$", ha="right", va="bottom",
            fontsize=13, color=C_AGENT, weight="bold")
    _arrow(ax, (old, L(old)), (new + 0.025, L(new + 0.025)), C_ACCENT, lw=3.4)
    ax.text(old + 0.035, L(old) + 0.016, f"шаг спуска $\\alpha\\,\\delta = {alpha * (target - old):.2f}$\n"
            f"наклон здесь $= -\\delta = -{target - old:.2f}$",
            ha="left", va="bottom", fontsize=12.5, color=C_ACCENT, weight="bold")
    ax.set_xlabel("оценка $Q(s,a)$", fontsize=13)
    ax.set_ylabel("ошибка $L$", fontsize=13)
    ax.set_ylim(-0.004, 0.085)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3)
    ax.set_title("$L = \\frac{1}{2}\\,(\\mathrm{цель} - Q)^2$:   "
                 "$Q \\leftarrow Q - \\alpha\\,\\partial L/\\partial Q \\;=\\; Q + \\alpha\\,\\delta$",
                 fontsize=14)
    fig.savefig(OUT / "td_loss.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def max_bias():
    """Десять автоматов с истинным средним 0: максимум шумных оценок оказывается заметно выше нуля."""
    rng = np.random.default_rng(11)                    # типичный запуск: максимум близок к своему матожиданию ≈ +0.49
    wins = rng.normal(0, 1, size=(10, 10))             # 10 автоматов × 10 игр, истинное среднее у всех 0
    est = wins.mean(axis=1)
    best = int(est.argmax())

    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.axhline(0, color=C_ENV, ls="--", lw=2)
    ax.text(10.45, 0.02, "истинное среднее\nкаждого автомата: 0", ha="left", va="center",
            fontsize=12, color=C_ENV)
    ax.plot(np.arange(1, 11), est, "o", ms=10, color=C_GREY)
    ax.plot([best + 1], [est[best]], "o", ms=13, color=C_ACCENT, zorder=3)
    ax.annotate(f'«лучший» автомат:\nоценка ${est[best]:+.2f}$, истина $0$',
                xy=(best + 1, est[best]), xytext=(best - 2.2, est[best] + 0.45),
                fontsize=13, color=C_ACCENT, weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=C_ACCENT, lw=2))
    ax.set_xticks(np.arange(1, 11))
    ax.set_xlabel("игровой автомат", fontsize=12)
    ax.set_ylabel("оценка: среднее 10 игр", fontsize=12)
    ax.set_ylim(-1.0, 1.25)
    ax.set_xlim(0.3, 13.2)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3)
    ax.set_title("сыграли на каждом по 10 раз — у кого-то оценка случайно завысилась", fontsize=13)
    fig.savefig(OUT / "max_bias.png", dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)



# ---- лекция 5: градиент стратегии --------------------------------------------------------------


def corridor_rules():
    """Коридор с перепутанной клеткой (Саттон и Барто, пример 13.1) — рисует draw_corridor из pg_plots.py."""
    import sys
    sys.path.insert(0, str(OUT.parent / "05-policy-gradient" / "lecture"))
    from pg_plots import draw_corridor

    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    draw_corridor(ax=ax)
    fig.savefig(OUT / "corridor_rules.png", dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def lecture05_qr():
    """QR-код страницы-спутника лекции 5 (тот же размер, что у lecture04_qr.png)."""
    import qrcode

    img = qrcode.make("https://ilyachichkanov.github.io/Reinforcement-learning/lecture05.html", box_size=8, border=2)
    img.resize((328, 328)).save(OUT / "lecture05_qr.png")


def lecture06_qr():
    """QR-код страницы-спутника лекции 6 (тот же размер, что у lecture05_qr.png)."""
    import qrcode

    img = qrcode.make("https://ilyachichkanov.github.io/Reinforcement-learning/lecture06.html", box_size=8, border=2)
    img.resize((328, 328)).save(OUT / "lecture06_qr.png")


BASELINE_Q = {"ничего не делать": -140.0, "включить левый двигатель": -130.0, "включить главный двигатель": -100.0,
              "включить правый двигатель": -130.0}


def simulate_baseline(seed=0, batches=20_000, n=20, lr=0.002, spread=30.0):
    """Один шаг REINFORCE в одном состоянии: что даёт вычитание из G (шпаргалка по градиенту стратегии).

    Сеть в этом состоянии — четыре логита, все действия по 25 %. Средний G после действия — BASELINE_Q,
    сам G — это среднее плюс нормальный шум с разбросом spread. Батч — n шагов из этого состояния.
    Для каждого из batches батчей делается один шаг по loss = −mean(вес · log π) с шагом обучения lr
    и записывается, на сколько процентных пунктов изменилась вероятность лучшего действия «включить главный двигатель».
    Возвращает {"b0": …, "bV": …, "bQ": …} — массивы изменений для весов G, G − V(s) и G − Q(s, a)."""
    rng = np.random.default_rng(seed)
    q = np.array(list(BASELINE_Q.values()))
    pi = np.full(4, 0.25)
    v = float(pi @ q)                                    # V(s) = Σ π(a) Q(s, a) = −125
    out = {}
    for name in ("b0", "bV", "bQ"):
        change = np.empty(batches)
        for i in range(batches):
            a = rng.choice(4, size=n, p=pi)              # какие действия выбраны в батче
            G = q[a] + spread * rng.standard_normal(n)
            w = G if name == "b0" else (G - v if name == "bV" else G - q[a])
            z = lr * (w[:, None] * (np.eye(4)[a] - pi)).mean(0)   # шаг по логитам: градиент log π = e_a − π
            p = np.exp(z) / np.exp(z).sum()
            change[i] = 100 * (p[2] - 0.25)
        out[name] = change
    return out


def baseline_effect():
    """Три гистограммы: как один шаг REINFORCE меняет вероятность лучшего действия при весе G, G − V(s) и G − Q(s, a)."""
    sim = simulate_baseline()
    rows = [("b0", "Без вычитания: вес = $G$ (все веса отрицательные, около −125)"),
            ("bV", "Вычли общий уровень: вес = $G - V(s)$, где $V(s) = -125$"),
            ("bQ", "Вычли у каждого действия своё среднее: вес = $G - Q(s, a)$")]
    lo, hi, width = -1.6, 2.2, 0.05
    edges = np.arange(lo, hi + width / 2, width)
    shares = {k: 100 * np.histogram(np.clip(sim[k], lo + 1e-9, hi - 1e-9), bins=edges)[0] / len(sim[k]) for k, _ in rows}
    ymax = max(s.max() for s in shares.values())
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes, rows):
        d, share, left = sim[key], shares[key], edges[:-1]
        ax.bar(left, share, width=width * 0.86, align="edge",
               color=[C_ACCENT if x + width / 2 < 0 else C_AGENT for x in left])
        ax.axvline(0, color=C_TEXT, lw=1.2)
        m, down = d.mean(), 100 * (d < 0).mean()
        ax.plot([m], [-0.11 * ymax], marker="^", ms=11, color=C_TEXT, clip_on=False, zorder=5)
        ax.text(m + 0.06, -0.11 * ymax, "в среднем " + ("0" if abs(m) < 0.005 else f"{m:+.2f} п.п."),
                va="center", fontsize=12, color=C_TEXT)
        ax.set_title(title, loc="left", fontsize=13.5, pad=7, color=C_TEXT)
        ax.text(0.995, 0.97, f"вероятность лучшего действия\nснизилась в {down:.0f} % батчей", transform=ax.transAxes,
                ha="right", va="top", fontsize=13, color=C_TEXT, weight="bold", linespacing=1.3)
        ax.grid(axis="y", color="#E6E6E6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#999999")
        ax.tick_params(colors="#555555", labelsize=12)
    axes[0].set_ylim(-0.22 * ymax, ymax * 1.08)
    axes[1].set_ylabel("доля батчей, %", fontsize=12.5, color="#555555")
    axes[-1].set_xlabel("на сколько п.п. изменилась вероятность лучшего действия за один шаг (было 25 %)", fontsize=12.5)
    fig.suptitle("Один шаг REINFORCE в одном состоянии: что даёт вычитание из $G$", x=0.01, ha="left",
                 fontsize=15, weight="bold", y=0.99)
    means = [f"{name} {g:.0f}".replace("-", "−") for name, g in BASELINE_Q.items()]
    fig.text(0.01, 0.955, "Симуляция: 20 000 батчей по 20 шагов. Сеть выбирает каждое из четырёх действий с вероятностью 25 %.\n"
             f"Средний $G$ после действия: {means[0]}, {means[1]},\n{means[2]}, {means[3]}.\n"
             "Лучшее действие — «включить главный двигатель». Разброс $G$ ±30.",
             fontsize=12, color="#555555", va="top")
    from matplotlib.patches import Patch
    fig.legend([Patch(color=C_ACCENT), Patch(color=C_AGENT)],
               ["шаг снизил вероятность лучшего действия", "шаг повысил вероятность лучшего действия"],
               loc="upper left", bbox_to_anchor=(0.005, 0.845), ncol=2, frameon=False, fontsize=12, handlelength=1.2)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.77, bottom=0.07, hspace=0.45)
    fig.savefig(OUT / "baseline_effect.png", dpi=DPI)
    plt.close(fig)
    from PIL import Image                              # палитра на 256 цветов: файл в 2–3 раза меньше, на глаз без разницы
    Image.open(OUT / "baseline_effect.png").convert("RGB").quantize(256).save(OUT / "baseline_effect.png", optimize=True)
    return {k: {"mean": float(v.mean()), "down": float(100 * (v < 0).mean())} for k, v in sim.items()}



def ac_scheme_tail():
    """Схема актора-критика, которой заканчивается лекция 8 (draw_ac_scheme("tail") из ac_plots.py), картинкой —
    для раздела «Повторение» лекции 9. Вложением с палитрой она в 2–3 раза легче, чем вывод ячейки."""
    import sys
    sys.path.insert(0, str(OUT.parent / "08-actor-critic" / "lecture"))
    from ac_plots import draw_ac_scheme
    draw_ac_scheme("tail")
    plt.savefig(OUT / "ac_scheme_tail.png", dpi=110, bbox_inches="tight")
    plt.close("all")

if __name__ == "__main__":
    for fn in (agent_env_loop, ml_paradigms, rl_timeline, rl_origins, rl_taxonomy, mdp_gridworld, course_map, markov_chain, cem_loop,
               env_anatomy, wrapper_onion, reward_types, observation_vs_state, action_spaces, policy_types,
               return_recursion, gridworld_rules, from_episodes_to_steps, q_choice, v_vs_q, v_q_link, pi_star_collapse, bellman_substitution, two_equations, vi_update, policy_iteration_loop, lottery_mdp, bellman_family,
               value_meaning, values_four_cases, where_we_average, q_four_cases, q_where_we_average, pe_update,
               recap_week2, model_vs_sample, running_mean, mc_vs_td, backup_diagrams, vi_vs_q_learning, eps_greedy,
               sarsa_vs_q, on_off_policy, value_based_map,
               ql_recap, update_shift, cliff_rules, max_bias, td_loss,
               corridor_rules, lecture05_qr, lecture06_qr, baseline_effect, ac_scheme_tail):
        fn()
        print("saved", fn.__name__)
