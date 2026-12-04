"""Картинки лекции 9 «PPO».

Читать этот файл не обязательно: всё, что нужно на лекции, показано картинками.
Рисовальщики принимают ax=None, рисуют и возвращают ax.

    draw_pg_step(lr=0.02, episode=EPISODE_EXAMPLE, zoom=(2, 41, 97))
        повторение: эпизод (шаг, выбранное действие, вес) и три его шага крупно — вероятности до обновления и после
    plot_rho(trace, passes=(1, 10), eps=0.2)
        насколько изменилась стратегия: по строке на число проходов, точка — шаг куска; красные точки вышли за коридор;
        подписаны два шага, где вероятность сильнее всего выросла и сильнее всего упала. trace — словарь trace_rho
    plot_passes(plain, clipped, eps=0.2)
        те же два шага и доля шагов за коридором — после каждого прохода, без клиппинга и с ним (три панели);
        в лекции с 04.12 не используется — вместо неё печать print_outside из ppo_core
    draw_thrust(mu=0.6, sigma=0.5, u=1.3)
        как стратегия выбирает тягу: колокол вокруг среднего, случайное u, среде уходит clip(u); числа для примера
    draw_clip(eps=0.2, adv=(+1, -1))
        слагаемое шага как функция ρ при положительном и при отрицательном преимуществе, две панели:
        где линия ровная — шаг сеть не двигает, где наклонная — двигает; в лекции с 04.12 не используется —
        вместо неё три случая списком и пример toy_passes
    plot_lander_steps(runs, ax=None, title="", window=100)
        кривые обучения по шагам в среде; runs — словарь {вариант: список историй «эпизоды × 2»}
    draw_ppo_scheme(ax=None)
        одно обновление PPO: кусок → преимущества → несколько проходов с обрезанным отношением
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

C_AGENT, C_ENV, C_REWARD, C_ACCENT, C_GREY = "#4C72B0", "#55A868", "#DD8452", "#C44E52", "#888888"
ACTION_NAMES = ("ничего не делать", "включить левый двигатель", "включить главный двигатель", "включить правый двигатель")


def _lines(name):
    """Название действия в несколько строк — для клеток и подписей под столбиками."""
    return "ничего\nне делать" if name == ACTION_NAMES[0] else name.replace(" ", "\n")
COLOURS = {"PPO": C_AGENT, "один проход": C_GREY, "10 проходов": C_ACCENT,      # порядок важен: первое совпадение
           "A2C": C_AGENT, "актор-критик": C_GREY, "непрерывные": C_ENV}


def _colour(name):
    return next((c for key, c in COLOURS.items() if key in name), C_AGENT)


def _box(ax, x, y, w, h, text, color, face="#ffffff", size=12, weight="normal", lw=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=face, edgecolor=color, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight)


def _arrow(ax, a, b, color="k", lw=2.2, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=20, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def _outside(rho, eps):
    """Доля шагов (в процентах), у которых ρ вышло за коридор [1 − ε, 1 + ε]."""
    return 100 * np.mean((rho < 1 - eps) | (rho > 1 + eps))


def _passes_label(k):
    return "один проход" if k == 1 else f"{k} проходов"


def _extremes(trace):
    """Два шага куска: где за все проходы вероятность выбранного действия сильнее всего выросла и где сильнее всего упала."""
    last = trace["rho"][-1]
    return int(last.argmax()), int(last.argmin())


# пример эпизода для повторения: (шаг, действие, вес); None — пропущенные шаги «…»; числа для примера
EPISODE_EXAMPLE = ((1, 0, 3), (2, 2, 10), (3, 1, -1), None, (41, 2, 2), None, (97, 2, -10), None)


def draw_pg_step(lr=0.02, episode=EPISODE_EXAMPLE, zoom=(2, 41, 97)):
    """Повторение: что делает слагаемое одного шага эпизода.
    Сверху — эпизод (числа для примера): на каждом шаге модуль выбирает действие, у каждого шага свой вес;
    рамка синяя при весе > 0, красная при весе < 0; шаги из zoom выделены. Снизу — эти шаги крупно: в состоянии шага
    до обновления все четыре действия по 25 %, шаг по loss = −вес · log π(выбранного действия) с шагом обучения lr
    (сеть в состоянии для наглядности — четыре числа-предпочтения, из которых softmax делает вероятности).
    Возвращает нижние панели в порядке zoom."""
    fig = plt.figure(figsize=(13.5, 7.6), dpi=78)        # dpi 78: в Colab картинку всё равно сжимает до ширины ячейки
    grid = fig.add_gridspec(2, len(zoom), height_ratios=[1.25, 2.2], hspace=0.85)
    top = fig.add_subplot(grid[0, :])
    gap = 1.14
    for i, item in enumerate(episode):
        x0 = i * gap
        if item is None:
            top.text(x0 + 0.5, 0.5, "…", ha="center", va="center", fontsize=22, color=C_GREY)
            continue
        step, action, weight = item
        big = step in zoom
        top.add_patch(FancyBboxPatch((x0, 0.04), 1.0, 0.92, boxstyle="round,pad=0.0,rounding_size=0.08",
                                     facecolor="#EEF2F8" if big else "#ffffff",
                                     edgecolor=C_AGENT if weight > 0 else C_ACCENT, lw=3.2 if big else 1.5))
        sign = f"{weight:+d}".replace("-", "−")
        top.text(x0 + 0.5, 0.5, f"шаг {step}\n{_lines(ACTION_NAMES[action])}\nвес {sign}",
                 ha="center", va="center", fontsize=12, weight="bold" if big else "normal", linespacing=1.25)
    top.set_xlim(-0.05, len(episode) * gap - 0.1)
    top.set_ylim(0, 1)
    top.axis("off")
    top.set_title("Эпизод: на каждом шаге модуль выбирает действие, у каждого шага свой вес (числа для примера)",
                  fontsize=13.5, loc="left", pad=10)
    top.text(0, -0.2, "Три выделенных шага крупно — что делает слагаемое одного шага.\n"
             "В состоянии шага до обновления все четыре действия по 25 %:", transform=top.transAxes,
             fontsize=13, va="top", linespacing=1.4)

    steps = {item[0]: item for item in episode if item is not None}
    axes = [fig.add_subplot(grid[1, k]) for k in range(len(zoom))]
    before, x = np.full(4, 0.25), np.arange(4)
    for ax, step in zip(axes, zoom):
        _, action, weight = steps[step]
        z = lr * weight * (np.eye(4)[action] - before)     # градиент log π(выбранного) по предпочтениям: e_a − π
        after = np.exp(z) / np.exp(z).sum()
        other = (action + 1) % 4
        ax.bar(x - 0.2, 100 * before, width=0.38, color="#D0D0D0", label="до шага")
        ax.bar(x + 0.2, 100 * after, width=0.38, color=C_AGENT, label="после шага")
        ax.text(action + 0.2, 100 * max(after[action], 0.25) + 0.8, f"{100 * after[action]:.1f} %", ha="center",
                va="bottom", fontsize=12.5, weight="bold")
        sign = f"{weight:+d}".replace("-", "−")
        ax.set_title(f"шаг {step}, вес {sign}\nвероятность выбранного действия: 25 → {100 * after[action]:.1f} %\n"
                     f"вероятность каждого другого: 25 → {100 * after[other]:.1f} %", fontsize=12, linespacing=1.3)
        ax.set_xticks(x)
        ax.set_xticklabels([_lines(name) for name in ACTION_NAMES], fontsize=12)
        ax.set_ylim(0, 35)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    axes[0].set_ylabel("вероятность, %", fontsize=12.5)
    axes[0].legend(fontsize=12, loc="upper left", frameon=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.12, wspace=0.1)
    return axes


def plot_rho(trace, passes=(1, 10), eps=0.2, seed=0):
    """Отношения ρ = π_новая / π_старая по шагам куска: по строке на число проходов, точка — один шаг.
    Серая полоса — коридор [1 − ε, 1 + ε], красные точки — за ним. На последней строке подписаны два шага:
    наибольший рост и наибольшее падение вероятности (действие и проценты «было → стало»)."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(12, 2.3 + 1.1 * len(passes)))
    ax.axvspan(1 - eps, 1 + eps, color=C_GREY, alpha=0.18)
    ax.axvline(1, color="k", lw=1.2, ls=":")
    marked = _extremes(trace) if passes[-1] == len(trace["rho"]) - 1 else ()
    for row, k in enumerate(passes):
        rho = trace["rho"][k]
        y = row + rng.uniform(-0.22, 0.22, size=len(rho))
        if row == len(passes) - 1:
            y[list(marked)] = row                                            # подписанные точки — ровно на строке
        inside = (rho >= 1 - eps) & (rho <= 1 + eps)
        ax.scatter(np.clip(rho[inside], 0, 3), y[inside], s=14, color=C_AGENT, alpha=0.45)      # в коридоре
        ax.scatter(np.clip(rho[~inside], 0, 3), y[~inside], s=18, color=C_ACCENT, alpha=0.75)   # за коридором
        share = _outside(rho, eps)
        ax.text(3.05, row, f"за коридором {share:.0f} %", va="center", fontsize=12.5, weight="bold",
                color=C_ACCENT if share > 20 else "k")
    top = len(passes) - 1
    for step in marked:
        rho, p_old = trace["rho"][-1][step], trace["p_old"][step]
        x = min(rho, 3)
        ax.scatter([x], [top], s=80, facecolor="none", edgecolor="k", lw=1.8, zorder=3)
        ax.annotate(f"шаг {step}: «{ACTION_NAMES[trace['actions'][step]]}»\nвероятность {100 * p_old:.0f} % → {100 * p_old * rho:.0f} %",
                    xy=(x, top + 0.06), xytext=(x, top + 0.55), ha="center", va="bottom", fontsize=12,
                    arrowprops=dict(arrowstyle="-", color="k", lw=1.2))
    ax.text(1, -0.5, f"коридор [{1 - eps:.1f}, {1 + eps:.1f}]", ha="center", va="center", fontsize=12,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_yticks(range(len(passes))); ax.set_yticklabels([_passes_label(k) for k in passes], fontsize=12.5)
    ax.set_ylim(-0.6, len(passes) - 0.3 + (0.75 if marked else 0)); ax.set_xlim(0, 3)
    ax.set_xlabel(r"$\rho$ — во сколько раз изменилась вероятность выбранного действия", fontsize=12.5)
    ax.tick_params(axis="x", labelsize=11); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return ax


def plot_passes(plain, clipped, eps=0.2):
    """Что делает клиппинг с тем же куском: слева и в середине — вероятности двух действий после каждого прохода
    (шаги, где без клиппинга вероятность сильнее всего выросла и сильнее всего упала), справа — доля шагов за коридором.
    Красный — без клиппинга, синий — с клиппингом. Серая полоса — коридор вокруг старой вероятности."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    passes = np.arange(len(plain["rho"]))
    for ax, step in zip(axes[:2], _extremes(plain)):
        p_old = 100 * plain["p_old"][step]
        ax.axhspan(p_old * (1 - eps), p_old * (1 + eps), color=C_GREY, alpha=0.18)
        ax.plot(passes, p_old * plain["rho"][:, step], "o-", color=C_ACCENT, lw=2.4, ms=5, label="без клиппинга")
        ax.plot(passes, p_old * clipped["rho"][:, step], "o-", color=C_AGENT, lw=2.4, ms=5, label="с клиппингом (PPO)")
        ax.text(len(passes) - 1, p_old * (1 - eps), f"коридор ±{100 * eps:.0f} %  ", ha="right", va="bottom",
                fontsize=11, color="#555555")
        ax.set_title(f"«{ACTION_NAMES[plain['actions'][step]]}», шаг {step} куска", fontsize=13)
        ax.set_ylabel("вероятность действия, %", fontsize=12)
    axes[0].legend(fontsize=11.5, loc="upper left")
    shares = [[_outside(rho, eps) for rho in trace["rho"]] for trace in (plain, clipped)]
    axes[2].plot(passes, shares[0], "o-", color=C_ACCENT, lw=2.4, ms=5, label="без клиппинга")
    axes[2].plot(passes, shares[1], "o-", color=C_AGENT, lw=2.4, ms=5, label="с клиппингом (PPO)")
    axes[2].set_title("весь кусок", fontsize=13)
    axes[2].set_ylabel("шагов за коридором, %", fontsize=12)
    axes[2].legend(fontsize=11.5, loc="upper left")
    for ax in axes:
        ax.set_xlabel("сколько проходов сделано", fontsize=12); ax.set_xticks(passes)
        ax.tick_params(labelsize=11); ax.grid(alpha=0.3)
    fig.tight_layout()
    return axes


def draw_thrust(mu=0.6, sigma=0.5, u=1.3, ax=None):
    """Как стратегия выбирает тягу (числа для примера): сеть выдаёт среднее mu, вокруг него — колокол с разбросом sigma;
    случайное u берётся из колокола; среде уходит clip(u, −1, 1), а log π — логарифм высоты колокола в самой точке u."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.2))
    x = np.linspace(-2.2, 2.6, 500)
    height = lambda z: np.exp(-0.5 * ((z - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    peak = height(mu)
    ax.axvspan(-1, 1, color=C_ENV, alpha=0.10)
    ax.text(0, -0.17 * peak, "двигатель умеет от −1 до 1", ha="center", va="center", fontsize=12, color=C_ENV,
            weight="bold")
    ax.plot(x, height(x), color=C_AGENT, lw=3)
    ax.plot([mu, mu], [0, peak], color=C_AGENT, lw=1.5, ls="--")
    ax.text(mu - 0.06, peak * 1.04, f"$\\mu = {mu}$ — вокруг этого значения\nсеть выбирает команду", ha="right", va="bottom",
            fontsize=12)
    ax.annotate("", xy=(mu + sigma, height(mu + sigma)), xytext=(mu, height(mu + sigma)),
                arrowprops=dict(arrowstyle="<->", color=C_AGENT, lw=1.6))
    ax.text(mu + sigma / 2 + 0.03, height(mu + sigma) * 0.93, f"разброс\n$\\sigma = {sigma}$", ha="center", va="top",
            fontsize=12, color=C_AGENT)
    ax.plot([u, u], [0, height(u)], color=C_ACCENT, lw=1.8, ls=":")
    ax.scatter([u], [height(u)], s=40, color=C_ACCENT, zorder=3)
    ax.scatter([u], [0], s=90, color=C_ACCENT, zorder=3)
    ax.text(u + 0.08, height(u), f"$\\log \\pi$ — по высоте\nколокола в точке $u$", ha="left", va="bottom",
            fontsize=12, color=C_ACCENT)
    ax.annotate("", xy=(1, 0.03 * peak), xytext=(u, 0.03 * peak),
                arrowprops=dict(arrowstyle="-|>", color=C_ACCENT, lw=2, mutation_scale=18))
    ax.text(u + 0.08, -0.04 * peak, f"выпало $u = {u}$,\nсреде уходит 1", ha="left", va="top", fontsize=12,
            color=C_ACCENT, weight="bold")
    ax.set_xlim(-2.2, 2.6); ax.set_ylim(-0.27 * peak, peak * 1.3)
    ax.set_xlabel("тяга главного двигателя", fontsize=12.5); ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.axhline(0, color="k", lw=1)
    return ax


def draw_clip(eps=0.2, adv=(1.0, -1.0)):
    """Слагаемое шага min(ρA, clip(ρ)A) как функция ρ — при A > 0 и при A < 0.
    Обрезка есть только с той стороны, куда шагу выгодно уходить; с другой стороны наклон остаётся."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), sharey=False)
    grid = np.linspace(0, 2.2, 400)
    for ax, A in zip(axes, adv):
        plain = grid * A
        clipped = np.clip(grid, 1 - eps, 1 + eps) * A
        taken = np.minimum(plain, clipped)
        ax.plot(grid, plain, color=C_GREY, lw=1.8, ls="--", label=r"без клиппинга: $\rho A$")
        ax.plot(grid, taken, color=C_AGENT, lw=3, label=r"PPO: меньшее из $\rho A$ и $\mathrm{clip}(\rho) A$")
        ax.axvspan(1 - eps, 1 + eps, color=C_GREY, alpha=0.18)
        ax.axvline(1, color="k", lw=1.2, ls=":")
        flat = (1 + eps, 2.2) if A > 0 else (0, 1 - eps)
        ax.axvspan(*flat, color=C_ACCENT, alpha=0.10)
        ax.text(np.mean(flat), A * (0.35 if A > 0 else 1.2), "здесь линия ровная:\nшаг сеть не двигает",
                ha="center", va="center", fontsize=12, color=C_ACCENT, weight="bold")
        back = 0.4 if A > 0 else 1.7                                   # сторона, где обрезки нет
        ax.text(back, back * A + (0.55 if A > 0 else 0.6), "здесь наклон остался:\nшаг тянет обратно",
                ha="center", va="center", fontsize=11.5, color=C_AGENT)
        ax.set_title("хорошее действие: $A > 0$" if A > 0 else "плохое действие: $A < 0$", fontsize=13)
        ax.set_xlabel(r"$\rho$", fontsize=13); ax.set_ylabel("слагаемое шага (мы его увеличиваем)", fontsize=12)
        ax.tick_params(labelsize=11); ax.grid(alpha=0.3)
        ax.legend(fontsize=11.5, loc="upper left" if A > 0 else "lower left")      # не закрывать подпись справа
    fig.tight_layout()
    return axes


def plot_lander_steps(runs, ax=None, title="", window=100):
    """Кривые обучения по шагам в среде: тонкие линии — запуски, жирная — среднее по запускам."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.6))
    for name, histories in runs.items():
        colour = _colour(name)
        end = min(history[-1, 0] for history in histories)
        grid = np.linspace(0, end, 200)
        curves = []
        for history in histories:
            steps, totals = np.asarray(history).T
            smooth = np.array([totals[max(0, k - window + 1):k + 1].mean() for k in range(len(totals))])
            curves.append(np.interp(grid, steps, smooth))
            ax.plot(grid / 1000, curves[-1], color=colour, lw=1, alpha=0.28)
        ax.plot(grid / 1000, np.mean(curves, axis=0), color=colour, lw=3.2, label=name)
    ax.axhline(200, color=C_GREY, lw=1.5, ls="--")
    ax.text(0, 208, "средняя награда 200", ha="left", va="bottom", fontsize=11.5, color=C_GREY)
    ax.set_ylim(-300, 300)
    ax.set_xlabel("шагов в среде, тысяч", fontsize=12.5)
    ax.set_ylabel(f"сумма наград за эпизод,\nсреднее за {window} эпизодов", fontsize=12.5)
    ax.tick_params(labelsize=11); ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=12)
    ax.set_title(title, fontsize=13)
    return ax


def draw_ppo_scheme(ax=None):
    """Одно обновление PPO: кусок собирается один раз, а проходов по нему несколько."""
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 4.6))
    _box(ax, 0.0, 2.2, 2.6, 1.1, "среда:\nлунный модуль", C_ENV, size=12.5, weight="bold")
    _box(ax, 3.4, 2.2, 3.4, 1.1, "кусок из $n$ шагов:\n$s_t, a_t, r_t$ и $\\log \\pi_{\\text{старая}}$", C_ACCENT,
         face="#f7dfe0", size=12.5, weight="bold")
    _arrow(ax, (2.7, 2.75), (3.3, 2.75), C_ENV)
    _box(ax, 7.6, 2.2, 3.0, 1.1, "преимущества\n$A_t = G_t - V_w(s_t)$", "k", size=12.5)
    _arrow(ax, (6.9, 2.75), (7.5, 2.75), "k")
    _box(ax, 11.4, 2.2, 3.2, 1.1, "проход по куску:\n$\\rho_t$, обрезка, шаг", C_AGENT,
         face="#dfe7f3", size=12.5, weight="bold")
    _arrow(ax, (10.7, 2.75), (11.3, 2.75), "k")
    ax.add_patch(FancyArrowPatch((14.45, 2.1), (11.55, 2.1), arrowstyle="-|>", mutation_scale=20, lw=2.2,
                                 color=C_AGENT, connectionstyle="arc3,rad=-0.55", shrinkA=2, shrinkB=2))
    ax.text(13.0, 1.05, "10 проходов по одному куску", ha="center", va="center", fontsize=12.5, color=C_AGENT,
            weight="bold")
    _arrow(ax, (11.4, 3.5), (1.3, 3.5), C_AGENT, rad=0.12, lw=1.8)
    ax.text(6.4, 4.0, "после всех проходов стратегия собирает следующий кусок", ha="center", fontsize=12, color=C_AGENT)
    ax.text(5.1, 1.5, "кусок собран один раз — шаги в среде тратятся только здесь", ha="center", fontsize=12, color=C_ACCENT)
    ax.set_xlim(-0.3, 15.2); ax.set_ylim(0.8, 4.4); ax.axis("off")
    return ax
