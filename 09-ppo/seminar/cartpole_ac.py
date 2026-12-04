"""Служебный модуль семинара 9: CartPole и сети для актора-критика и PPO, картинки; ★ маятник.

Читать этот файл не обязательно: всё, что нужно на семинаре, — вызвать функции ниже.
То, что делает алгоритм (G_t с хвостом, две части loss, слагаемые PPO, проходы по куску), вы пишете сами в ноутбуке.

Среда и сети
    make_cartpole()                       среда CartPole-v1
    make_net(n_in, n_out, seed)           сеть n_in → 64 → 64 → n_out, как в лекциях 8–9:
                                          make_net(4, 2, seed) — актор (два предпочтения: ← и →), make_net(4, 1, seed) — критик
    collect(actor, env, s, rng, n)        кусок до n шагов стратегией-сетью из состояния s (раньше — если эпизод кончился).
                                          Возвращает состояния (шагов × 4), действия, награды, log π выбранных действий
                                          у стратегии, которая собрала кусок (logp_old), следующее состояние,
                                          terminated, truncated — как collect в лекции 9
    log_probs_of(actor, states, actions)  log π(a_t | s_t) текущей стратегии для всех шагов куска — тензор (лекции 5, 8)
    episode_lengths(actor, episodes=100, seed=0)
                                          сколько шагов простоял шест в каждом из episodes эпизодов (действия — по вероятностям)
    share_outside(rho, eps=0.2)           для каждой строки rho — доля шагов (%), у которых ρ вышло за коридор [1 − ε, 1 + ε]
    chunk_for_check(seed=0)               для проверки 4.2: словарь с аргументами ppo_update — необученные актор и критик
                                          (при каждом вызове одни и те же), их оптимизатор и один кусок — эпизод
                                          необученной сети: states, actions, G (γ = 0.99), logp_old

Обвязка опытов
    print_runs(name, histories)           сводка варианта по запускам, две строки: итог обучения (среднее последних
                                          100 эпизодов) и в скольких запусках среднее 100 эпизодов дошло до 475
    steps_to_level(history, level=475, window=100)
                                          сколько шагов в среде сделано, когда среднее window эпизодов впервые достигло level
    История запуска — массив «эпизоды × 2»: (сколько шагов в среде сделано к концу эпизода, сумма наград эпизода).

Рисовальщики (принимают ax=None, рисуют, возвращают ax)
    plot_runs(runs, ax=None, title="", window=100, level=475, ylabel=..., legend=True)
                                          кривые обучения: по горизонтали шаги в среде, по вертикали среднее window эпизодов;
                                          runs — словарь {вариант: список историй}; тонкие линии — запуски, жирная — среднее
    plot_variants(runs, window=100, level=475)
                                          то же, но каждый вариант на своей панели (ось общая); рисует панели и возвращает их
    plot_targets(curves, ax=None)         G_t по шагам одного эпизода; curves — словарь {подпись: массив G_t}
    plot_outside(outside, ax=None, eps=0.2)
                                          доля шагов за коридором после каждого прохода по куску, в среднем по кускам
                                          и запускам; outside — словарь {вариант: список массивов «куски × проходы»}
    plot_episodes(history, outside, title="")
                                          один запуск по эпизодам: сверху — сколько шагов простоял шест, снизу — доля шагов
                                          куска за коридором после последнего прохода (кусок здесь — один эпизод);
                                          рисует две панели и возвращает их

★ Маятник
    make_pendulum()                       среда Pendulum-v1
    collect_gaussian(actor, log_sigma, env, s, rng, n)
                                          кусок до n шагов: действие u = μ + σ·ξ, где μ = actor(s), σ = e^{log_sigma},
                                          ξ — стандартный нормальный шум; среде уходит clip(u, −2, 2), в кусок пишется u.
                                          Возвращает состояния, действия u (шагов × 1), награды, следующее состояние,
                                          terminated, truncated
    pendulum_episode(actor, seed=0)       один эпизод средним действием μ (без шума): угол маятника по шагам в градусах
                                          и сумма наград эпизода
    plot_angles(curves, ax=None)          угол по шагам эпизода; curves — словарь {подпись: массив углов}
"""
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

C_AGENT, C_ENV, C_REWARD, C_ACCENT, C_GREY = "#4C72B0", "#55A868", "#DD8452", "#C44E52", "#888888"
CHECK_LR = 0.003                  # шаг оптимизатора в проверке 4.2
COLOURS = {"с клиппингом": C_AGENT, "без клиппинга": C_ACCENT, "один проход": C_GREY,   # порядок важен: первое совпадение
           "актор-критик": C_REWARD, "маятник": C_ENV, "хвост 0": C_ACCENT, "хвост": C_AGENT,
           "до обучения": C_GREY, "после обучения": C_ENV}


def _colour(name):
    return next((c for key, c in COLOURS.items() if key in name), C_AGENT)


# ------------------------------------------------------------------ среда и сети

def make_cartpole():
    return gym.make("CartPole-v1")


def make_net(n_in, n_out, seed):
    # сеть: состояние (n_in чисел) -> n_out чисел
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(n_in, 64), torch.nn.Tanh(),
                               torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, n_out))


def collect(actor, env, s, rng, n):
    """Кусок до n шагов стратегией-сетью из состояния s; раньше — если эпизод кончился.
    Кроме состояний, действий и наград запоминает log π(a_t | s_t) той стратегии, которая собрала кусок."""
    states, actions, rewards, logp_old = [], [], [], []
    terminated = truncated = False
    for _ in range(n):
        with torch.no_grad():
            logp_all = torch.log_softmax(actor(torch.as_tensor(s)), dim=-1)
            probs = logp_all.exp().numpy().astype(float)
        a = int(rng.choice(len(probs), p=probs / probs.sum()))
        s2, r, terminated, truncated, _ = env.step(a)
        states.append(s); actions.append(a); rewards.append(r); logp_old.append(float(logp_all[a]))
        s = s2
        if terminated or truncated:
            break
    return (np.array(states, dtype=np.float32), np.array(actions), np.array(rewards, dtype=np.float32),
            np.array(logp_old, dtype=np.float32), s, terminated, truncated)


def log_probs_of(actor, states, actions):
    # log π(a_t | s_t) для всех шагов: из строки t таблицы «шаги × 2 действия» — столбец выбранного действия a_t
    log_pi = torch.log_softmax(actor(torch.as_tensor(states)), dim=-1)
    return log_pi[torch.arange(len(actions)), torch.as_tensor(actions)]


def episode_lengths(actor, episodes=100, seed=0):
    """Сколько шагов простоял шест в каждом из episodes эпизодов; действия выбираются по вероятностям стратегии."""
    env, rng = make_cartpole(), np.random.default_rng(seed)
    lengths = []
    for k in range(episodes):
        s, _ = env.reset(seed=seed * 10_000 + k)
        lengths.append(len(collect(actor, env, s, rng, 500)[2]))
    return np.array(lengths)


def chunk_for_check(seed=0, lr=CHECK_LR):
    """Аргументы ppo_update для проверки 4.2: необученные сети, их оптимизатор и один кусок — эпизод необученной сети.
    G посчитаны здесь же (γ = 0.99, хвост 0: эпизод кончился падением шеста). Шаг оптимизатора больше, чем в обучении,
    чтобы за 10 проходов стратегия заметно сдвинулась."""
    actor, critic = make_net(4, 2, seed), make_net(4, 1, seed + 1000)
    env, rng = make_cartpole(), np.random.default_rng(seed)
    s, _ = env.reset(seed=seed)
    states, actions, rewards, logp_old, *_ = collect(actor, env, s, rng, 500)
    G, acc = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        acc = rewards[t] + 0.99 * acc; G[t] = acc
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=lr)
    return {"actor": actor, "critic": critic, "opt": opt, "states": torch.as_tensor(states),
            "actions": torch.as_tensor(actions), "G": torch.as_tensor(G, dtype=torch.float32),
            "logp_old": torch.as_tensor(logp_old)}


def share_outside(rho, eps=0.2):
    """Для каждой строки rho — доля шагов (в процентах), у которых ρ вышло за коридор [1 − ε, 1 + ε]."""
    rho = np.atleast_2d(rho)
    return 100 * ((rho < 1 - eps) | (rho > 1 + eps)).mean(axis=1)


# ------------------------------------------------------------------ обвязка опытов

def steps_to_level(history, level=475, window=100):
    steps, totals = np.asarray(history).T
    for k in range(window, len(totals) + 1):
        if totals[k - window:k].mean() >= level:
            return int(steps[k - 1])
    return None


def print_runs(name, histories, level=475):
    """Сводка варианта по запускам, две строки: чем обучение закончилось и в скольких запусках среднее 100 эпизодов
    дошло до level хотя бы раз — и осталось ли таким в конце."""
    last = np.array([history[-100:, 1].mean() for history in histories])
    reached = sorted(round(steps / 1000) for steps in map(steps_to_level, histories, [level] * len(histories))
                     if steps is not None)
    print(name)
    print(f"    итог обучения: {last.mean():.0f} (среднее последних 100 эпизодов; по запускам: "
          + ", ".join(f"{x:.0f}" for x in last) + ")")
    print(f"    среднее 100 эпизодов дошло до {level}: хотя бы раз — {len(reached)} из {len(last)} запусков"
          + (f" (за {reached[0]}–{reached[-1]} тыс. шагов)" if len(reached) > 1 else
             f" (за {reached[0]} тыс. шагов)" if reached else "")
          + f", в конце — {(last >= level).sum()} из {len(last)}")


# ------------------------------------------------------------------ рисовальщики

def plot_runs(runs, ax=None, title="", window=100, level=475,
              ylabel="сколько шагов простоял шест,\nсреднее за {window} эпизодов", legend=True):
    """Кривые обучения по шагам в среде. Тонкие линии — запуски, жирная — среднее по запускам."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.4))
    for name, histories in runs.items():
        colour = _colour(name)
        end = min(history[-1, 0] for history in histories)
        grid = np.linspace(0, end, 200)
        curves = []
        for history in histories:
            steps, totals = np.asarray(history).T
            smooth = np.array([totals[max(0, k - window + 1):k + 1].mean() for k in range(len(totals))])
            curves.append(np.interp(grid, steps, smooth))
            ax.plot(grid / 1000, curves[-1], color=colour, lw=1, alpha=0.3)
        ax.plot(grid / 1000, np.mean(curves, axis=0), color=colour, lw=3.2, label=name)
    if level is not None:
        ax.axhline(level, color=C_GREY, lw=1.5, ls="--")
        ax.text(0, level - 8, f"{level}", ha="left", va="top", fontsize=11.5, color=C_GREY)
    ax.set_xlabel("шагов в среде, тысяч", fontsize=12.5)
    ax.set_ylabel(ylabel.format(window=window), fontsize=12.5)
    ax.tick_params(labelsize=11); ax.grid(alpha=0.3)
    if legend:
        ax.legend(loc="best", fontsize=12)
    ax.set_title(title, fontsize=13)
    return ax


def plot_variants(runs, window=100, level=475):
    """Кривые обучения нескольких вариантов, каждый на своей панели; ось общая, над панелью — название варианта."""
    fig, axes = plt.subplots(1, len(runs), figsize=(5.7 * len(runs), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for k, (ax, (name, histories)) in enumerate(zip(axes, runs.items())):
        plot_runs({name: histories}, ax=ax, window=window, level=level, legend=False)
        ax.set_title(name, fontsize=13.5, color=_colour(name), weight="bold")
        if k > 0:
            ax.set_ylabel("")
    fig.tight_layout()
    return axes


def plot_targets(curves, ax=None):
    """G_t по шагам одного эпизода: какую цель получит критик на каждом шаге."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.0))
    for name, G in curves.items():
        steps = np.arange(len(G))
        ax.plot(steps, G, color=_colour(name), lw=3, label=name)
        high = G[-1] > 50                                            # подпись над линией, если линия у верха
        ax.annotate(f"шаг {steps[-1]}: $G$ = {G[-1]:.0f}", (steps[-1], G[-1]), xytext=(-6, 10) if high else (-16, 4),
                    textcoords="offset points", ha="right", va="bottom" if high else "center", fontsize=12,
                    color=_colour(name), bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("шаг эпизода $t$", fontsize=12.5)
    ax.set_ylabel("цель критика $G_t$", fontsize=12.5)
    ax.set_ylim(-5, 115)
    ax.tick_params(labelsize=11); ax.grid(alpha=0.3); ax.legend(loc="lower left", fontsize=12)
    ax.set_title("шест простоял все 500 шагов, эпизод кончился по времени", fontsize=13)
    return ax


def plot_outside(outside, ax=None, eps=0.2):
    """Доля шагов куска, у которых ρ вышло за коридор, после каждого прохода — в среднем по всем кускам и запускам."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.0))
    for name, runs in outside.items():
        mean = np.mean(np.concatenate(runs), axis=0)
        passes = np.arange(1, len(mean) + 1)
        ax.plot(passes, mean, "o-", color=_colour(name), lw=2.6, ms=6, label=name)
        ax.annotate(f"{mean[-1]:.0f} %", (passes[-1], mean[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=12, color=_colour(name))
    ax.set_xlabel("сколько проходов по куску сделано", fontsize=12.5)
    ax.set_ylabel(f"шагов с ρ за коридором\n[{1 - eps:.1f}, {1 + eps:.1f}], %", fontsize=12.5)
    ax.set_xticks(passes); ax.set_xlim(0.6, len(passes) + 1.0); ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=11); ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=12)
    ax.set_title("насколько стратегия уехала от той, что собрала кусок", fontsize=13)
    return ax


def plot_episodes(history, outside, title="", eps=0.2):
    """Один запуск по эпизодам: сколько шагов простоял шест и какая доля шагов куска вышла за коридор
    после последнего прохода. В CartPole эпизод не длиннее 500 шагов, а кусок — до 512, поэтому кусок — один эпизод."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    episodes = np.arange(1, len(history) + 1)
    axes[0].plot(episodes, history[:, 1], color=C_AGENT, lw=1.6)
    axes[0].set_ylabel("шагов простоял\nшест", fontsize=12.5)
    axes[0].set_ylim(0, 520)
    axes[1].bar(episodes, np.asarray(outside)[:len(history), -1], width=1.0, color=C_ACCENT)
    axes[1].set_ylabel(f"шагов с ρ за\n[{1 - eps:.1f}, {1 + eps:.1f}], %", fontsize=12.5)
    axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("номер эпизода", fontsize=12.5)
    for ax in axes:
        ax.tick_params(labelsize=11); ax.grid(alpha=0.3)
    axes[0].set_title(title, fontsize=13)
    fig.tight_layout()
    return axes


# ------------------------------------------------------------------ ★ маятник

def make_pendulum():
    return gym.make("Pendulum-v1")


def collect_gaussian(actor, log_sigma, env, s, rng, n):
    """Кусок до n шагов: действие u = μ + σ·ξ из колокола со средним μ = actor(s) и разбросом σ = e^{log_sigma}.
    Среде уходит clip(u, −2, 2), а в кусок записывается само u: его вероятность и считает log π."""
    states, actions, rewards = [], [], []
    terminated = truncated = False
    for _ in range(n):
        with torch.no_grad():
            u = actor(torch.as_tensor(s)) + log_sigma.exp() * torch.as_tensor(rng.standard_normal(1), dtype=torch.float32)
        s2, r, terminated, truncated, _ = env.step(np.clip(u.numpy(), -2, 2).astype(np.float32))
        states.append(s); actions.append(u.numpy()); rewards.append(r)
        s = s2
        if terminated or truncated:
            break
    return (np.array(states, dtype=np.float32), np.array(actions, dtype=np.float32), np.array(rewards, dtype=np.float32),
            s, terminated, truncated)


def pendulum_episode(actor, seed=0):
    """Один эпизод маятника средним действием μ (без шума). Возвращает угол от верхнего положения по шагам (в градусах)
    и сумму наград эпизода."""
    env = make_pendulum()
    s, _ = env.reset(seed=seed)
    angles, total, done = [], 0.0, False
    while not done:
        angles.append(np.degrees(np.arctan2(s[1], s[0])))
        with torch.no_grad():
            u = actor(torch.as_tensor(s)).numpy()
        s, r, terminated, truncated, _ = env.step(np.clip(u, -2, 2).astype(np.float32))
        total += r
        done = terminated or truncated
    return np.array(angles), float(total)


def plot_angles(curves, ax=None):
    """Угол маятника по шагам эпизода: 0° — вверху, ±180° — внизу."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3.8))
    for name, angles in curves.items():
        ax.plot(np.arange(len(angles)), angles, color=_colour(name), lw=2.6, label=name)
    ax.axhline(0, color=C_GREY, lw=1.2, ls="--")
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("шаг эпизода", fontsize=12.5)
    ax.set_ylabel("угол от верха, °", fontsize=12.5)
    ax.tick_params(labelsize=11); ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=12)
    ax.set_title("маятник: 0° — вверху, ±180° — внизу", fontsize=13)
    return ax
