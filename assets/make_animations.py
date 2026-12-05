"""Анимации (GIF) для семинара 1: скольжение, эпизод, отбор элиты, обучение Cross-Entropy.

Запуск из корня репозитория:

    python assets/make_animations.py              # все
    python assets/make_animations.py slip episode # только названные

GIF пишутся в ``assets/anim/`` и встраиваются в ноутбук вложениями
(``tools/embed_media.py``), поэтому видны на GitHub и в Colab без запуска ноутбука.
mp4 сознательно не используем: в окружении нет ffmpeg, доступны только writer'ы
``pillow`` и ``html``.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import gymnasium as gym
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "01-intro" / "seminar"))
from lake_plots import (ARROWS, ACTION_NAMES, C_ACCENT, C_AGENT, C_ENV, C_GREY,
                        draw_lake, draw_policy, lake_desc, plot_returns, show_transitions)

OUT = ROOT / "assets" / "anim"
DPI = 90
GAMMA = 0.95


def _save(ani, name, fps):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.gif"
    ani.save(path, writer=PillowWriter(fps=fps), dpi=DPI)
    print(f"saved {path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


# --------------------------------------------------------------------------- среда и CEM
def _run(env, policy, rng, max_steps=100):
    s, _ = env.reset(seed=int(rng.integers(1_000_000)))
    states, actions, rewards = [s], [], []
    for _ in range(max_steps):
        a = int(rng.choice(len(policy[s]), p=policy[s]))
        s, r, term, trunc, _ = env.step(a)
        states.append(s); actions.append(a); rewards.append(r)
        if term or trunc:
            break
    return states, actions, rewards


def _ret(rewards, gamma=GAMMA):
    return sum(gamma ** t * r for t, r in enumerate(rewards))


def _elite(sessions, returns, q):
    thr = np.quantile(returns, q)
    mask = np.asarray(returns) >= max(thr, np.min(returns) + 1e-12)
    return thr, mask


def _update(sessions, mask, shape, laplace=0.5, mix=0.5, old=None):
    counts = np.full(shape, laplace)
    for take, (states, actions, _) in zip(mask, sessions):
        if take:
            for s, a in zip(states, actions):
                counts[s, a] += 1
    new = counts / counts.sum(axis=1, keepdims=True)
    return new if old is None else (1 - mix) * old + mix * new


# --------------------------------------------------------------------------- 1. скольжение
def slip():
    """Просим «вправо» из клетки 6 — и видим, что лёд решает иначе. Частоты сходятся к 1/3."""
    env = gym.make("FrozenLake-v1", is_slippery=True)
    env.reset(seed=0)
    desc, s, a = lake_desc(env), 6, 2
    outcomes = sorted({sn for _, sn, _, _ in env.unwrapped.P[s][a]})
    rng = np.random.default_rng(0)
    draws = [int(rng.choice(outcomes)) for _ in range(60)]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.6, 3.3))

    def frame(k):
        axL.clear(); axR.clear()
        show_transitions(env, s, a, ax=axL, title=f"просим «{ACTION_NAMES[a]}» из клетки {s}")
        if k > 0:
            r1, c1 = divmod(draws[k - 1], len(desc[0]))
            axL.add_patch(Circle((c1 + 0.5, r1 + 0.5), 0.17, color=C_ACCENT, zorder=5))
        seen = draws[:k]
        freq = [seen.count(o) / max(k, 1) for o in outcomes]
        labels = [f"клетка {o}" + ("\n(прорубь)" if desc[o // 4][o % 4] == "H" else "") for o in outcomes]
        axR.bar(labels, freq, color=[C_ACCENT if desc[o // 4][o % 4] == "H" else C_ENV for o in outcomes])
        axR.axhline(1 / 3, ls="--", lw=1.2, color=C_GREY)
        axR.text(2.45, 1 / 3 + 0.02, "1/3", fontsize=8, color=C_GREY, ha="right")
        axR.set_ylim(0, 0.75); axR.set_ylabel("доля попыток"); axR.tick_params(labelsize=8)
        axR.set_title(f"попыток: {k}", fontsize=10)

    ani = FuncAnimation(fig, frame, frames=len(draws) + 1, interval=160)
    _save(ani, "slip", fps=6); plt.close(fig)


# --------------------------------------------------------------------------- 2. эпизод
PLAN = [1, 1, 2, 1, 2, 2]            # ↓ ↓ → ↓ → → : маршрут 0-4-8-9-13-14-15 по твёрдому льду
_DR, _DC = [0, 1, 0, -1], [-1, 0, 1, 0]


def _intended(s, a, ncol=4):
    r, c = divmod(s, ncol); rr, cc = r + _DR[a], c + _DC[a]
    return rr * ncol + cc if 0 <= rr < ncol and 0 <= cc < ncol else s


def _play(env, plan, seed):
    s, _ = env.reset(seed=seed)
    states, acts, rews = [s], [], []
    for a in plan:
        s, r, term, trunc, _ = env.step(a)
        states.append(s); acts.append(a); rews.append(r)
        if term or trunc:
            break
    return states, acts, rews


def episode():
    """Один и тот же план на твёрдом и на скользком льду: намерение против результата."""
    hard = gym.make("FrozenLake-v1", is_slippery=False)
    slick = gym.make("FrozenLake-v1", is_slippery=True)
    hard.reset(seed=0); desc, ncol = lake_desc(hard), 4

    runs = [("твёрдый лёд: план работает", _play(hard, PLAN, 0), C_ENV)]
    for seed in range(200):                              # берём прогон, где лёд явно вмешался
        st, ac, rw = _play(slick, PLAN, seed)
        if sum(1 for i, a in enumerate(ac) if st[i + 1] != _intended(st[i], a)) >= 2:
            runs.append(("скользкий лёд: тот же план", (st, ac, rw), C_ACCENT))
            break

    n = max(len(st) for _, (st, _, _), _ in runs)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.3))

    def frame(t):
        for ax, (head, (states, actions, rewards), col) in zip(axes, runs):
            ax.clear(); draw_lake(desc, ax=ax, numbers=True)
            k = min(t, len(states) - 1)
            for i in range(k):
                r0, c0 = divmod(states[i], ncol); r1, c1 = divmod(states[i + 1], ncol)
                ax.plot([c0 + .5, c1 + .5], [r0 + .5, r1 + .5], color=C_AGENT, alpha=.35, lw=2, zorder=2)
            r, c = divmod(states[k], ncol)
            ax.add_patch(Circle((c + .5, r + .5), .2, color=C_AGENT, zorder=3))
            if k < len(actions):
                mark = "как просили" if states[k + 1] == _intended(states[k], actions[k]) else "лёд понёс не туда"
                ax.set_title(f"{head}\nшаг {k}: просим «{ARROWS[actions[k]]}» — {mark}", fontsize=9)
            else:
                win = desc[states[-1] // ncol][states[-1] % ncol] == "G"
                end = "дошли до цели" if win else "провалились в прорубь"
                ax.set_title(f"{head}\n{end}, return = {_ret(rewards):.2f}", fontsize=9, color=col)

    ani = FuncAnimation(fig, frame, frames=n + 1, interval=900)
    _save(ani, "episode", fps=1.1); plt.close(fig)


# --------------------------------------------------------------------------- CEM-прогон
def _cem_log(slippery=False, n_iter=14, n_sessions=250, q=0.7, seed=0):
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    rng = np.random.default_rng(seed)
    policy = np.ones((16, 4)) / 4
    log = {"policies": [policy], "returns": [], "thr": [], "mask": [], "success": []}
    for _ in range(n_iter):
        sessions = [_run(env, policy, rng) for _ in range(n_sessions)]
        returns = np.array([_ret(r) for *_, r in sessions])
        thr, mask = _elite(sessions, returns, q)
        log["returns"].append(returns); log["thr"].append(thr); log["mask"].append(mask)
        log["success"].append(float(np.mean([r[-1] == 1.0 if r else False for *_, r in sessions])))
        policy = _update(sessions, mask, policy.shape, old=policy)
        log["policies"].append(policy)
    return lake_desc(env), log


# --------------------------------------------------------------------------- 3. отбор элиты
def elite():
    """Что делает select_elite: облако эпизодов, порог-квантиль и выжившая элита."""
    desc, log = _cem_log()
    fig, ax = plt.subplots(figsize=(5.0, 3.4))

    def frame(k):
        ax.clear()
        plot_returns(log["returns"][k], threshold=log["thr"][k], elite_mask=log["mask"][k], ax=ax,
                     title=f"итерация {k}: обучаемся на {int(log['mask'][k].sum())} лучших из {len(log['returns'][k])}")

    ani = FuncAnimation(fig, frame, frames=len(log["returns"]), interval=900)
    _save(ani, "elite", fps=1.1); plt.close(fig)


# --------------------------------------------------------------------------- 4. обучение CEM
def cem():
    """Политика по итерациям: из «кубика» вырастают стрелки, доля успехов ползёт вверх."""
    desc, log = _cem_log()
    fig, ax = plt.subplots(figsize=(3.6, 4.0))

    def frame(k):
        ax.clear()
        draw_policy(log["policies"][k], desc, ax=ax,
                    title=f"итерация {k}\nдоля успехов {log['success'][min(k, len(log['success']) - 1)]:.0%}")

    ani = FuncAnimation(fig, frame, frames=len(log["policies"]), interval=900)
    _save(ani, "cem", fps=1.1); plt.close(fig)


ALL = {"slip": slip, "episode": episode, "elite": elite, "cem": cem}


# ═══════════════════════════════════════════════════════════ семинар 2: клетчатый лабиринт
sys.path.insert(0, str(ROOT / "02-environments" / "lecture"))
from gridworld import (GridWorld, mdp_matrices, uniform_policy, greedy_policy,   # noqa: E402
                       run_episode, estimate_values_mc, solve_q_star)
from gridworld_plots import draw_policy, plot_values                             # noqa: E402

MAZE = ["....G", ".##.X", "S...."]            # тот же лабиринт, что в семинаре 2


def _maze(noise=0.1, step_reward=-0.04):
    env = GridWorld(layout=MAZE, step_reward=step_reward, noise=noise)
    P, R = mdp_matrices(env)
    return env, P, R


def vi_wave():
    """Волна ценности: знание о выходе расходится от него по одной клетке за итерацию."""
    env, P, R = _maze()
    hist, Q = [np.zeros_like(R)], np.zeros_like(R)
    for _ in range(22):
        Q = R + GAMMA * (P @ Q.max(axis=1))
        hist.append(Q)

    fig, ax = plt.subplots(figsize=(4.4, 3.2))

    def frame(k):
        ax.clear()
        plot_values(hist[k].max(axis=1), env, ax=ax,
                    title="начальное приближение: одни нули" if k == 0 else f"после {k} итераций")

    _save(FuncAnimation(fig, frame, frames=len(hist), interval=700), "vi_wave", fps=1.4)
    plt.close(fig)


def eval_vs_mc():
    """Монте-Карло шумит и сходится медленно, уравнение даёт тот же ответ сразу и точно."""
    env, P, R = _maze()
    policy = uniform_policy(env)
    Q = np.zeros_like(R)
    for _ in range(400):
        Q = R + GAMMA * (P @ (policy * Q).sum(axis=1))
    V_exact = (policy * Q).sum(axis=1)

    rng = np.random.default_rng(1)
    sessions = [run_episode(env, policy, rng) for _ in range(2000)]
    counts = [5, 10, 20, 40, 80, 150, 300, 600, 1000, 1500, 2000]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))

    def frame(k):
        n = counts[k]
        V_mc = estimate_values_mc(sessions[:n], env.n_states)
        diff = np.nanmax(np.abs(V_mc - V_exact))
        axes[0].clear(); axes[1].clear()
        plot_values(V_mc, env, ax=axes[0], title=f"Монте-Карло: {n} эпизодов")
        plot_values(V_exact, env, ax=axes[1], title="решение уравнения")
        axes[0].set_xlabel(f"расхождение {diff:.2f}", fontsize=9, color=C_ACCENT, labelpad=6)

    _save(FuncAnimation(fig, frame, frames=len(counts), interval=900), "eval_vs_mc", fps=1.1)
    plt.close(fig)


def improve_loop():
    """Оценили — улучшили, и так по кругу: стрелки поворачиваются, ценность растёт и не падает нигде."""
    env, P, R = _maze()

    def evaluate(policy, n_iter=400):
        Q = np.zeros_like(R)
        for _ in range(n_iter):
            Q = R + GAMMA * (P @ (policy * Q).sum(axis=1))
        return Q, (policy * Q).sum(axis=1)

    policy = uniform_policy(env)
    steps = []
    for _ in range(5):
        Q_pi, V_pi = evaluate(policy)
        steps.append((policy, V_pi))
        nxt = greedy_policy(Q_pi)
        if np.array_equal(nxt, policy):
            break
        policy = nxt

    fig, ax = plt.subplots(figsize=(4.4, 3.2))

    def frame(k):
        policy, V = steps[k]
        ax.clear()
        step_word = "шаг" if k == 1 else "шага" if k in (2, 3, 4) else "шагов"
        head = "старт: случайная стратегия" if k == 0 else f"после {k} {step_word} улучшения"
        draw_policy(policy, env, ax=ax, values=V, title=f"{head}\nценность старта {V[env.start]:+.2f}")

    _save(FuncAnimation(fig, frame, frames=len(steps), interval=1300), "improve_loop", fps=0.8)
    plt.close(fig)


def wind_sweep():
    """Чем сильнее ветер, тем дальше оптимальная стратегия уводит агента от ямы."""
    noises = np.round(np.arange(0.0, 0.42, 0.04), 2)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))

    def frame(k):
        env, P, R = _maze(noise=float(noises[k]))
        V = solve_q_star(P, R).max(axis=1)
        ax.clear()
        draw_policy(greedy_policy(solve_q_star(P, R)), env, ax=ax, values=V,
                    title=f"ветер {noises[k]:.2f} — сносит вбок с такой вероятностью\n"
                          f"ценность старта {V[env.start]:+.2f}")

    _save(FuncAnimation(fig, frame, frames=len(noises), interval=1100), "wind_sweep", fps=0.9)
    plt.close(fig)


ALL.update({"vi_wave": vi_wave, "eval_vs_mc": eval_vs_mc,
            "improve_loop": improve_loop, "wind_sweep": wind_sweep})


# --------------------------------------------------------------------------- лекция 4: обрыв
sys.path.insert(0, str(ROOT / "03-value-based" / "lecture"))
from td_plots import draw_cliff, greedy_path, CLIFF_COLS, CLIFF_GOAL, CLIFF_START  # noqa: E402

C_REWARD = "#DD8452"


def _cliff_intended(s, a):
    """Куда ведёт действие a из клетки s (без правила обрыва) — чтобы показать клетку падения."""
    r, c = divmod(s, CLIFF_COLS)
    dr, dc = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}[a]   # up, right, down, left
    return (min(max(r + dr, 0), 3)) * CLIFF_COLS + min(max(c + dc, 0), CLIFF_COLS - 1)


def cliff_fall():
    """Случайная стратегия на обрыве: каждый шаг −1, срыв — это −100 и возврат на старт, эпизод продолжается."""
    env = gym.make("CliffWalking-v1")
    rng = np.random.default_rng(0)                     # в этом эпизоде срывы на шагах 4, 5 и 21
    s, _ = env.reset(seed=0)
    log = [(s, None, 0.0)]                             # (где агент, клетка срыва или None, набрано всего)
    total = 0.0
    for _ in range(26):
        a = int(rng.integers(4))
        s_next, r, *_ = env.step(a)
        total += r
        log.append((s_next, _cliff_intended(s, a) if r == -100 else None, total))
        s = s_next

    fig, ax = plt.subplots(figsize=(8, 3.4))

    def frame(k):
        ax.clear()
        draw_cliff(ax=ax)
        trail = [c for c, _, _ in log[max(0, k - 5):k + 1]]
        pts = np.array([divmod(c, CLIFF_COLS) for c in trail], float) + 0.5
        ax.plot(pts[:, 1], pts[:, 0], "-", lw=2, color=C_AGENT, alpha=0.35)
        cell, fell, total = log[k]
        r, c = divmod(cell, CLIFF_COLS)
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.3, color=C_AGENT, zorder=5))
        if fell is not None:
            fr, fc = divmod(fell, CLIFF_COLS)
            ax.plot([fc + 0.5], [fr + 0.5], "x", ms=16, mew=4, color=C_ACCENT, zorder=6)
            ax.set_title(f"шаг {k}: сорвался! −100 и обратно на старт      набрано: {total:+.0f}",
                         fontsize=12, color=C_ACCENT)
        else:
            ax.set_title(f"случайные действия, шаг {k}: каждый шаг −1      набрано: {total:+.0f}",
                         fontsize=12)

    _save(FuncAnimation(fig, frame, frames=len(log), interval=600), "cliff_fall", fps=1.7)
    plt.close(fig)


def _td_cliff(kind, checkpoints, seed=2, n_episodes=500, alpha=0.5, eps=0.1):
    """Q-learning или SARSA на обрыве, как td_control в лекции; копии Q на контрольных эпизодах."""
    env = gym.make("CliffWalking-v1")
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))

    def eps_greedy(s):
        if rng.random() < eps:
            return int(rng.integers(Q.shape[1]))
        return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))

    snaps = {}
    for episode in range(1, n_episodes + 1):
        s, _ = env.reset(seed=int(rng.integers(1_000_000)))
        a = eps_greedy(s)
        for _ in range(500):
            s_next, r, terminated, truncated, _ = env.step(a)
            a_next = eps_greedy(s_next)
            future = Q[s_next].max() if kind == "q-learning" else Q[s_next, a_next]
            Q[s, a] += alpha * (r + (0.0 if terminated else future) - Q[s, a])
            s, a = s_next, a_next
            if terminated or truncated:
                break
        if episode in checkpoints:
            snaps[episode] = Q.copy()
    return snaps


def cliff_learn():
    """Как меняются жадные пути по ходу обучения: Q-learning прижимается к краю, SARSA уходит наверх."""
    checkpoints = [1, 3, 5, 10, 20, 35, 60, 100, 160, 250, 375, 500]
    snaps = {"Q-learning": _td_cliff("q-learning", checkpoints),
             "SARSA": _td_cliff("sarsa", checkpoints)}
    colors = {"Q-learning": C_AGENT, "SARSA": C_REWARD}

    fig, ax = plt.subplots(figsize=(8, 3.6))

    def frame(k):
        ep = checkpoints[k]
        ax.clear()
        draw_cliff(ax=ax)
        for i, (name, ss) in enumerate(snaps.items()):
            path = greedy_path(ss[ep])
            done = path[-1] == CLIFF_GOAL
            pts = np.array([divmod(c, CLIFF_COLS) for c in path], float) + 0.5
            shift = (i - 0.5) * 0.14
            label = f"{name}: {len(path) - 1} шагов" if done else f"{name}: до G пока не доходит"
            ax.plot(pts[:, 1] + shift, pts[:, 0] + shift, "-o" if done else "--o", ms=3.5, lw=2.6,
                    color=colors[name], label=label, alpha=1.0 if done else 0.75)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=10)
        ax.set_title(f"жадный путь после {ep} эпизодов обучения (ε = 0.1)", fontsize=12)

    _save(FuncAnimation(fig, frame, frames=len(checkpoints), interval=900), "cliff_learn", fps=1.1)
    plt.close(fig)


ALL.update({"cliff_fall": cliff_fall, "cliff_learn": cliff_learn})


# --------------------------------------------------------------------------- семинар 4: такси
sys.path.insert(0, str(ROOT / "04-sarsa" / "seminar"))
from taxi_plots import make_taxi, draw_taxi, play_episode  # noqa: E402


def _taxi_frames(name, states, rewards, head, fps=1.6):
    """Общий покадровый прогон эпизода такси: карта + счёт в заголовке."""
    env = make_taxi()
    fig, ax = plt.subplots(figsize=(5.2, 5.4))

    def frame(k):
        ax.clear()
        draw_taxi(env, states[k], ax=ax)
        total = sum(rewards[:k])
        note = f"   награда шага {rewards[k - 1]:+d}" if k else ""
        ax.set_title(f"{head}\nшаг {k}: набрано {total:+d}{note}", fontsize=11)

    _save(FuncAnimation(fig, frame, frames=len(states), interval=600), name, fps=fps)
    plt.close(fig)


def taxi_random():
    """Случайный таксист: −1 за каждый шаг и −10 за посадку/высадку не там."""
    env = make_taxi()
    states, actions, rewards = play_episode(env, None, seed=6, max_steps=22)
    _taxi_frames("taxi_random", states, rewards, "случайные действия: −1 за шаг, −10 за посадку не там")


def _q_taxi(seed=0, n_episodes=2000, alpha=0.3, eps=0.1):
    """Q-learning на такси — как train из семинара, только без записи returns."""
    env = make_taxi()
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))

    def eps_greedy(s):
        if rng.random() < eps:
            return int(rng.integers(Q.shape[1]))
        return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))

    for _ in range(n_episodes):
        s, _ = env.reset(seed=int(rng.integers(1_000_000)))
        a = eps_greedy(s)
        for t in range(200):
            s2, r, terminated, truncated, _ = env.step(a)
            a2 = eps_greedy(s2)
            Q[s, a] += alpha * (r + (0.0 if terminated else Q[s2].max()) - Q[s, a])
            s, a = s2, a2
            if terminated or truncated:
                break
    return Q


def taxi_trained():
    """Обученный таксист: подъехал — взял (машина зеленеет) — довёз до звезды (+20)."""
    env = make_taxi()
    Q = _q_taxi()
    states, actions, rewards = play_episode(env, Q, seed=0)
    _taxi_frames("taxi_trained", states, rewards,
                 "Q-learning, 2000 эпизодов: взял — довёз", fps=1.4)


ALL.update({"taxi_random": taxi_random, "taxi_trained": taxi_trained})



# --------------------------------------------------------------------------- лекция 5: REINFORCE в коридоре
sys.path.insert(0, str(ROOT / "05-policy-gradient" / "lecture"))
from pg_plots import Corridor, corridor_value, plot_value_curve, softmax  # noqa: E402


def _reinforce_corridor(theta=-3.0, alpha=0.001, n_episodes=1000, seed=0, max_steps=1000):
    """Тот же REINFORCE, что в разделе 5 лекции (play + grad_estimate); возвращает p перед каждым эпизодом."""
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(n_episodes):
        p = softmax([0.0, theta])[1]
        history.append(p)
        env = Corridor(); env.reset()
        actions, rewards = [], []
        for _ in range(max_steps):
            a = int(rng.random() < p)
            _, r, terminated, _, _ = env.step(a)
            actions.append(a); rewards.append(r)
            if terminated:
                break
        G = np.cumsum(np.array(rewards)[::-1])[::-1]
        theta += alpha * np.sum(G * (np.array(actions) - p))
    return np.array(history)


def reinforce_corridor():
    """Точка p ползёт по кривой ценности коридора от p = 0.05 к вершине p ≈ 0.59."""
    ps = _reinforce_corridor()
    checkpoints = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 200, 250, 300, 400, 600, 800, 999]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))

    def frame(i):
        ax.clear()
        k = checkpoints[i]
        plot_value_curve(ax=ax, trail=ps[:k + 1], marker=ps[k])
        ax.set_title(f"REINFORCE, эпизод {k}: p = {ps[k]:.2f}, ценность старта {corridor_value(ps[k]):.1f}"
                     .replace("-", "−"), fontsize=12)
        fig.tight_layout()

    _save(FuncAnimation(fig, frame, frames=len(checkpoints), interval=500), "reinforce_corridor", fps=2)
    plt.close(fig)


ALL.update({"reinforce_corridor": reinforce_corridor})


# --------------------------------------------------------------------------- лекция 5: CartPole, обученная сеть
sys.path.insert(0, str(ROOT / "05-policy-gradient" / "seminar"))
from cartpole_plots import draw_cartpole  # noqa: E402


def _train_cartpole_net(seed, n_episodes=300, lr=0.003, gamma=0.99):
    """REINFORCE с вычитанием среднего для сети 4 → 32 → 2 — тот же код и те же настройки, что в разделе 5 лекции."""
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    env = gym.make("CartPole-v1")
    b, n = 0.0, 0
    for episode in range(n_episodes):
        s, _ = env.reset(seed=seed * 10_000 + episode)
        states, actions, rewards = [], [], []
        while True:
            with torch.no_grad():
                p_right = torch.softmax(net(torch.as_tensor(s, dtype=torch.float32)), dim=-1)[1].item()
            a = int(rng.random() < p_right)
            s2, r, terminated, truncated, _ = env.step(a)
            states.append(s); actions.append(a); rewards.append(r); s = s2
            if terminated or truncated:
                break
        T = len(rewards)
        G, acc = np.zeros(T), 0.0
        for t in reversed(range(T)):
            acc = rewards[t] + gamma * acc; G[t] = acc
        logits = net(torch.as_tensor(np.array(states), dtype=torch.float32))
        log_probs = torch.log_softmax(logits, dim=-1)[torch.arange(T), torch.as_tensor(actions)]
        weights = torch.as_tensor(gamma ** np.arange(T) * (G - b), dtype=torch.float32)
        loss = -(weights * log_probs).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        for g in G:
            n += 1; b += (g - b) / n
    return net


def cartpole_trained(seed=3, episode_seed=0, every=5):
    """Обученная сеть держит шест: в каждом состоянии — действие с большей вероятностью; кадр на каждый every-й шаг."""
    import torch
    net = _train_cartpole_net(seed)
    env = gym.make("CartPole-v1")
    s, _ = env.reset(seed=episode_seed)
    states, actions = [s], []
    while True:
        with torch.no_grad():
            a = int(net(torch.as_tensor(s, dtype=torch.float32)).argmax())
        s, _, terminated, truncated, _ = env.step(a)
        states.append(s); actions.append(a)
        if terminated or truncated:
            break
    print(f"обученная сеть (seed {seed}): шест простоял {len(actions)} шагов")
    steps = list(range(0, len(actions), every))
    fig, ax = plt.subplots(figsize=(6.2, 2.9))

    def frame(i):
        ax.clear()
        k = steps[i]
        draw_cartpole(states[k], ax=ax, action=actions[k],
                      title=f"обученная сеть, шаг {k} из {len(actions)}")
        fig.tight_layout()

    _save(FuncAnimation(fig, frame, frames=len(steps), interval=100), "cartpole_trained", fps=12)
    plt.close(fig)


ALL.update({"cartpole_trained": cartpole_trained})


def chase_target(gamma=0.9, alpha=0.1, steps=12):
    """Пример «w и 2w» (лекция 7): оценка шагает к цели. С общим весом цель после каждого шага пересчитывается и уходит
    дальше; в таблице у состояния 2 своё число, и цель стоит на месте."""
    sys.path.insert(0, str(ROOT / "07-dqn-stability" / "lecture"))
    from dqn7_plots import plot_chase_frame
    history = {"общий вес": [(1.0, 2 * gamma * 1.0)], "таблица": [(1.0, gamma * 2.0)]}
    for _ in range(steps):
        value, goal = history["общий вес"][-1]
        value = value + alpha * (goal - value)                    # оценка v̂(1) = w шагнула к цели
        history["общий вес"].append((value, 2 * gamma * value))   # цель γ·v̂(2) = 2γw пересчитана тем же w
        value, goal = history["таблица"][-1]
        history["таблица"].append((value + alpha * (goal - value), goal))   # v̂(2) = 2 хранится отдельно
    frames = [(0, 1)] + [(k, phase) for k in range(1, steps + 1) for phase in (0, 1)] + [(steps, 1)] * 3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    def frame(i):
        k, phase = frames[i]
        plot_chase_frame(axes, history, phase, k)
        text = "начало: оценка 1, цель 1.8" if k == 0 else (
            f"шаг {k}: цель пересчитана" if phase else f"шаг {k}: оценка прошла десятую часть пути до цели")
        fig.suptitle(text, fontsize=14, y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.95))

    _save(FuncAnimation(fig, frame, frames=len(frames), interval=600), "chase_target", fps=1.7)
    plt.close(fig)
    print("после", steps, "шагов:", {name: tuple(round(v, 2) for v in pairs[-1]) for name, pairs in history.items()})


ALL.update({"chase_target": chase_target})


def _lander_trained(seed=0, episodes=600, double=False):
    """Обученная DQN (или Double DQN) для лунного модуля; обучение ~6 минут, поэтому результат кладётся во временный файл."""
    import pickle, tempfile, torch
    sys.path.insert(0, str(ROOT / "06-dqn" / "lecture")); sys.path.insert(0, str(ROOT / "07-dqn-stability" / "lecture"))
    from lander import make_lander_net, train_lander
    cache = Path(tempfile.gettempdir()) / f"rl_lander_seed{seed}_{episodes}{'_double' if double else ''}.pkl"
    if cache.exists():
        returns, weights = pickle.load(open(cache, "rb"))
        net = make_lander_net(seed); net.load_state_dict(weights)
        return returns, net
    torch.set_num_threads(1)
    returns, net = train_lander(seed, episodes=episodes, double=double,
                                log=lambda ep, step, avg: print(f"  эпизод {ep}, шагов {step}, среднее за 25: {avg:.0f}", flush=True))
    pickle.dump((returns, net.state_dict()), open(cache, "wb"))
    return returns, net


def lander(seed=0, episodes=600, episode_seed=9, every=5):
    """Лекция 7: DQN сажает лунный модуль. GIF «до обучения / после» и кадр с подписями (PNG)."""
    import torch
    returns, net = _lander_trained(seed, episodes)
    from lander import make_lander_net, play_lander, test_lander
    from dqn7_plots import draw_lander_scene
    totals = test_lander(net, episodes=20)                # 20 новых эпизодов без случайных действий
    print(f"обучение: первые 50 эпизодов {returns[:50].mean():.0f}, последние 50 — {returns[-50:].mean():.0f}")
    print(f"проверка на 20 новых эпизодах: среднее {np.mean(totals):.0f}, не меньше 200 — в {sum(t >= 200 for t in totals)} из 20")
    # картинки
    before, total_before = play_lander(make_lander_net(seed), seed=episode_seed)      # та же сеть до обучения
    after, total_after = play_lander(net, seed=episode_seed)
    print(f"эпизод для анимации: до обучения {len(before) - 1} шагов, сумма {total_before:.0f}; после — {len(after) - 1} шагов, сумма {total_after:.0f}")
    def height(frame):                                    # строка кадра, где сейчас корпус модуля (нет в кадре — inf)
        rows = np.nonzero((np.abs(np.asarray(frame).astype(int) - [128, 102, 230]).sum(axis=2) < 60))[0]
        return rows.mean() if len(rows) else np.inf
    scene = min(after, key=lambda frame: abs(height(frame) - 130))        # кадр, где модуль в верхней трети
    fig, ax = plt.subplots(figsize=(9, 6)); draw_lander_scene(scene, ax=ax); fig.tight_layout(pad=0.2)
    fig.savefig(ROOT / "assets" / "lander_scene.png", dpi=100); plt.close(fig)
    # анимация
    steps = list(range(0, max(len(before), len(after)), every)) + [max(len(before), len(after)) - 1] * 8
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.75))

    def frame(i):
        k = steps[i]
        for ax, frames, total, name in ((axes[0], before, total_before, "до обучения"),
                                        (axes[1], after, total_after, f"после {episodes} эпизодов обучения")):
            ax.clear(); ax.imshow(frames[min(k, len(frames) - 1)]); ax.axis("off")
            done = k >= len(frames) - 1
            ax.set_title(f"{name}: сумма наград {total:.0f}".replace("-", "−") if done else name, fontsize=13,
                         color=(C_ACCENT if total < 0 else C_ENV) if done else "k", weight="bold" if done else "normal")
        fig.tight_layout(pad=0.4)

    _save(FuncAnimation(fig, frame, frames=len(steps), interval=100), "lander", fps=9)
    plt.close(fig)


ALL.update({"lander": lander})


def lander_results(seeds=(0, 1, 2), episodes=600):
    """Лекция 7: результаты обучения DQN и Double DQN на лунном модуле — файл lander_results.npz рядом с lander.py.
    Ноутбук читает его, когда TRAIN_LANDER = False. Шесть обучений по ~6 минут; готовые берутся из временных файлов."""
    saved = {}
    for kind, double in (("dqn", False), ("double", True)):
        runs = [_lander_trained(seed, episodes, double) for seed in seeds]
        from lander import test_lander
        saved[f"{kind}_returns"] = np.array([returns for returns, _ in runs], dtype=np.float32)
        saved[f"{kind}_tests"] = np.array([test_lander(net, episodes=20) for _, net in runs], dtype=np.float32)
        tests = saved[f"{kind}_tests"]
        print(f"{kind:7s} последние 50 эпизодов обучения: {np.round(saved[f'{kind}_returns'][:, -50:].mean(axis=1))};"
              f" на 20 новых эпизодах: среднее {np.round(tests.mean(axis=1))}, не меньше 200 — {(tests >= 200).sum(axis=1)} из 20")
    path = ROOT / "07-dqn-stability" / "lecture" / "lander_results.npz"
    np.savez_compressed(path, **saved)
    print(f"saved {path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


ALL.update({"lander_results": lander_results})

# ------------------------------------------------------------------ лекция 8: актор и критик на лунном модуле

AC_KINDS = {"reinforce": "train_reinforce", "critic": "train_critic", "ac": "train_ac"}


def _lander_ac_trained(kind, seed):
    """Лекция 8: одно обучение на лунном модуле (kind — reinforce, critic или ac). Около 3 минут, результат — во временный файл.
    Возвращает (история «эпизоды × 2», сети: актор и, если есть, критик)."""
    import pickle, tempfile, torch
    sys.path.insert(0, str(ROOT / "08-actor-critic" / "lecture"))
    import ac_train
    from ac_core import make_net
    cache = Path(tempfile.gettempdir()) / f"rl_lander_ac_{kind}_{seed}.pkl"
    if cache.exists():
        history, weights = pickle.load(open(cache, "rb"))
        nets = [make_net(4, seed), make_net(1, seed + 1000)][:len(weights)]
        for net, w in zip(nets, weights):
            net.load_state_dict(w)
        return history, nets
    torch.set_num_threads(1)
    history, *nets = getattr(ac_train, AC_KINDS[kind])(seed)
    pickle.dump((history, [net.state_dict() for net in nets]), open(cache, "wb"))
    return history, nets


def _dqn_steps(seed, episodes=600):
    """Лекция 8, раздел 4: тот же train_lander лекции 7, но со счётчиком шагов в среде (обучение ~6 минут).
    Возвращает массив «эпизоды × 2»: (сколько шагов в среде сделано к концу эпизода, сумма наград эпизода)."""
    import pickle, tempfile, torch
    import gymnasium as gym
    sys.path.insert(0, str(ROOT / "06-dqn" / "lecture")); sys.path.insert(0, str(ROOT / "07-dqn-stability" / "lecture"))
    cache = Path(tempfile.gettempdir()) / f"rl_lander_dqn_steps_{seed}_{episodes}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    import lander
    torch.set_num_threads(1)
    steps = []

    class Counter(gym.Wrapper):                                  # считает шаги в среде, больше ничего не меняет
        def __init__(self, env):
            super().__init__(env); self.n = 0

        def step(self, action):
            self.n += 1
            out = self.env.step(action)
            if out[2] or out[3]:
                steps.append(self.n)
            return out

    make = lander.make_lander
    lander.make_lander = lambda render=False: Counter(make(render))
    try:
        returns, _ = lander.train_lander(seed, episodes=episodes)
    finally:
        lander.make_lander = make
    saved = np.load(ROOT / "07-dqn-stability" / "lecture" / "lander_results.npz")["dqn_returns"][seed]
    assert np.allclose(returns, saved, atol=1e-2), "награды разошлись с сохранёнными результатами лекции 7"
    history = np.stack([np.array(steps, dtype=np.float32), returns.astype(np.float32)], axis=1)
    pickle.dump(history, open(cache, "wb"))
    return history


def lander_ac_results(seeds=10, situation=(0, 1, 250), dqn_seeds=3, episode_run=1):
    """Лекция 8: результаты обучения на лунном модуле — файл lander_ac_results.npz рядом с ac_core.py.
    Ноутбук читает его, когда TRAIN_LANDER = False. 30 обучений по ~3 минуты; готовые берутся из временных файлов.
    situation = (запуск REINFORCE, эпизод, шаг) — ситуация для опыта «одна ситуация — четыре действия».
    dqn_seeds — сколько запусков DQN лекции 7 пересчитать со счётчиком шагов (для сравнения в разделе 4);
    episode_run — запуск REINFORCE, эпизодом которого напоминаем в разделе 1, что такое G_t."""
    sys.path.insert(0, str(ROOT / "08-actor-critic" / "lecture"))
    from ac_core import choose_action, make_lander, measure_actions, play, returns_to_go
    saved = {"seeds": np.array(seeds)}
    for kind in AC_KINDS:
        histories = [_lander_ac_trained(kind, seed)[0] for seed in range(seeds)]
        for seed, history in enumerate(histories):
            saved[f"{kind}_history_{seed}"] = np.asarray(history, dtype=np.float32)
        last = np.array([history[-100:, 1].mean() for history in histories])
        print(f"{kind:10s} последние 100 эпизодов: {np.round(last)}, среднее {last.mean():.0f}, не меньше 200 — в {(last >= 200).sum()} из {seeds}")
    for seed in range(dqn_seeds):                           # DQN лекции 7: те же запуски, со счётчиком шагов в среде
        saved[f"dqn_history_{seed}"] = _dqn_steps(seed)
    # одна ситуация — четыре действия
    run, episode, t = situation
    actor = _lander_ac_trained("reinforce", run)[1][0]
    env, rng = make_lander(), np.random.default_rng(0)
    G_all = []
    for k in range(100):                                    # b — средний G_t по шагам 100 эпизодов этой стратегии
        s, _ = env.reset(seed=50_000 + k)
        G_all.append(returns_to_go(play(actor, env, s, rng, n=1000)[2]))
    b = float(np.concatenate(G_all).mean())
    G, probs, value = measure_actions(actor, seed=episode, t=t, repeats=300)
    G, b, value = np.round(G), float(np.round(b)), float(np.round(value))   # средние по 300 повторам точнее целого не известны
    env, rng = make_lander(render=True), np.random.default_rng(episode)
    s, _ = env.reset(seed=episode)
    for _ in range(t):
        s, *_ = env.step(choose_action(actor, s, rng))
    saved.update(situation_G=G, situation_probs=probs, situation_b=np.array(b), situation_V=np.array(value),
                 situation_frame=np.asarray(env.render()), situation_state=np.asarray(s))
    print(f"ситуация: состояние {np.round(s, 2)}")
    print(f"ситуация: G по действиям {G}, b = {b:.0f}, V (300 эпизодов) = {value:.0f};"
          f" для проверки сумма π(a)·G(a) = {probs @ G:.1f} при вероятностях {np.round(probs, 2)}")
    # эпизод для напоминания, что такое G_t: настоящая посадка стратегией REINFORCE
    actor_ep = _lander_ac_trained("reinforce", episode_run)[1][0]      # запуск, где модуль научился садиться
    env, rng = make_lander(), np.random.default_rng(0)
    for episode_seed in range(60_000, 60_200):
        s, _ = env.reset(seed=episode_seed)
        rewards = play(actor_ep, env, s, rng, n=1000)[2]
        if 200 <= len(rewards) <= 400 and rewards.sum() >= 200:        # короткий эпизод, который кончился посадкой
            break
    saved.update(episode_rewards=rewards.astype(np.float32), episode_seed=np.array(episode_seed))
    print(f"эпизод для картинки G_t: сид {episode_seed}, {len(rewards)} шагов, сумма наград {rewards.sum():.0f}")
    path = ROOT / "08-actor-critic" / "lecture" / "lander_ac_results.npz"
    np.savez_compressed(path, **saved)
    print(f"saved {path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


def lander_ac(left=("reinforce", 0), right=("ac", 0), episode_seed=100_000, every=8, limit=280):
    """Лекция 8: один и тот же старт, две обученные стратегии-сети — REINFORCE с числом b и актор-критик. GIF.
    Показаны первые limit шагов: эпизод, в котором модуль не выключает двигатели, длится все 1000 шагов."""
    sys.path.insert(0, str(ROOT / "08-actor-critic" / "lecture"))
    from ac_core import play_frames
    names = {"reinforce": "REINFORCE", "critic": "с критиком", "ac": "актор-критик"}
    shown = []
    for kind, seed in (left, right):
        frames, total, timeout = play_frames(_lander_ac_trained(kind, seed)[1][0], seed=episode_seed)
        shown.append((names[kind], frames, total, timeout))
        print(f"{kind} (запуск {seed}): {len(frames) - 1} шагов, сумма наград {total:.0f}, время вышло: {timeout}")
    longest = min(limit, max(len(frames) for _, frames, _, _ in shown))
    steps = list(range(0, longest, every)) + [longest - 1] * 8
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.75))

    def frame(i):
        k = steps[i]
        for ax, (name, frames, total, timeout) in zip(axes, shown):
            ax.clear(); ax.imshow(frames[min(k, len(frames) - 1)]); ax.axis("off")
            done = k >= len(frames) - 1
            if done:
                title, colour = f"{name}: сумма наград " + f"{total:.0f}".replace("-", "−"), C_ENV if total >= 200 else C_ACCENT
            elif k == longest - 1 and timeout:
                title, colour = f"{name}: двигатели работают до шага 1000, сумма " + f"{total:.0f}".replace("-", "−"), C_ACCENT
            else:
                title, colour = f"{name}, шаг {k}", "k"
            ax.set_title(title, fontsize=12.5, color=colour, weight="normal" if colour == "k" else "bold")
        fig.tight_layout(pad=0.4)

    _save(FuncAnimation(fig, frame, frames=len(steps), interval=100), "lander_ac", fps=9)
    plt.close(fig)


ALL.update({"lander_ac": lander_ac, "lander_ac_results": lander_ac_results})

# ------------------------------------------------------------------ лекция 9: PPO

PPO_VARIANTS = {"plain1": dict(epochs=1, clip=False),          # один проход по куску, без ограничения
                "plain10": dict(epochs=10, clip=False),        # десять проходов, без ограничения
                "ppo": dict(epochs=10, clip=True)}             # десять проходов с клиппингом — это и есть PPO


def _ppo_trained(kind, seed):
    """Лекция 9: одно обучение на лунном модуле кодом лекции (ppo_train.py). Около 3 минут, результат — во временный файл."""
    import pickle, tempfile, torch
    sys.path.insert(0, str(ROOT / "09-ppo" / "lecture"))
    import ppo_train
    cache = Path(tempfile.gettempdir()) / f"rl_lander_ppo_{kind}_{seed}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    torch.set_num_threads(1)
    if kind == "cont":
        history, actor, critic, log_sigma = ppo_train.train_continuous(seed)
        saved = (history, actor.state_dict(), critic.state_dict(), log_sigma)
    else:
        history, actor, critic = ppo_train.train(seed, **PPO_VARIANTS[kind])
        saved = (history, actor.state_dict(), critic.state_dict())
    pickle.dump(saved, open(cache, "wb"))
    return saved


def lander_ppo_results(seeds=10):
    """Лекция 9: файл результатов lander_ppo_results.npz рядом с ppo_core.py — истории 40 обучений
    (три варианта на дискретном модуле и PPO на непрерывном) и веса сетей лекции 8 для опыта с ρ."""
    saved = {}
    # сначала — сети прошлой лекции: с них начинается опыт «несколько проходов по куску».
    # Если их нет в кэше, здесь они обучатся (около 3 минут) — до долгого цикла, а не после него.
    weights = _lander_ac_trained("ac", 0)[1]
    for name, tensor in weights[0].state_dict().items():
        saved[f"actor_{name}"] = tensor.numpy()
    for name, tensor in weights[1].state_dict().items():
        saved[f"critic_{name}"] = tensor.numpy()
    for kind in list(PPO_VARIANTS) + ["cont"]:
        histories = [_ppo_trained(kind, seed)[0] for seed in range(seeds)]
        for seed, history in enumerate(histories):
            saved[f"{kind}_history_{seed}"] = np.asarray(history, dtype=np.float32)
        last = np.array([history[-100:, 1].mean() for history in histories])
        print(f"{kind:8s} последние 100 эпизодов: среднее {last.mean():.0f}, по запускам {np.round(np.sort(last))},"
              f" не меньше 200 — в {(last >= 200).sum()} из {seeds}")
    path = ROOT / "09-ppo" / "lecture" / "lander_ppo_results.npz"
    np.savez_compressed(path, **saved)
    print(f"saved {path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


def lander_ppo(seed=0, episode_seed=100_000, every=8):
    """Лекция 9: посадка непрерывного модуля стратегией PPO (действие — два числа). GIF."""
    import torch
    sys.path.insert(0, str(ROOT / "09-ppo" / "lecture"))
    from ppo_core import make_net, play_frames
    history, actor_state, critic_state, log_sigma = _ppo_trained("cont", seed)
    actor = make_net(2, seed); actor.load_state_dict(actor_state)
    frames, total, timeout = play_frames(actor, seed=episode_seed, log_sigma=log_sigma)
    print(f"непрерывный модуль (запуск {seed}): {len(frames) - 1} шагов, сумма наград {total:.0f}, время вышло: {timeout}")
    steps = list(range(0, len(frames), every)) + [len(frames) - 1] * 10      # эпизод целиком, финальный кадр держится
    fig, ax = plt.subplots(figsize=(5.4, 3.9))

    def frame(i):
        k = steps[i]
        ax.clear(); ax.imshow(frames[min(k, len(frames) - 1)]); ax.axis("off")
        done = k >= len(frames) - 1
        title = (f"PPO, непрерывные действия: сумма наград " + f"{total:.0f}".replace("-", "−") if done
                 else f"PPO, непрерывные действия, шаг {k}")
        ax.set_title(title, fontsize=12.5, color=(C_ENV if total >= 200 else C_ACCENT) if done else "k",
                     weight="bold" if done else "normal")
        fig.tight_layout(pad=0.4)

    _save(FuncAnimation(fig, frame, frames=len(steps), interval=100), "lander_ppo", fps=9)
    plt.close(fig)


def lander_ppo_variants(seed=0, episode_seed=100_000, every=8, limit=440):
    """Лекция 9: один и тот же старт, три обученные стратегии — один проход, 10 проходов без клиппинга и PPO.
    У всех трёх запуск seed (не подобран). Действия — самые вероятные. Показаны первые limit шагов: столько нужно PPO,
    чтобы сесть; модуль, который не садится, летает с работающими двигателями все 1000 шагов — так и сказано в заголовке."""
    sys.path.insert(0, str(ROOT / "09-ppo" / "lecture"))
    from ppo_core import make_net, play_frames
    names = {"plain1": "один проход", "plain10": "10 проходов без клиппинга", "ppo": "PPO: 10 проходов с клиппингом"}
    shown = []
    for kind in ("plain1", "plain10", "ppo"):
        actor = make_net(4, seed); actor.load_state_dict(_ppo_trained(kind, seed)[1])
        frames, total, timeout = play_frames(actor, seed=episode_seed)
        shown.append((names[kind], frames, total, timeout))
        print(f"{kind} (запуск {seed}): {len(frames) - 1} шагов, сумма наград {total:.0f}, время вышло: {timeout}")
    longest = min(limit, max(len(frames) for _, frames, _, _ in shown))
    steps = list(range(0, longest, every)) + [longest - 1] * 12
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.85, wspace=0.03)   # кадры с равным масштабом:
                                                                                         # tight_layout здесь «прыгает»

    def frame(i):
        k = steps[i]
        for ax, (name, frames, total, timeout) in zip(axes, shown):
            ax.clear(); ax.imshow(frames[min(k, len(frames) - 1)]); ax.axis("off")
            score = f"{total:.0f}".replace("-", "−")
            if k >= len(frames) - 1:
                title, colour = f"{name}\nсел, сумма наград {score}", C_ENV if total >= 200 else C_ACCENT
            elif k == longest - 1 and timeout:
                title, colour = f"{name}\nвремя вышло (1000 шагов), сумма {score}", C_ACCENT
            else:
                title, colour = f"{name}\nшаг {k}", "k"
            ax.set_title(title, fontsize=12.5, color=colour, weight="normal" if colour == "k" else "bold")

    _save(FuncAnimation(fig, frame, frames=len(steps), interval=100), "lander_ppo_variants", fps=9)
    plt.close(fig)


ALL.update({"lander_ppo_results": lander_ppo_results, "lander_ppo": lander_ppo, "lander_ppo_variants": lander_ppo_variants})


def _a2c_trained(seed, copies=8, n=128):
    """Лекция 9, раздел 2: одно обучение A2C на лунном модуле кодом лекции (ppo_train.train_a2c).
    Около 3 минут, результат — во временный файл. Возвращает (история, веса актора, веса критика)."""
    import pickle, tempfile, torch
    sys.path.insert(0, str(ROOT / "09-ppo" / "lecture"))
    import ppo_train
    cache = Path(tempfile.gettempdir()) / f"rl_lander_a2c_{copies}x{n}_{seed}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    torch.set_num_threads(1)
    history, actor, critic = ppo_train.train_a2c(seed, copies=copies, n=n)
    saved = (history, actor.state_dict(), critic.state_dict())
    pickle.dump(saved, open(cache, "wb"))
    return saved


def lander_a2c_results(seeds=10):
    """Лекция 9, раздел 2: файл lander_a2c_results.npz рядом с ppo_core.py — истории 10 обучений A2C (8 копий среды,
    куски по 128 шагов), для сравнения истории актора-критика лекции 8 (одна копия) из lander_ac_results.npz и проверка:
    A2C с одной копией (copies=1, n=128, запуск 0) — история должна совпасть с актором-критиком лекции 8 до числа."""
    saved = {}
    ac = np.load(ROOT / "08-actor-critic" / "lecture" / "lander_ac_results.npz")
    for name in ac.files:
        if name.startswith("ac_history_"):
            saved[name] = ac[name]
    histories = [_a2c_trained(seed)[0] for seed in range(seeds)]
    for seed, history in enumerate(histories):
        saved[f"a2c_history_{seed}"] = np.asarray(history, dtype=np.float32)
    saved["a2c_check_history_0"] = np.asarray(_a2c_trained(0, copies=1, n=128)[0], dtype=np.float32)
    assert np.array_equal(saved["a2c_check_history_0"], saved["ac_history_0"]), "A2C с одной копией разошёлся с лекцией 8"
    for kind in ("ac", "a2c"):
        last = np.array([saved[f"{kind}_history_{seed}"][-100:, 1].mean() for seed in range(seeds)])
        print(f"{kind:4s} последние 100 эпизодов: среднее {last.mean():.0f}, по запускам {np.round(np.sort(last))},"
              f" не меньше 200 — в {(last >= 200).sum()} из {seeds}")
    path = ROOT / "09-ppo" / "lecture" / "lander_a2c_results.npz"
    np.savez_compressed(path, **saved)
    print(f"saved {path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


ALL.update({"lander_a2c_results": lander_a2c_results})

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        if n not in ALL:
            raise SystemExit(f"неизвестная анимация: {n}. Доступны: {', '.join(ALL)}")
        ALL[n]()
