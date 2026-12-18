"""Пакетная оценка планов и поиск CEM для лекции 11."""
import numpy as np

def rollout(s, plans, model, goal=0.):
    n, horizon = plans.shape
    angle = np.full(n, float(np.arctan2(s[1], s[0])))
    speed = np.full(n, float(s[2]))
    total = np.zeros(n)
    angles = [angle]
    for u in plans.T:
        wrapped = (angle - goal + np.pi) % (2*np.pi) - np.pi
        total -= wrapped**2 + 0.1*speed**2 + 0.001*u**2
        speed = np.clip(speed + model(angle, speed, u), -8, 8)
        angle = angle + 0.05*speed
        angles.append(angle)
    return total, np.array(angles).T

def plan(s, model, rng, horizon=25, rounds=4, budget=256, goal=0.):
    assert budget % rounds == 0
    n = budget // rounds
    mean, std = np.zeros(horizon), np.full(horizon, 2.)
    best_score = -np.inf
    history = []
    for _ in range(rounds):
        plans = rng.normal(mean, std, (n, horizon)).clip(-2, 2)
        scores, angles = rollout(s, plans, model, goal)
        # Сортируем от худшего к лучшему и берём последнюю восьмую часть.
        elite = scores.argsort()[-max(2, n//8):]
        history.append((angles, elite))
        # Последний индекс в elite указывает на лучший план раунда.
        if scores[elite[-1]] > best_score:
            best_score = scores[elite[-1]]
            best = plans[elite[-1]]
        mean = plans[elite].mean(axis=0)
        std = plans[elite].std(axis=0).clip(min=0.15)
    return best, best_score, history


def trial(model, seed, replan=True, kick=0., goal=0., steps=25):
    """Старт сверху. Толчок сразу после первой команды, до измерения."""
    import gymnasium as gym
    env = gym.make('Pendulum-v1')
    env.reset(seed=seed)
    env.unwrapped.state = np.array([0., 0.])
    rng = np.random.default_rng(seed)
    angles = [0.]
    for t in range(steps):
        theta, omega = env.unwrapped.state
        s = np.array([np.cos(theta), np.sin(theta), omega])
        if replan or t == 0:
            actions, _, _ = plan(s, model, rng, goal=goal)
        u = actions[0] if replan else actions[t]
        env.step([u])
        if t == 0:
            env.unwrapped.state[1] += kick
        angles.append(env.unwrapped.state[0])
    env.close()
    return np.rad2deg(np.unwrap(angles))


def paired(model, change_goal=False):
    """Десять пар с одинаковыми случайными числами внутри пары."""
    goal = 15 if change_goal else 0
    variants = ([dict(goal=0., steps=60), dict(goal=np.deg2rad(15), steps=60)]
                if change_goal else [dict(replan=False, kick=.8), dict(kick=.8)])
    paths = np.array([[trial(model, seed, **kw) for seed in range(10)]
                      for kw in variants])
    error = abs((paths[:, :, 1:] - goal + 180) % 360 - 180)
    return paths, error.mean(axis=(1, 2))
