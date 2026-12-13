"""Готовая среда тележки. make_env(discrete), network(outputs), evaluate(policy,discrete)."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from torch import nn

ACTIONS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
GAMMA = 0.98
STARTS = ((-1.2, 0.0), (1.2, 0.0), (-0.8, -0.3), (0.8, 0.3), (-0.4, 0.4), (0.4, -0.4))


class CartDock(gym.Env):
    def __init__(self, discrete=False):
        self.discrete = discrete
        self.observation_space = spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32)
        self.action_space = (
            spaces.Discrete(5)
            if discrete
            else spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        initial = (self.np_random.uniform(-1.5, 1.5), self.np_random.uniform(-0.4, 0.4))
        self.state = np.array(
            initial if options is None else options.get("state", initial),
            dtype=np.float32,
        )
        self.elapsed = 0
        return self.state.copy(), {}

    def step(self, action):
        u = (
            float(ACTIONS[int(action)])
            if self.discrete
            else float(np.asarray(action).reshape(-1)[0])
        )
        u = float(np.clip(u, -1, 1))
        x, v = map(float, self.state)
        v = 0.95 * v + 0.1 * u
        x = x + 0.1 * v
        self.state = np.array([x, v], dtype=np.float32)
        self.elapsed += 1
        return (
            self.state.copy(),
            -(x * x + 0.2 * v * v + 0.02 * u * u),
            False,
            self.elapsed >= 100,
            {},
        )


def make_env(discrete=False):
    return CartDock(discrete)


def network(outputs):
    return nn.Sequential(
        nn.Linear(2, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, outputs),
    )


@torch.no_grad()
def evaluate(policy, discrete=False):
    env = make_env(discrete)
    totals, errors, traces = [], [], []
    for initial in STARTS:
        state, _ = env.reset(seed=10000, options={"state": initial})
        states, forces, total = [state.tolist()], [], 0.0
        for _ in range(100):
            action = policy(state)
            state, reward, _, _, _ = env.step(action)
            states.append(state.tolist())
            forces.append(
                float(ACTIONS[int(action)])
                if discrete
                else float(np.asarray(action).reshape(-1)[0])
            )
            total += reward
        totals.append(total)
        errors.append(np.abs(state))
        traces.append({"states": states, "forces": forces})
    return {
        "return": float(np.mean(totals)),
        "position_error": float(np.mean(errors, axis=0)[0]),
        "speed": float(np.mean(errors, axis=0)[1]),
        "trace": traces[3],
    }
