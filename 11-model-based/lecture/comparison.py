"""Сравнение политик на одних стартах. Для перезапуска передайте recompute=True."""
import json
from time import perf_counter
import numpy as np
import gymnasium as gym
import torch
from torch import nn


def compare(directory, plan, exact, learned, horizons, recompute=False):
    methods = ["Random", "TD3", "Shooting", "CEM", "CEM + сеть"]
    if not recompute:
        rows = json.loads((directory / "results.json").read_text())
        return {(m,h,w): runs for m,h,w,runs in rows}, methods

    actor = nn.Sequential(nn.Linear(3,64), nn.ReLU(), nn.Linear(64,64),
                          nn.ReLU(), nn.Linear(64,1))
    with np.load(directory/"actor.npz") as weights:
        actor.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})

    def decide(s, method, rng, horizon):
        if method == "TD3":
            with torch.no_grad():
                return 2*actor(torch.from_numpy(s)).tanh().item()
        if method == "Random":
            return rng.uniform(-2, 2)
        model = learned if method == "CEM + сеть" else exact
        rounds = 1 if method == "Shooting" else 4
        best, _, _ = plan(s, model, rng, horizon, rounds)
        return best[0]

    def episode(method, seed, mass=1., horizon=25):
        env = gym.make("Pendulum-v1")
        env.unwrapped.m = mass
        s, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        angles = [float(np.arctan2(s[1],s[0]))]
        total, seconds = 0., 0.
        for _ in range(200):
            start = perf_counter()
            u = decide(s, method, rng, horizon)
            seconds += perf_counter() - start
            s, r, terminated, truncated, _ = env.step([u])
            total += r
            angles.append(float(np.arctan2(s[1],s[0])))
            if terminated or truncated:
                break
        env.close()
        return dict(score=float(total), ms=1000*seconds/200, angles=angles)


    jobs = [(m,25,w) for w in (1,2) for m in methods]
    jobs += [(methods[-1],h,1) for h in horizons if h != 25]
    results = {}
    for m,h,w in jobs:
        results[m,h,w] = [episode(m,i,w,h) for i in range(10000,10010)]
    return results, methods
