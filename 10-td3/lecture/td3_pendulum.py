"""DDPG и TD3 на Pendulum-v1. Актор выдаёт момент в диапазоне [-2, 2].

train(method, seed, steps) возвращает оценки на общих тестовых стартах
и траекторию одного фиксированного старта для показа.
python td3_pendulum.py --workers 4 пересчитывает pendulum_results.json.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn


LIMIT = 2.0
BUDGET = 12_000
EVAL_EVERY = 2_000
WARMUP = 1_000
TEST_SEEDS = tuple(range(10_000, 10_005))
DEMO_SEED = 10_004
RESULTS = Path(__file__).with_name("pendulum_results.json")


def network(in_features):
    return nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def torque(actor, state):
    return LIMIT * actor(state).tanh()


def value(critic, state, action):
    return critic(torch.cat((state, action), dim=-1))


def to_tensors(transitions):
    # Один столбец содержит данные одного вида из всех переходов.
    columns = zip(*transitions)
    states, actions, rewards, next_states, terminated = [
        torch.as_tensor(np.asarray(column), dtype=torch.float32)
        for column in columns
    ]
    # Награды и флаги, как оценки Q, имеют форму N × 1.
    return states, actions, rewards[:, None], next_states, terminated[:, None]


def ddpg_target(actor_target, critic_target, next_states, rewards, terminated):
    with torch.no_grad():
        next_actions = torque(actor_target, next_states)
        future_q = value(critic_target, next_states, next_actions)
        return rewards + 0.99 * (1.0 - terminated) * future_q


def bellman_target(actor_target, critic1_target, critic2_target,
                   next_states, rewards, terminated):
    """Две ветки отличаются сглаживанием действия и минимумом оценок."""
    if critic2_target is None:
        return ddpg_target(actor_target, critic1_target, next_states, rewards, terminated)
    with torch.no_grad():
        next_actions = torque(actor_target, next_states)
        noise = (0.2 * LIMIT * torch.randn_like(next_actions)).clamp(
            -0.5 * LIMIT, 0.5 * LIMIT)
        next_actions = (next_actions + noise).clamp(-LIMIT, LIMIT)
        next_q = value(critic1_target, next_states, next_actions)
        other_q = value(critic2_target, next_states, next_actions)
        next_q = torch.minimum(next_q, other_q)
        return rewards + 0.99 * (1.0 - terminated) * next_q


def actor_loss(actor, critic1, states):
    actions = torque(actor, states)
    return -value(critic1, states, actions).mean()


def update_critic(critic1, optimizer, states, actions, target, critic2=None):
    loss = (value(critic1, states, actions) - target).square().mean()
    if critic2 is not None:
        loss += (value(critic2, states, actions) - target).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def update_actor(actor, critic1, optimizer, states):
    critic1.requires_grad_(False)
    loss = actor_loss(actor, critic1, states)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    critic1.requires_grad_(True)


def move_target(target, current):
    with torch.no_grad():
        for target_param, param in zip(target.parameters(), current.parameters()):
            target_param.lerp_(param, 0.005)


@torch.no_grad()
def evaluate(actor):
    env = gym.make("Pendulum-v1")
    returns = []
    demo = None
    for seed in TEST_SEEDS:
        state, _ = env.reset(seed=seed)
        angle = [float(np.arctan2(state[1], state[0]))]
        actions = []
        total = 0.0
        for _ in range(env.spec.max_episode_steps):
            action = torque(actor, torch.from_numpy(state)).numpy()
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            actions.append(float(action[0]))
            angle.append(float(np.arctan2(state[1], state[0])))
            if terminated or truncated:
                break
        returns.append(total)
        if seed == DEMO_SEED:
            demo = {"angle": angle, "torque": actions, "reward": total}
    env.close()
    return float(np.mean(returns)), demo


def training_action(actor, state, exploration, step):
    if step <= WARMUP:
        return exploration.uniform(-LIMIT, LIMIT, size=1).astype(np.float32)
    with torch.no_grad():
        action = torque(actor, torch.from_numpy(state)).numpy()
    action = np.clip(action + exploration.normal(0.0, 0.2), -LIMIT, LIMIT)
    return action.astype(np.float32)


def train_ddpg(seed, steps=BUDGET):
    if steps < 1:
        raise ValueError("steps должен быть положительным")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    exploration = np.random.default_rng(seed)
    samples = random.Random(seed)

    actor, critic = network(3), network(4)
    actor_target, critic_target = deepcopy(actor), deepcopy(critic)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    replay = deque(maxlen=50_000)
    env = gym.make("Pendulum-v1")
    state, _ = env.reset(seed=seed)
    score, _ = evaluate(actor)
    scores = [[0, score]]

    for step in range(1, steps + 1):
        # 1. Выполняем действие и сохраняем переход.
        action = training_action(actor, state, exploration, step)
        next_state, reward, terminated, truncated, _ = env.step(action)
        replay.append((state, action, reward, next_state, terminated))
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

        # 2. После заполнения буфера учимся на случайной пачке.
        if step > WARMUP:
            batch = samples.sample(replay, 64)
            states, actions, rewards, next_states, terminal_mask = to_tensors(batch)
            target = ddpg_target(actor_target, critic_target, next_states, rewards, terminal_mask)
            update_critic(critic, critic_opt, states, actions, target)
            update_actor(actor, critic, actor_opt, states)
            move_target(actor_target, actor)
            move_target(critic_target, critic)

        # 3. Периодически оцениваем политику в отдельных эпизодах.
        if step % EVAL_EVERY == 0 or step == steps:
            score, demo = evaluate(actor)
            scores.append([step, score])
    env.close()
    return {"method": "DDPG", "seed": seed, "scores": scores, "demo": demo}


def train(method, seed, steps=BUDGET):
    if method == "DDPG":
        return train_ddpg(seed, steps)
    if method != "TD3":
        raise ValueError("method должен быть DDPG или TD3")
    if steps < 1:
        raise ValueError("steps должен быть положительным")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    exploration = np.random.default_rng(seed)
    samples = random.Random(seed)
    env = gym.make("Pendulum-v1")

    actor, critic1 = network(3), network(4)
    critic2 = network(4)
    actor_target, critic1_target = deepcopy(actor), deepcopy(critic1)
    critic2_target = deepcopy(critic2)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critics = list(critic1.parameters()) + list(critic2.parameters())
    critic_opt = torch.optim.Adam(critics, lr=1e-3)
    replay = deque(maxlen=50_000)
    updates = 0
    score, _ = evaluate(actor)
    scores = [[0, score]]
    state, _ = env.reset(seed=seed)

    for step in range(1, steps + 1):
        action = training_action(actor, state, exploration, step)
        next_state, reward, terminated, truncated, _ = env.step(action)
        replay.append((state, action, reward, next_state, terminated))
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

        if step > WARMUP:
            transitions = samples.sample(replay, 64)
            states, actions, rewards, next_states, terminated = to_tensors(transitions)
            target = bellman_target(actor_target, critic1_target, critic2_target,
                                    next_states, rewards, terminated)
            update_critic(critic1, critic_opt, states, actions, target, critic2=critic2)

            updates += 1
            if updates % 2 == 0:
                update_actor(actor, critic1, actor_opt, states)
                move_target(actor_target, actor)
                move_target(critic1_target, critic1)
                move_target(critic2_target, critic2)

        if step % EVAL_EVERY == 0 or step == steps:
            score, demo = evaluate(actor)
            scores.append([step, score])
    env.close()
    return {"method": method, "seed": seed, "scores": scores, "demo": demo}


def train_runs(workers=1):
    """Сохранить одинаковое число запусков обоих методов."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(train, method, seed) for seed in range(10)
                for method in ("DDPG", "TD3")]
        runs = []
        for job in jobs:
            run = job.result()
            print(run["method"], run["seed"], round(run["scores"][-1][1]), flush=True)
            if run["seed"] != 0:
                del run["demo"]
            runs.append(run)
    RESULTS.write_text(json.dumps(runs, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    train_runs(parser.parse_args().workers)
