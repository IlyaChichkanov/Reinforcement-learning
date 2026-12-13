"""Готовые циклы. Функции цели и потерь передаются из студенческого ноутбука."""

from collections import deque
from copy import deepcopy
import random
import numpy as np
import torch
from torch import nn
from hw4_env import ACTIONS, GAMMA, make_env, network, evaluate


def train_dqn(seed, target_fn, loss_fn, steps=16000):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samples = random.Random(seed)
    env = make_env(True)
    qnet = network(5)
    target_net = deepcopy(qnet)
    optimizer = torch.optim.Adam(qnet.parameters(), lr=1e-3)
    replay = deque(maxlen=50000)

    @torch.no_grad()
    def policy(state):
        return int(qnet(torch.as_tensor(state)).argmax())

    final = evaluate(policy, True)
    scores = [[0, final["return"]]]
    state, _ = env.reset(seed=seed)
    for step in range(1, steps + 1):
        epsilon = max(0.05, 1 - step / 8000)
        action = int(rng.integers(5)) if rng.random() < epsilon else policy(state)
        next_state, reward, done, truncated, _ = env.step(action)
        replay.append((state, action, reward, next_state, done))
        state = next_state
        if done or truncated:
            state, _ = env.reset()
        if step >= 500:
            cols = list(zip(*samples.sample(replay, 64)))
            states = torch.tensor(np.asarray(cols[0]), dtype=torch.float32)
            actions = torch.tensor(cols[1], dtype=torch.long)
            rewards = torch.tensor(cols[2], dtype=torch.float32)
            next_states = torch.tensor(np.asarray(cols[3]), dtype=torch.float32)
            terminal = torch.tensor(cols[4], dtype=torch.float32)
            target = target_fn(rewards, terminal, target_net(next_states), GAMMA)
            loss = loss_fn(qnet(states)[torch.arange(64), actions], target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for t, p in zip(target_net.parameters(), qnet.parameters()):
                    t.lerp_(p, 0.01)
        if step % 2000 == 0 or step == steps:
            final = evaluate(policy, True)
            scores.append([step, final["return"]])
    return {"method": "DQN", "seed": seed, "scores": scores, "final": final}


def train_ppo(seed, loss_fn, steps=16000):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(True)
    actor, critic = network(5), network(1)
    optimizer = torch.optim.Adam(
        [
            {"params": actor.parameters(), "lr": 3e-4},
            {"params": critic.parameters(), "lr": 1e-3},
        ]
    )

    @torch.no_grad()
    def policy(state):
        return int(actor(torch.as_tensor(state)).argmax())

    final = evaluate(policy, True)
    scores = [[0, final["return"]]]
    state, _ = env.reset(seed=seed)
    played = 0
    while played < steps:
        states, actions, rewards, old_logp = [], [], [], []
        count = min(256, steps - played, 2000 - played % 2000)
        for _ in range(count):
            with torch.no_grad():
                logp = actor(torch.as_tensor(state)).log_softmax(-1)
                probs = logp.exp().numpy().astype(float)
            action = int(rng.choice(5, p=probs / probs.sum()))
            next_state, reward, done, truncated, _ = env.step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            old_logp.append(float(logp[action]))
            state = next_state
            if done or truncated:
                break
        with torch.no_grad():
            future = 0.0 if done else critic(torch.as_tensor(state)).item()
            returns = np.empty(len(rewards), dtype=np.float32)
            for i in range(len(rewards) - 1, -1, -1):
                future = rewards[i] + GAMMA * future
                returns[i] = future
            states = torch.tensor(np.asarray(states))
            returns = torch.tensor(returns)
            advantage = returns - critic(states).squeeze(1)
        actions = torch.tensor(actions)
        old_logp = torch.tensor(old_logp)
        for _ in range(10):
            new_logp = actor(states).log_softmax(-1)[
                torch.arange(len(actions)), actions
            ]
            loss = (
                loss_fn(new_logp, old_logp, advantage)
                + (critic(states).squeeze(1) - returns).square().mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        played += len(rewards)
        if done or truncated:
            state, _ = env.reset()
        if played % 2000 == 0 or played == steps:
            final = evaluate(policy, True)
            scores.append([played, final["return"]])
    return {"method": "PPO", "seed": seed, "scores": scores, "final": final}


def train_td3(seed, target_fn, actor_loss_fn, steps=16000):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samples = random.Random(seed)
    env = make_env()
    actor = network(1)

    def critic_network():
        return nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    q1, q2 = critic_network(), critic_network()
    with torch.no_grad():
        actor[-1].weight.uniform_(-0.003, 0.003)
        actor[-1].bias.uniform_(-0.003, 0.003)
    actor_t, q1_t, q2_t = deepcopy(actor), deepcopy(q1), deepcopy(q2)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-4)
    critic_opt = torch.optim.Adam(
        list(q1.parameters()) + list(q2.parameters()), lr=1e-3
    )
    replay = deque(maxlen=50000)

    @torch.no_grad()
    def policy(state):
        return actor(torch.as_tensor(state)).tanh().numpy()

    final = evaluate(policy)
    scores = [[0, final["return"]]]
    state, _ = env.reset(seed=seed)
    for step in range(1, steps + 1):
        action = (
            rng.uniform(-1, 1, 1)
            if step <= 2000
            else np.clip(policy(state) + rng.normal(0, 0.15, 1), -1, 1)
        )
        action = action.astype(np.float32)
        next_state, reward, done, truncated, _ = env.step(action)
        replay.append((state, action, reward, next_state, done))
        state = next_state
        if done or truncated:
            state, _ = env.reset()
        if step > 2000:
            states, actions, rewards, next_states, terminal = [
                torch.as_tensor(np.asarray(c), dtype=torch.float32)
                for c in zip(*samples.sample(replay, 64))
            ]
            with torch.no_grad():
                noise = (0.2 * torch.randn_like(actions)).clamp(-0.5, 0.5)
                next_actions = (actor_t(next_states).tanh() + noise).clamp(-1, 1)
                inputs = torch.cat((next_states, next_actions), 1)
                target = target_fn(
                    rewards[:, None],
                    terminal[:, None],
                    q1_t(inputs),
                    q2_t(inputs),
                    GAMMA,
                )
            inputs = torch.cat((states, actions), 1)
            loss = (q1(inputs) - target).square().mean() + (
                q2(inputs) - target
            ).square().mean()
            critic_opt.zero_grad()
            loss.backward()
            critic_opt.step()
            if step % 2 == 0:
                q1.requires_grad_(False)
                loss = actor_loss_fn(actor, q1, states)
                actor_opt.zero_grad()
                loss.backward()
                actor_opt.step()
                q1.requires_grad_(True)
                with torch.no_grad():
                    for target_net, current in (
                        (actor_t, actor),
                        (q1_t, q1),
                        (q2_t, q2),
                    ):
                        for t, p in zip(target_net.parameters(), current.parameters()):
                            t.lerp_(p, 0.005)
        if step % 2000 == 0 or step == steps:
            final = evaluate(policy)
            scores.append([step, final["return"]])
    return {"method": "TD3", "seed": seed, "scores": scores, "final": final}
