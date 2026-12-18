"""Общие функции для экспериментов с роботом."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from hw4_env import ACTIONS, Warehouse, LIMIT

N, STEPS = 32, 49152
GAMMA = .98

def net(n, m):
    return nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, m))

def setup(seed):
    torch.manual_seed(seed)
    return Warehouse(N, seed), np.random.default_rng(seed+50)

def optimizer(model, lr=.001):
    return torch.optim.Adam(model.parameters(), lr=lr)

def update(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()

@torch.no_grad()
def soft(target, model, tau=.01):
    for dst, src in zip(target.parameters(), model.parameters()):
        dst.lerp_(src, tau)

def policy(model, continuous=False):
    @torch.no_grad()
    def act(s):
        out = model(torch.from_numpy(s))
        if continuous:
            return out.tanh().numpy()
        return ACTIONS[out.argmax(1).numpy()]
    return act

class Replay:
    def __init__(self, rng):
        self.rng = rng
        self.size = 0

    def add(self, *batch):
        if not self.size:
            self.data = [np.empty((STEPS, *x.shape[1:]), x.dtype) for x in batch]
        for buf, x in zip(self.data, batch):
            buf[self.size:self.size+len(x)] = x
        self.size += len(batch[0])

    def sample(self):
        idx = self.rng.integers(self.size, size=128)
        return tuple(torch.from_numpy(x[idx]) for x in self.data)

def evaluate(act, layout='склад', seed=800, count=64, trace=False):
    env = Warehouse(count, seed, layout)
    active = np.ones(count, bool)
    metrics = np.zeros((count, 5))
    prev = np.zeros((count, 2))
    frames = []
    for t in range(LIMIT):
        s = env.observe()
        a = act(s)
        a[~active] = -1, 0
        if trace:
            frames.append((env.pos.copy(), env.angle.copy(), s[:, 6:]*4, active.copy()))
        r, done, ok, crash = env.step(a)
        if trace:
            frames[-1] += (env.pos.copy(),)
        metrics += active[:, None]*np.c_[ok, crash, np.ones(count), env.v,
                                         np.linalg.norm(a-prev, axis=1) if t else np.zeros(count)]
        active &= ~done
        prev = a
        if not active.any():
            break
    metrics[:, 4] /= np.maximum(1, metrics[:, 2]-1)
    if trace:
        return metrics, frames, env
    return metrics

def record(history, model, steps, continuous=False):
    if steps % (STEPS//6) == 0:
        results = evaluate(policy(model, continuous))
        history.append([steps, *results[:, :2].mean(0)])

def rollout(env, actor, value, horizon=16):
    rows = []
    with torch.no_grad():
        for _ in range(horizon):
            s = torch.from_numpy(env.observe())
            dist = Categorical(logits=actor(s))
            a = dist.sample()
            r, done, _, _ = env.step(ACTIONS[a.numpy()])
            rows.append((s, a, dist.log_prob(a), value(s).flatten(),
                         torch.from_numpy(r), torch.from_numpy(~done)))
            env.reset(done)
        s, a, old, v, r, live = map(torch.stack, zip(*rows))
        next_v = value(torch.from_numpy(env.observe())).flatten()
        adv = torch.zeros_like(v)
        tail = 0
        for t in reversed(range(horizon)):
            td = r[t] + GAMMA*live[t]*next_v - v[t]
            tail = td + GAMMA*.95*live[t]*tail
            adv[t], next_v = tail, v[t]
        targets = v + adv
        adv = (adv-adv.mean())/(adv.std()+1e-8)
    return s.flatten(0, 1), a.flatten(), old.flatten(), adv.flatten(), targets.flatten()

def train_ppo(seed, loss_fn, passes=10, clip=True):
    env, _ = setup(seed)
    actor, value = net(22, 7), net(22, 1)
    pa, pv = optimizer(actor, .003), optimizer(value, .005)
    hist, outside = [], []
    record(hist, actor, 0)
    for k in range(STEPS//(N*16)):
        s, a, old, adv, targets = rollout(env, actor, value)
        for _ in range(passes):
            new = Categorical(logits=actor(s)).log_prob(a)
            update(pa, loss_fn(new, old, adv, clip))
        # Число обновлений критика одинаково во всех трёх опытах.
        for _ in range(10):
            update(pv, (value(s).flatten()-targets).square().mean())
        with torch.no_grad():
            new = Categorical(logits=actor(s)).log_prob(a)
            outside.append(float(((new-old).exp().sub(1).abs() > .2).float().mean()))
        record(hist, actor, (k+1)*N*16)
    return policy(actor), hist, outside

def init_td3():
    models = net(22, 2), net(24, 1), net(24, 1)
    return models, deepcopy(models), [optimizer(m) for m in models]

def train_td3(seed, learn):
    env, rng = setup(seed)
    memory = Replay(rng)
    models, targets, opts = init_td3()
    act = policy(models[0], True)
    hist = []
    record(hist, models[0], 0, True)
    for k in range(STEPS//N):
        s = env.observe()
        if k < 32:
            a = rng.uniform(-1, 1, (N, 2))
        else:
            a = (act(s)+rng.normal(0, .22, (N, 2))).clip(-1, 1)
        a = a.astype('f')
        r, done, _, _ = env.step(a)
        memory.add(s, a, r, env.observe(), done)
        env.reset(done)
        if k >= 32:
            learn(models, targets, opts, memory.sample(), k-31)
        record(hist, models[0], (k+1)*N, True)
    return act, hist


def check_td3(smooth_action, td3_step):
    action = torch.tensor([[.95, -.95], [0., 0.], [.2, -.2]])
    noise = torch.tensor([[1., -1.], [4., -4.], [-1., 1.]])
    expected = torch.tensor([[1., -1.], [.5, -.5], [0., 0.]])
    result = smooth_action(action, noise)
    assert result.shape == expected.shape and torch.allclose(result, expected), 'Проверьте масштаб шума и обе границы'
    torch.manual_seed(7)
    models, targets, opts = init_td3()
    for critic, bias in zip(targets[1:], [4.,2.]):
        with torch.no_grad():
            critic[-1].weight.zero_()
            critic[-1].bias.fill_(bias)
    batch = (torch.randn(2,22), torch.zeros(2,2), torch.tensor([1.,-2.]),
             torch.randn(2,22), torch.tensor([False,True]))
    def snapshot():
        return [torch.nn.utils.parameters_to_vector(m.parameters()).detach().clone()
                for m in (*models,*targets)]
    before = snapshot()
    for step in (1,2):
        y = td3_step(models, targets, opts, batch, step)
        assert y.shape == (2,) and not y.requires_grad
        assert torch.allclose(y, torch.tensor([1+2*GAMMA,-2.]))
        after = snapshot()
        changed = [not torch.equal(x,z) for x,z in zip(before, after)]
        assert changed == ([False,True,True,False,False,False] if step==1 else [True]*6), changed
        before = after
    print('Сглаживание, цель и задержка проверены')
