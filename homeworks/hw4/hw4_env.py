"""Векторная среда. В каждой строке своя карта. Длины в метрах."""
import numpy as np

# Команда = нормированное задание скорости и поворота.
ACTIONS = np.array([[1, 0], [1, -0.5], [1, 0.5], [0, -1], [0, 1],
                    [-1, -1], [-1, 1]], dtype=np.float32)
RAYS = np.arange(16) * np.pi / 8
LIMIT = 48
BOX = np.array([4., 3.])
TESTS = ('проход', 'на пути', 'плотно')

class Warehouse:
    def __init__(self, n, seed, layout='склад', progress=4.):
        self.n, self.layout, self.progress = n, layout, progress
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((n, 2))
        self.goal = self.pos.copy()
        self.angle, self.v, self.w = np.zeros((3, n))
        self.t = np.zeros(n, int)
        self.reset(np.ones(n, bool))

    def reset(self, mask):
        k = mask.sum()
        if not k:
            return
        rand = self.rng.uniform
        self.pos[mask] = np.c_[rand(-3.4, -2.7, k), rand(-1.7, 1.7, k)]
        self.goal[mask] = np.c_[rand(2.7, 3.4, k), rand(-1.7, 1.7, k)]
        self.angle[mask] = rand(-0.65, 0.65, k)
        self.v[mask] = self.w[mask] = self.t[mask] = 0
        # Каждый круг задаёт запретную область для центра робота.
        if self.layout == 'склад':
            circles = np.stack([rand(-0.9, .9, k), rand(-1.9, 1.9, k),
                                rand(.45, .85, k)], axis=1)[:, None, :]
        elif self.layout == 'на пути':
            mid = (self.pos[mask] + self.goal[mask]) / 2
            circles = np.c_[mid, np.full(k, .85)][:, None, :]
        else:
            fixed = {'проход': [(0, 1.75, 1.25), (0, -1.75, 1.25)],
                     'плотно': [(-1.35, .9, .7), (0, -.55, .7), (1.35, 1, .7)],
                     'карман': [(0, y, .43) for y in np.arange(-1.2, 1.3, .6)]
                     + [(x, y, .43) for y in (-1.2, 1.2) for x in (-.6, -1.2, -1.8)]}
            circles = np.broadcast_to(fixed[self.layout], (k, len(fixed[self.layout]), 3))
            if self.layout == 'карман':
                self.pos[mask], self.goal[mask], self.angle[mask] = (-1, 0), (3, 0), 0
        if not hasattr(self, 'circles'):
            self.circles = np.empty((self.n, circles.shape[1], 3))
        self.circles[mask] = circles

    def distance(self):
        return np.linalg.norm(self.goal - self.pos, axis=1)

    def observe(self):
        delta = self.goal - self.pos
        bearing = np.arctan2(delta[:, 1], delta[:, 0]) - self.angle
        a = self.angle[:, None] + RAYS
        rays = np.stack((np.cos(a), np.sin(a)), axis=2)
        wall = (BOX - np.sign(rays) * self.pos[:, None]) / np.maximum(abs(rays), 1e-10)
        offset = self.circles[:, :, :2] - self.pos[:, None]
        along = np.einsum('nrd,ncd->nrc', rays, offset)
        disc = along**2 - ((offset**2).sum(2) - self.circles[:, :, 2]**2)[:, None]
        hit = np.where((disc >= 0) & (along > 0), along - np.sqrt(disc.clip(0)), np.inf)
        scan = np.minimum(wall.min(2), hit.min(2)).clip(0, 4)
        return np.c_[self.distance()/8, np.cos(bearing), np.sin(bearing),
                     self.v/.25, self.w/.4, 1-self.t/LIMIT, scan/4].astype('f')

    def step(self, action):
        assert action.shape == (self.n, 2) and np.isfinite(action).all()
        assert np.max(abs(action)) <= 1.00001
        before = self.distance()
        self.v += np.clip(.125*(1+action[:, 0])-self.v, -.08, .08)
        self.w += np.clip(.4*action[:, 1]-self.w, -.2, .2)
        self.angle += self.w
        dp = self.v[:, None]*np.c_[np.cos(self.angle), np.sin(self.angle)]
        # Проверяем весь отрезок движения, включая касание препятствия.
        offset = self.circles[:, :, :2] - self.pos[:, None]
        fraction = ((offset*dp[:, None]).sum(2) / ((dp**2).sum(1, keepdims=True)+1e-14)).clip(0, 1)
        gap = np.linalg.norm(offset - fraction[:, :, None]*dp[:, None], axis=2)
        self.pos += dp
        self.t += 1
        crash = (gap <= self.circles[:, :, 2]).any(1) | (abs(self.pos) >= BOX).any(1)
        distance = self.distance()
        success = (distance <= .4) & ~crash
        done = success | crash | (self.t >= LIMIT)
        reward = self.progress*(before-distance) - .08 + 10*success - 10*crash
        return reward.astype('f'), done, success, crash

