"""Lets drops fall over the sculpted rock. Each dot of water remembers how long its drop has been falling: that time is the
order the colours run in, so the painted water speeds up, splits and lands the way the drops did. Run: python water.py"""
import pathlib

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from place import CAM, F, H, W, path, project

here = pathlib.Path(__file__).parent
G, S = np.load(here / 'place.npz'), np.load(here / 'form.npz')
tree, ht = cKDTree(G['tops'][:, :2]), G['tops'][:, 2]
depth = np.where(S['M'] >= 0, S['P'][..., 1] - CAM[1], 1e9)
kind = np.zeros((H, W), np.uint8)                           # 1 falling, 2 lying on a step, 3 falling from a step
when, tone, near = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), np.full((H, W), 1e9, np.float32)
pos = np.zeros((H, W, 3), np.float32)
hits = []
r = np.random.default_rng(4)


def ground(x, y):
    q, i = tree.query([x, y])
    return ht[i] if q < 1.3 else -9.


def drop(x, y, z, t, k, b, slack=.5):
    u, v, d = project((x, y, z))
    u, v = int(u), int(v)
    if 0 <= u < W and 0 <= v < H and d < depth[v, u] + slack and d < near[v, u] + .25:
        kind[v, u], when[v, u], tone[v, u], near[v, u], pos[v, u] = k, t, b, d, (x, y, z)


# the strands: some of the sheet is thick, some thin, and neighbours are a little out of step
n = 1500
strand = gaussian_filter1d(r.normal(0, 1, n), 14); strand /= np.abs(strand).max()
fine = gaussian_filter1d(r.normal(0, 1, n), 3); fine /= np.abs(fine).max()
late = gaussian_filter1d(r.normal(0, 1, n), 5); late = late / late.std() * .16
x0s = np.linspace(-3.0, 5.0, n)
spray = gaussian_filter1d(r.normal(0, 1, n), 9); spray = spray / spray.std() * .42
for i in r.permutation(n):
    x, y, z, t = x0s[i], 29.0 + .10 * fine[i], 14.15 + .12 * np.sin(x0s[i] * 1.9), 0.
    e = min(i, n - 1 - i) / n
    b = .62 * strand[i] + .38 * fine[i] + (.1 if e > .04 else -.3)
    if e < .05 and fine[i] < .15 or abs(x + .9) < .36 + .10 * fine[i]: continue         # ragged edges, and one column standing in the lip
    gap = x + .9
    vx, vy, vz = .10 * fine[i] - .42 * np.sign(gap) * np.exp(-abs(gap) / .9) + .05 * (x - 1), -1.25 - .5 * strand[i], 0.
    rest, bounces, lain = False, 0, 0
    for _ in range(900):
        dt = .006 if not rest else .02
        g = ground(x, y)
        if not rest:
            vz -= 9.8 * dt; z += vz * dt
            if z <= max(g, 0):
                if g <= 0.05:
                    hits.append((x, y, t + late[i], b)); break
                z = g + .04; rest = True; bounces += 1
                a = np.arctan2(x - 2.0, 1.2) * 1.0 + spray[i] + r.normal(0, .07)    # it spreads away from the rock it struck
                vx, vy = 1.5 * np.sin(a), -1.1 * np.cos(a) - .4; b = b * .5 + .55
        else:
            lain += 1
            if lain > 45: break
            if g < z - .35: rest = False; lain = 0; vz = -.2; vx *= .55; vy *= .8
            elif g > z + .3: vx = -vx * .8; vy = -abs(vy)
        x += vx * dt; y += vy * dt; t += dt
        if bounces > 6 or not -6.5 < x < 6.6: break
        drop(x, y, z, t + late[i], 1, b)

# out of the pool and down the steps
m = 1700
strand = gaussian_filter1d(r.normal(0, 1, m), 16); strand /= np.abs(strand).max()
late = gaussian_filter1d(r.normal(0, 1, m), 18); late = late / late.std() * .20
for i in r.permutation(m):
    s = (i / m - .5) * 2
    x, y, z, t = path(10.6) + 1.5 * s, 11.3, .02, 0.
    fall, vz = False, 0.
    sp, wob = 1.45 + .18 * strand[i], 2 * strand[i]
    off = s * 1.75 * r.uniform(.8, 1.1)
    if strand[i] < -.12 + .10 * r.normal() and abs(s) > .12: continue                      # it comes down in separate strands
    stuck = 0
    for _ in range(1500):
        dt = .014
        g = ground(x, y) if y < 10.9 else .0
        if fall:
            vz -= 9.8 * dt * .55; z += vz * dt
            if z <= g: z = g; fall = False
            vy, vx = -.55 * sp, 0.
        else:
            if g < z - .16: fall = True; vz = -.15
            elif g > z + .22: z = z; stuck += 1
            else: z = g
            vy = -sp; vx = (path(y - .6) + off * (1 + .05 * (10 - y)) - x) * 1.1 + .35 * np.sin(y * 2.1 + wob)
            if g > z + .22: vy *= .25; vx = np.sign(path(y) - x) * 1.4
        if stuck > 60: break
        x += vx * dt; y += vy * dt; t += dt
        if y < -7: break
        drop(x, y, z + .05, t + late[i], 3 if fall else 2, strand[i], .7)

for _ in range(2):                                          # single holes inside the water close up
    hole = (kind == 0)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        pass
    nb = sum((np.roll(kind, s, a) > 0).astype(int) for s, a in ((1, 1), (-1, 1), (1, 0), (-1, 0)))
    fill = hole & (nb >= 3)
    for s, a in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        src = np.roll(kind, s, a); go = fill & (src > 0) & (kind == 0)
        for A in (when, tone, near): A[go] = np.roll(A, s, a)[go]
        pos[go] = np.roll(pos, s, 0 if a == 0 else 1)[go]; kind[go] = src[go]
np.savez_compressed(here / 'water.npz', kind=kind, when=when, tone=tone, pos=pos, hits=np.array(hits))
print('falling', int((kind == 1).sum()), 'on steps', int((kind == 2).sum()), int((kind == 3).sum()), 'reached the pool', len(hits))
