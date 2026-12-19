"""The arch as a sculpted place. Unlike the basalt of the other pictures this rock is worn and folded, so it is described by a
distance (how far is the nearest stone?) and each of the 640x400 dots looks for it along its own line of sight.
Metres; x right, y away from us, z up; the eye is at (0, 0, 3.2), the sea at z = 0. Run: python place.py -> form.npz (about a minute)"""
import pathlib
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

here = pathlib.Path(__file__).parent
W, H, F, HZ, CX, EYE = 640, 400, 600., 232., 320., 3.2
ARCH, RUBBLE, STACK, FORE, STEP = range(5)
YA = 70.                                  # how far away the arch stands
OUTER = [(-16.8, -3), (-17.6, 4), (-15.6, 8.5), (-16.4, 13.5), (-14.6, 19), (-11.6, 23.0), (-5, 24.2), (1, 22.8), (7.5, 23.4), (13.0, 21.6), (16.0, 17.0), (20.5, 13.6), (22.0, 8.0), (25.5, 4.6), (28, -3)]
HOLE = [(-5.4, -3), (-5.0, 5), (-4.3, 10.2), (-1.8, 14.3), (2.6, 16.2), (6.8, 14.8), (9.6, 11.0), (10.6, 6), (11.2, -3)]
# light: the low sun behind us; the moon to the left of the arch; to its right; and from within the opening
LIGHTS = np.array([(-.50, -.74, .40), (-.88, -.06, .42), (.88, -.06, .42)]); LIGHTS /= np.linalg.norm(LIGHTS, axis=1)[:, None]
INNER = np.array([2.8, YA + 5.5, 8.5])
GX0, GZ0, GS = -30., -6., .1


def outline(pts):
    """signed distance to a rounded outline, on a grid over x and z"""
    z, x = np.mgrid[0:380, 0:620]; x, z = GX0 + x * GS, GZ0 + z * GS
    inside = np.zeros(x.shape, bool); p = np.array(pts)
    for (x0, z0), (x1, z1) in zip(p, np.roll(p, -1, 0)):
        c = (z0 > z) != (z1 > z); inside ^= c & (x < (x1 - x0) * (z - z0) / (z1 - z0 + 1e-9) + x0)
    d = (distance_transform_edt(~inside) - distance_transform_edt(inside)) * GS
    return gaussian_filter(d, 7).astype(np.float32)


DO, DH = outline(OUTER), outline(HOLE)
grain = np.random.default_rng(3).normal(0, 1, (32, 32, 32)).astype(np.float32)
at2 = lambda g, x, z: map_coordinates(g, [(z - GZ0) / GS, (x - GX0) / GS], order=1, mode='nearest')


def rough(p, s):
    q = p / s
    f = np.floor(q); q = f + (q - f) ** 2 * (3 - 2 * (q - f))
    return map_coordinates(grain, [q[:, 0], q[:, 1], q[:, 2]], order=1, mode='grid-wrap')


smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
smax = lambda a, b, k: -smin(-a, -b, k)
ridge = lambda v: 1 - np.abs(np.sin(v))                             # sharp crests, round valleys
R = np.random.default_rng(6)
LUMPS = []
for k in range(26):                                                  # what has fallen from it, round its two feet and the stacks
    side = k % 3
    x = R.uniform(-17, -4.5) if side == 0 else R.uniform(10.5, 24) if side == 1 else R.uniform(26, 46)
    y = YA + R.uniform(-9, -3) if side < 2 else R.uniform(82, 92)
    q = R.uniform(.5, 1.9); LUMPS.append((x, y, -.3, q * R.uniform(1., 1.7), q * 1.2, q * R.uniform(.7, 1.2)))
STACKS = [(38.5, 99, 15.5, 3.5, .3), (44.2, 103, 8.0, 2.0, 1.7), (49.8, 98, 11.5, 2.6, 2.9), (62.0, 108, 23., 7.6, 4.1)]
BANK = [(-7.6, 8.9, -1.0, 2.6, 1.0, 2.1), (-5.2, 10.9, -1.0, 2.0, .9, 1.6), (-3.7, 12.9, -.9, 1.3, .8, 1.15), (-9.2, 10.8, -.7, 4.4, 4.2, 2.9), (-5.6, 14.2, -.9, 2.7, 2.4, 1.6), (-11.5, 17, -1.2, 4.0, 3.5, 2.6), (8.4, 11.4, -.8, 3.3, 2.6, 2.3), (5.6, 13.4, -.6, 1.7, 1.3, 1.1), (11.5, 16.5, -.8, 3.6, 2.6, 2.9), (7.6, 19.5, -.6, 1.5, 1.2, 1.1)]
turn = np.arctan2(15.2 - 9.6, -2.9 + 7.4); CT, ST = np.cos(turn), np.sin(turn)
STEPS = [(-7.4 + 4.5 * q, 9.6 + 5.6 * q, 1.95 - 1.72 * q) for q in np.linspace(0, 1, 9)]


def ellipsoids(p, rows, wave):
    d = np.full(len(p), 1e3)
    for x, y, z, a, b, c in rows:
        q = (p - (x, y, z)) / (a, b, c); n = np.linalg.norm(q, axis=1); d = smin(d, (n - 1) * min(a, b, c) * .9, .5)
    return d + wave


def parts(p):
    """distance to each kind of stone"""
    x, y, z = p.T; out = np.empty((5, len(p)))                       # from far off, only how far it is to where that stone begins
    out[ARCH] = np.abs(y - YA) - 19; out[RUBBLE] = out[STACK] = np.maximum(57 - y, y - 113); out[FORE] = out[STEP] = y - 22
    k = np.abs(y - YA) < 22
    if k.any():
        a, b, c = x[k], y[k] - YA, z[k]; do, dh = at2(DO, a, c), at2(DH, a, c)
        thick = 5.0 + 1.6 * np.clip(1 - c / 9, 0, 1) - .10 * np.maximum(c - 14, 0)
        d = smax(smax(do, -dh, 1.6), np.abs(b) - thick + .05 * np.minimum(np.maximum(dh, 0), 8) ** 1.2, 2.6)
        near = d < 3.
        if near.any():
            q = p[k][near]; r1, r2, r3 = rough(q, 4.6), rough(q + 9, 1.9), rough(q + 5, .62)
            s = np.minimum(dh[near], 9.) + .10 * b[near]                         # how far from the opening: the folds run along this, so they bend over it
            lean = c[near] * .10 + a[near] * .06
            fold = 1.05 * ridge(s * .72 + 1.15 * r1 + lean) + .42 * ridge(s * 1.9 + 1.5 * r2 + .8 * r1) - .75
            bed = .30 * ridge(c[near] * .62 + a[near] * .16 + .9 * r1)                # faint beds cross them
            d[near] -= fold * .80 + bed + .30 * r1 + .20 * r2 + .075 * r3
        out[ARCH, k] = d * .62
    k = (y > 55) & (y < 115)
    if k.any():
        q = p[k]; base = ellipsoids(q, LUMPS, 0.); near = base < 2
        if near.any(): base[near] -= .22 * rough(q[near], 1.1) + .08 * rough(q[near] + 3, .4)
        out[RUBBLE, k] = base * .7
        d = np.full(len(q), 1e3)
        for sx, sy, sh, sr, o in STACKS:
            a, b, c = q[:, 0] - sx, q[:, 1] - sy, q[:, 2]; ang = np.arctan2(b, a); t = np.clip(c / sh, 0, 1)
            rr = sr * (1.25 - .62 * t ** .8 + .16 * np.sin(t * 7 + o) + .13 * np.sin(3 * ang + o + t * 2))
            e = smax(np.hypot(a, b) - rr, c - sh - .25 * a * np.sin(o), 1.2)
            d = np.minimum(d, e)
        near = d < 2.5
        if near.any():
            g = q[near]; r1 = rough(g, 3.4); d[near] -= .50 * ridge(g[:, 0] * .9 + g[:, 1] * .5 + 1.3 * r1) + .40 * ridge(g[:, 2] * .8 + g[:, 0] * .25 + r1) + .20 * rough(g + 5, 1.3) + .07 * rough(g, .5) - .4
        out[STACK, k] = d * .62
    k = y < 24
    if k.any():
        q = p[k]; base = ellipsoids(q, BANK, 0.); near = base < 1.5
        if near.any():
            g = q[near]; r1 = rough(g, 2.4); base[near] -= .13 * ridge(g[:, 0] * 1.5 + g[:, 2] * 1.2 + 1.4 * r1) + .11 * ridge(g[:, 2] * 3.1 - g[:, 1] * .8 + r1) + .12 * rough(g + 5, .8) + .04 * rough(g, .25) - .16
        st = np.full(len(q), 1e3)
        for i, (sx, sy, sz) in enumerate(STEPS):
            a, b = q[:, 0] - sx, q[:, 1] - sy; u, v = a * CT + b * ST, -a * ST + b * CT
            wide, long_ = (.98, .50) if i < 8 else (1.25, .95)
            e = np.stack([np.abs(u) - long_, np.abs(v) - wide, np.abs(q[:, 2] - sz + 1.) - 1.], 1) + .06
            st = np.minimum(st, np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0) - .06)
        near = st < .6
        if near.any(): st[near] -= .030 * rough(q[near], .5) + .016 * rough(q[near], .16)
        base = np.maximum(base, -(st - .22))                             # cut into the bank
        out[FORE, k], out[STEP, k] = base * .62, st * .8
    return out


def dist(p):
    out = np.empty(len(p))
    for i in range(0, len(p), 60000): out[i:i + 60000] = parts(p[i:i + 60000]).min(0)
    return out


def walk(o, d, far, steps, eps):
    """how far each ray gets before it meets stone (inf if it never does)"""
    t = np.zeros(len(o)); hit = np.full(len(o), np.inf); live = np.arange(len(o))
    for _ in range(steps):
        s = dist(o[live] + d[live] * t[live, None]); done = s < eps * (1 + t[live] * .05)
        hit[live[done]] = t[live[done]]; t[live] += np.maximum(s, eps); live = live[~done & (t[live] < (far[live] if np.ndim(far) else far))]
        if not len(live): break
    return hit


def main():
    t0 = time.time(); ys, xs = np.mgrid[0:H, 0:W]
    d = np.stack([(xs + .5 - CX) / F, np.ones((H, W)), (HZ - ys - .5) / F], -1).reshape(-1, 3); d /= np.linalg.norm(d, axis=1)[:, None]
    o = np.broadcast_to([0., 0., EYE], d.shape); sea = np.where(d[:, 2] < 0, -EYE / np.minimum(d[:, 2], -1e-9), 1e9)
    t = walk(o, d, np.minimum(sea, 130.), 260, .012); ok = np.isfinite(t) & (t < sea); i = np.nonzero(ok)[0]; print(len(i), 'dots of stone', round(time.time() - t0), 's')
    p = o[i] + d[i] * t[i, None]; mat = np.concatenate([parts(p[k:k + 60000]).argmin(0) for k in range(0, len(p), 60000)])
    e = (.0016 * t[i] + .004)[:, None]; n = np.stack([dist(p + e * a) - dist(p - e * a) for a in np.eye(3)], 1); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    up = p + n * (.0020 * t[i] + .02)[:, None]
    L = np.zeros((len(p), 4), np.float32)
    for k in range(3):
        face = n @ LIGHTS[k] > 0; L[face, k] = ~np.isfinite(walk(up[face], np.broadcast_to(LIGHTS[k], (face.sum(), 3)), 45., 70, .02))
    v = INNER - p; r = np.linalg.norm(v, axis=1); v /= r[:, None]; face = ((n * v).sum(1) > 0) & (mat == ARCH)
    L[face, 3] = ~np.isfinite(walk(up[face], v[face], r[face] - .5, 70, .02))
    print('lit', round(time.time() - t0), 's'); A = np.zeros(len(p)); scale = np.where(p[:, 1] < 30, .30, 1.)
    for q in (.18, .5, 1.1, 2.2, 4.): A += np.clip(dist(p + n * (q * scale)[:, None]) / (q * scale * .62), 0, 1) / 5
    full = lambda a, w, f: (lambda g: (g.__setitem__(i, a), g.reshape((H, W) + w))[1])(np.full((H * W,) + w, f, np.float32))
    np.savez_compressed(here / 'form.npz', M=full(mat, (), -1).astype(np.int16), P=full(p, (3,), 0), N=full(n, (3,), 0), L=full(L, (4,), 0), A=full(A, (), 1), lights=LIGHTS, inner=INNER, steps=np.array(STEPS))
    print('done in', round(time.time() - t0), 's')


if __name__ == '__main__': main()
