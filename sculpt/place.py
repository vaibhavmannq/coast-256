"""The falls as real geometry: broken basalt columns, a ledge with the keeper's house, a cave mouth we look out of.
Metres. x right, y away from us, z up; the pool lies at z = 0. Run: python place.py (then trace.py in Blender, then water.py)"""
import pathlib

import numpy as np
from scipy.ndimage import gaussian_filter1d, zoom
from scipy.spatial import Voronoi

here = pathlib.Path(__file__).parent
W, H = 640, 400
CAM, F, HORIZON, CX = np.array([0., -28., 9.]), 600., 160., 320.


def project(p):
    p = np.asarray(p, float)
    d = p[..., 1] - CAM[1]
    return CX + F * (p[..., 0] - CAM[0]) / d, HORIZON - F * (p[..., 2] - CAM[2]) / d, d


def field(seed, sx, sy, x0=-60, x1=60, y0=-40, y1=80):
    r = np.random.default_rng(seed)
    g = zoom(r.normal(0, 1, (int((y1 - y0) / sy) + 4, int((x1 - x0) / sx) + 4)), 8, order=3)
    g = (g - g.mean()) / g.std()
    def at(x, y):
        i = np.clip(((y - y0) / sy * 8).astype(int), 0, g.shape[0] - 1)
        j = np.clip(((x - x0) / sx * 8).astype(int), 0, g.shape[1] - 1)
        return g[i, j]
    return at


def cells(x0, x1, y0, y1, pitch, jitter, seed):
    r = np.random.default_rng(seed)
    ys = np.arange(y0 - pitch, y1 + pitch, pitch * .866)
    pts = np.concatenate([np.stack([np.arange(x0 - pitch, x1 + pitch, pitch) + (k % 2) * pitch / 2, np.full(len(np.arange(x0 - pitch, x1 + pitch, pitch)), y)], 1) for k, y in enumerate(ys)])
    pts = pts + r.normal(0, jitter * pitch, pts.shape)
    v = Voronoi(pts)
    out = []
    for i, q in enumerate(v.point_region):
        reg = v.regions[q]
        if not reg or -1 in reg: continue
        p = v.vertices[reg]
        c = pts[i]
        if not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1) or np.abs(p - c).max() > pitch * 1.6: continue
        a = np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))
        out.append((c, p[a]))
    return out


path = lambda y: 1.4 - 2.3 * np.sin((10 - np.asarray(y)) / 3.1) - .06 * (10 - np.asarray(y))


verts, polys, mats, ids = [], [], [], []
tops = []                                                   # centre and height of every column, for the water
ROCK, STEP, LEDGE, WALL, ROOF, CHIM, DOOR, GLASS, FRAME, POOL, CAVE, TALUS, FENCE = range(13)


def add(vs, fs, mat, cid):
    n = len(verts)
    verts.extend(map(tuple, vs))
    for f in fs:
        polys.append([n + k for k in f]); mats.append(mat); ids.append(cid)


def prism(p, z0, z1, mat, cid, tilt=(0, 0), c=None, shrink=1.):
    c = p.mean(0) if c is None else c
    q = c + (p - c) * shrink
    n = len(q)
    top = z1 + (q - c) @ np.asarray(tilt)
    add([(*a, z0) for a in q] + [(*a, z) for a, z in zip(q, top)],
        [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)] + [list(range(n, 2 * n)), list(range(n))[::-1]], mat, cid)


def box(x0, x1, y0, y1, z0, z1, mat, cid=0):
    prism(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float), z0, z1, mat, cid)


R = np.random.default_rng(3)
n1, n2, n3, n4 = field(1, 7, 7), field(2, 2.6, 2.6), field(3, 14, 14), field(4, 4, 4)
rimz = lambda x: np.interp(x, [-34, -24, -15, -8, -3, 5, 8, 14, 22, 34], [6.5, 8.2, 10.4, 12.4, 13.9, 14.0, 15.4, 16.6, 18.6, 20])
FALLX = (-2.6, 4.6)

# ---- the amphitheatre
for cid, (c, p) in enumerate(cells(-40, 40, -2, 46, 1.22, .13, 11)):
    x, y = c
    u, v = (x - 1) / 20.5, (y - 15.5) / 14.5
    a = np.array([x]), np.array([y])
    s = (np.hypot(u, v) - 1) * 15 + 1.1 * n1(*a)[0] + .55 * n2(*a)[0]
    if y < 15: s = (abs(x - 1) / 20.5 - 1) * 15 + 1.1 * n1(*a)[0] + .55 * n2(*a)[0] - .4
    infall = FALLX[0] - .5 < x < FALLX[1] + .5
    if infall and y > 24: s = y - 29.6 + .25 * n2(*a)[0]
    rim = rimz(x) + .5 * n4(*a)[0] + R.normal(0, .12)
    q = R.random()
    mat = ROCK
    ledge = ((x - 14.2) / 6.6) ** 2 + ((y - 21.6) / 4.9) ** 2 < 1 + .08 * R.normal()
    if ledge:
        h, mat = 5.5 + R.normal(0, .05), LEDGE
    elif s < -2.2: h = None
    elif s < 0:                                             # stumps along the foot
        h = max(.0, (s + 2.2) * 1.5 + .9 * n2(*a)[0] + R.normal(0, .5)); mat = TALUS
        if h < .25: h = None
    elif s < 1.3: h = rim * np.clip(.34 + .16 * n4(*a)[0] + R.normal(0, .05), .12, .8)    # broken off part way
    elif s < 2.8: h = rim * np.clip(.74 + .16 * n4(*a)[0] + R.normal(0, .04), .40, 1.)
    else: h = rim + .28 * max(s - 2.8, 0) ** .8 + R.normal(0, .16)
    if infall and s > 0: h = (14.0 + .14 * np.sin(x * 1.9) + R.normal(0, .08) + (.9 if abs(x + .9) < .62 else 0)) if s < 1.3 else 13.6
    # rock standing in the way of the fall
    if 24 < y < 28.6:
        for bx, by, r, z in [(3.4, 27.6, .9, 5.2), (2.2, 27.5, 1.0, 7.4), (1.1, 27.2, .9, 5.6), (.1, 26.8, .9, 3.2), (2.6, 26.0, .9, 2.6), (-1.4, 27.6, .7, 2.4)]:
            if np.hypot(x - bx, y - by) < r: h, mat = z + R.normal(0, .35), ROCK
    # stairs: column tops left standing from the ledge down to the water
    for k in range(9):
        sx, sy = 8.6 - .62 * k, 19.8 - .75 * k
        if np.hypot(x - sx, y - sy) < .78: h, mat = 5.1 - .58 * k, LEDGE
    if h is None: continue
    tops.append((x, y, h))
    z, dx = -2., np.zeros(2)
    while z < h:                                             # each column is a stack of drums, a little out of line
        z1 = min(z + R.uniform(1.0, 3.6), h)
        if h - z1 < .5: z1 = h
        o = R.normal(0, .035, 2)
        prism(p + o, z, z1, mat, cid + 1, R.normal(0, .05, 2) if z1 == h and mat != LEDGE else (0, 0), c + o, R.uniform(.955, 1.))
        z = z1

# ---- the steps the pool spills over, coming down towards us
for cid, (c, p) in enumerate(cells(-22, 22, -9, 11.4, 1.75, .10, 12)):
    x, y = c
    off = x - path(y)
    z = (y - 10.6) * .40 + .22 * n4(np.array([x]), np.array([y]))[0] + R.normal(0, .10)
    z = z - .55 * np.exp(-(off / 2.0) ** 2) + .16 * max(abs(off) - 4.5, 0) ** 1.35 + (.35 if abs(off) > 3 and R.random() < .22 else 0)
    if y > 9.6: z = min(z, -.12) if abs(off) < 1.7 else max(z, .22 + .12 * R.random())
    tops.append((x, y, z))
    prism(p, -9, z, STEP, 5000 + cid, R.normal(0, .035, 2), c, .975)

# ---- the keeper's house: stone, turf and one chimney
gz, hx0, hx1, hy0, hy1 = 5.5, 11.0, 17.2, 20.6, 23.4
box(hx0, hx1, hy0, hy1, gz - .3, gz + 2.65, WALL)
ridge, eave, ym = gz + 4.35, gz + 2.55, (hy0 + hy1) / 2
add([(hx0 - .5, hy0 - .34, eave), (hx1 + .5, hy0 - .34, eave), (hx1 + .2, ym, ridge), (hx0 - .2, ym, ridge), (hx0 - .5, hy1 + .5, eave), (hx1 + .5, hy1 + .5, eave),
     (hx0 - .5, hy0 - .34, eave - .2), (hx1 + .5, hy0 - .34, eave - .2)],
    [[0, 1, 2, 3], [3, 2, 5, 4], [0, 3, 4], [1, 5, 2], [6, 7, 1, 0]], ROOF, 1)
box(hx1 - 1.5, hx1 - .75, ym - .35, ym + .4, gz + 2, ridge + 1.25, CHIM)
box(hx1 - 1.62, hx1 - .63, ym - .47, ym + .52, ridge + 1.25, ridge + 1.5, CHIM)
box(13.75, 14.65, hy0 - .06, hy0, gz, gz + 1.95, DOOR); box(13.6, 14.8, hy0 - .10, hy0, gz + 1.95, gz + 2.12, FRAME)
for i, wx in enumerate((11.35, 12.55, 15.45)):
    box(wx - .10, wx + .95, hy0 - .07, hy0, gz + .72, gz + 1.98, FRAME); box(wx, wx + .85, hy0 - .10, hy0, gz + .82, gz + 1.88, GLASS, i)
for k in range(22):                                         # a low dry-stone wall along the edge
    a = -2.75 + k * .105
    fx, fy = 14.2 + 6.0 * np.cos(a), 21.6 + 4.35 * np.sin(a)
    if 8.9 < fx < 10.4: continue
    w = R.uniform(.26, .36); box(fx - w, fx + w, fy - .2, fy + .2, gz - .2, gz + R.uniform(.16, .40), FENCE, k)

# ---- the water plane and the bed
add([(-45, 10.3, 0), (45, 10.3, 0), (45, 60, 0), (-45, 60, 0)], [[0, 1, 2, 3]], POOL, 0)

# ---- the cave mouth: hexagonal column ends overhead, broken columns at either side
for cid, (c, p) in enumerate(cells(-17, 17, -24, -6, 1.12, .10, 13)):
    x, y = c
    d = y - CAM[1]
    a = np.array([x]), np.array([y])
    edge = -8.6 + .8 * n2(*a)[0] + .06 * (y + 14)
    edgr = 10.9 + .8 * n2(*a)[0]
    if y < -9.5 and d > 5:
        lip = 18 + 66 * min(abs((x * F / 18 - 20) / 250), 1.3) ** 2.4            # the screen row the rim of the cave should reach
        zb = 9 + (160 - lip) / F * 18 + .07 * (-10 - y) + .22 * n2(*a)[0] + R.normal(0, .30)
        if y > -11.5: zb += R.choice([0, -.35, .5, 1.1])
        prism(p, zb, 24, CAVE, 9000 + cid, (0, 0), c, .965)
    if (x < edge or x > edgr) and d > 4:
        k = min(abs(x - edge), abs(x - edgr)) if edge < x or x > edgr else edge - x
        h = 24 if k > 1.1 + .9 * R.random() else 9 + R.uniform(-6.8, .5) + 2.2 * max(k - .6, 0)
        z = -9.
        while z < h:
            z1 = min(z + R.uniform(1.2, 4), h); o = R.normal(0, .04, 2)
            prism(p + o, z, z1, CAVE, 9000 + cid, R.normal(0, .06, 2) if z1 == h else (0, 0), c + o, R.uniform(.95, .985)); z = z1

n = np.array([len(p) for p in polys])
np.savez_compressed(here / 'place.npz', v=np.array(verts, np.float32), n=n, idx=np.concatenate(polys).astype(np.int32), mat=np.array(mats), cid=np.array(ids), tops=np.array(tops), cam=CAM)
if __name__ == '__main__': print(len(verts), 'corners', len(polys), 'faces', len(tops), 'columns')
