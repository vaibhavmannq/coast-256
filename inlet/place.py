"""The inlet as real geometry: a basalt headland with a cave in it, an islet with a beacon, an upturned-boat shed, an old boat
on the sand and the rock we stand behind. Metres. x right, y away from us, z up; the sea lies at z = 0.
Run: python place.py (then trace.py in Blender)"""
import pathlib

import numpy as np
from scipy.ndimage import zoom
from scipy.spatial import Voronoi

here = pathlib.Path(__file__).parent
W, H = 640, 400
CAM, F, HORIZON, CX = np.array([0., 0., 7.]), 600., 183., 320.
ROCK, RUBBLE, ISLE, HULL, SHED, DOOR, GLASS, WOOD, GROUND, NEAR, HUT, SAIL = range(12)
verts, polys, mats, ids = [], [], [], []


def field(seed, s, x0=-80, x1=40, y0=0, y1=170):
    r = np.random.default_rng(seed)
    g = zoom(r.normal(0, 1, (int((y1 - y0) / s) + 4, int((x1 - x0) / s) + 4)), 8, order=3)
    g = (g - g.mean()) / g.std()
    return lambda x, y: g[int(np.clip((y - y0) / s * 8, 0, g.shape[0] - 1)), int(np.clip((x - x0) / s * 8, 0, g.shape[1] - 1))]


def cells(x0, x1, y0, y1, pitch, jitter, seed):
    r = np.random.default_rng(seed)
    xs = np.arange(x0 - 2 * pitch, x1 + 2 * pitch, pitch)
    pts = np.concatenate([np.stack([xs + (k % 2) * pitch / 2, np.full(len(xs), y)], 1) for k, y in enumerate(np.arange(y0 - 2 * pitch, y1 + 2 * pitch, pitch * .866))])
    pts = pts + r.normal(0, jitter * pitch, pts.shape)
    v = Voronoi(pts)
    for i, q in enumerate(v.point_region):
        reg = v.regions[q]
        if not reg or -1 in reg: continue
        p, c = v.vertices[reg], pts[i]
        if not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1) or np.abs(p - c).max() > pitch * 1.6: continue
        yield c, p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]


def add(vs, fs, mat, cid):
    n = len(verts)
    verts.extend(tuple(map(float, v)) for v in vs)
    for f in fs: polys.append([n + k for k in f]); mats.append(mat); ids.append(cid)


def prism(p, z0, z1, mat, cid, tilt=(0, 0), shrink=1., slide=(0, 0)):
    c = p.mean(0); q = c + (p - c) * shrink; n = len(q)
    top = z1 + (q - c) @ np.asarray(tilt)
    add([(*a, z0) for a in q] + [(*(a + slide), z) for a, z in zip(q, top)],
        [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)] + [list(range(n, 2 * n)), list(range(n))[::-1]], mat, cid)


def box(x0, x1, y0, y1, z0, z1, mat, cid=0): prism(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float), z0, z1, mat, cid)


def beam(a, b, r, mat, cid=0, sides=6):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a); u = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)); u /= np.linalg.norm(u); v = np.cross(d, u)
    ring = [np.cos(t) * u + np.sin(t) * v for t in np.linspace(0, 2 * np.pi, sides, endpoint=False)]
    add([a + r * q for q in ring] + [b + r * .8 * q for q in ring], [[k, (k + 1) % sides, sides + (k + 1) % sides, sides + k] for k in range(sides)] + [list(range(sides, 2 * sides))], mat, cid)


def boulder(x, y, z, rx, ry, rz, mat, cid, seed, rough=.22, n=(18, 11)):
    """a worn lump: a ball cut by a few flat planes, then roughened"""
    r = np.random.default_rng(seed)
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n[0], endpoint=False), np.linspace(.02, np.pi - .02, n[1]))
    d = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3)
    q = np.ones(len(d))
    for _ in range(14):
        m = r.normal(0, 1, 3); m /= np.linalg.norm(m); q = np.minimum(q, r.uniform(.66, .92) / np.maximum(d @ m, 1e-3))
    k = r.normal(0, 1, (4, 3)) * 2.2
    q = q * (1 + rough * .30 * np.sin(d @ k.T + r.uniform(0, 6, 4)).sum(1) + rough * .10 * np.sin(d @ k.T[::-1] @ np.ones((4, 4)) * 2 + r.uniform(0, 6, 4)).sum(1) + rough * .10 * r.normal(0, 1, len(d)))
    v = d * q[:, None] * (rx, ry, rz) + (x, y, z)
    fs = [[j * n[0] + i, j * n[0] + (i + 1) % n[0], (j + 1) * n[0] + (i + 1) % n[0], (j + 1) * n[0] + i] for j in range(n[1] - 1) for i in range(n[0])]
    add(v, fs, mat, cid)


R = np.random.default_rng(4)
n1, n2, n3 = field(1, 9), field(2, 3), field(3, 18)

# ---- the headland. Below, worn rubble; then tall columns that lean and fan like those on Staffa; on top a jumbled cap and turf
rim = lambda x: np.interp(x, [-62, -44, -32, -24, -18, -14.5, -12, -10, -7.5, -5, -1], [25, 25.5, 24, 22.5, 20.5, 17, 12.5, 8, 4.2, 2.2, .9])
front = lambda x: np.interp(x, [-62, -40, -27, -19, -12, -7, 0], [62, 67, 72, 73.5, 78, 84, 90])
def lean(x, z):                                             # how far a column has bent sideways at this height
    z = max(z, 0)
    fan = .050 * (x + 33) * np.exp(-((x + 33) / 7) ** 2) * (z / 6) ** 1.5
    return fan + 1.5 * np.exp(-((x + 15.5) / 4.5) ** 2) * np.sin(z / 8.5) + .25 * np.sin(x / 5 + z / 7)
for cid, (c, p) in enumerate(cells(-64, 2, 58, 116, 1.45, .14, 11)):
    x, y = c
    s = y - front(x) + 1.5 * n1(x, y) + .6 * n2(x, y)
    if s < -1.6: continue
    h = rim(x) + .7 * n2(x, y) + R.normal(0, .25)
    if s < 0: h = max(.3, 1.4 + 1.2 * n2(x, y) + R.normal(0, .5))
    elif s < 1.6: h *= np.clip(.42 + .22 * n2(x, y) + R.normal(0, .07), .10, .92)
    elif s < 3.2: h *= np.clip(.80 + .15 * n2(x, y) + R.normal(0, .04), .5, 1.)
    z, cave = -1.5, (x + 22.6) / 3.5
    if abs(cave) < 1 and s < 11: z = 9.2 * (1 - cave ** 2) ** .55 + R.normal(0, .35) + .25 * max(s - 3, 0) * -1
    if z > h - .6: continue
    cap, deep = h - 4.2 - 1.2 * n1(x, y), s > 9 and h > 14
    while z < h:
        top = z > cap and h > 12
        z1 = min(z + (R.uniform(5, 8) if deep else R.uniform(.7, 1.5) if top else R.uniform(1.0, 2.2)), h)
        if h - z1 < .4: z1 = h
        a, b = np.array([lean(x, z), 0]), np.array([lean(x, z1), 0])
        o = R.normal(0, .16 if top else .03, 2)
        prism(p + a + o, z, z1, ROCK, cid + 1, R.normal(0, .22 if top else .05, 2) if z1 == h or top else (0, 0), R.uniform(.80, 1.02) if top else R.uniform(.95, 1.), b - a)
        z = z1
for k in range(120):                                        # what has fallen lies along the foot
    x = R.uniform(-60, 0); y = front(x) - abs(R.normal(0, 3.2)) - .5
    if -26.5 < x < -18.5 and y > front(x) - 5: continue
    q = R.uniform(.35, 1.5) * (1.2 if x < -10 else .8)
    boulder(x, y, q * .15, q * R.uniform(.8, 1.5), q, q * R.uniform(.6, 1.), RUBBLE, 3000 + k, 100 + k)

# ---- the islet, reached on foot when the tide is out, and the beacon someone keeps on it
for cid, (c, p) in enumerate(cells(2, 24, 118, 140, 1.5, .13, 12)):
    x, y = c
    q = np.hypot((x - 12.6) / 8.6, (y - 129) / 7) + .13 * n2(x - 30, y)
    if q > 1.05: continue
    h = np.interp(q, [0, .34, .5, .7, .9, 1.05], [8.2, 8.0, 6.2, 3.4, 1.4, .3]) + R.normal(0, .35) + (1.2 if x > 13 and q > .35 and q < .6 else 0)
    if np.hypot(x - 11.6, y - 127.5) < 2.4: h = 8.0
    z = -1.
    while z < h:
        z1 = min(z + R.uniform(1., 2.4), h); prism(p + R.normal(0, .04, 2), z, z1, ISLE, 5000 + cid, R.normal(0, .08, 2) if z1 == h else (0, 0), R.uniform(.93, 1.)); z = z1
box(10.4, 12.8, 126.4, 128.8, 8., 10.6, HUT, 1); box(10.1, 13.1, 126.1, 129.1, 10.6, 10.95, HUT, 2)
box(10.9, 12.3, 126.9, 128.3, 10.95, 12.3, GLASS, 5); box(10.6, 12.6, 126.6, 128.6, 12.3, 12.6, HUT, 2); prism(np.array([(10.9, 126.9), (12.3, 126.9), (12.3, 128.3), (10.9, 128.3)]), 12.6, 13.3, HUT, 2, (0, 0), 1.)
box(11.9, 12.45, 126.3, 126.4, 8., 9.8, DOOR, 1)


# ---- boats: ribs, planks, a sheer that rises to both ends
def hull(place, L, B, D, rise, mat, cid, planks=8, n=40, thick=.07, up=1, cut=None):
    """place: local (along, across, up) -> world. Each plank overlaps the one below, so its lower edge throws a line of shadow."""
    us = np.linspace(-1, 1 if cut is None else cut, n)
    half = lambda u: B / 2 * (1 - np.abs(u) ** 2.6) ** .72 + .03
    sheer = lambda u: D + rise * np.abs(u) ** 2.4
    keel = lambda u: .55 * D * np.maximum(np.abs(u) - .72, 0) ** 1.3 * 2.2
    for side in (-1, 1):
        for k in range(planks):
            a, b = k / planks, (k + 1) / planks
            row = []
            for t, out in ((max(a - .035, 0), thick * .9), (b, 0.)):
                ang = t * np.pi / 2
                w = half(us) * np.sin(ang) ** .8 + out * (k > 0)
                z = keel(us) + (sheer(us) - keel(us)) * (1 - np.cos(ang)) ** .85
                row.append(np.stack([us * L / 2 * (1 - .05 * (1 - t)), side * w, z * up], 1))
            v = np.concatenate(row)
            add([place(q) for q in v], [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)], mat, cid + k)
    for side in (-1, 1):                                    # the rail
        for i in range(n - 1):
            q = [(us[j] * L / 2, side * half(us[j]), sheer(us[j]) * up) for j in (i, i + 1)]
            beam(place(q[0]), place(q[1]), .055, WOOD, 1, 4)
    return half, sheer, keel


def placed(x, y, z, turn, heel):
    c, s, ch, sh = np.cos(turn), np.sin(turn), np.cos(heel), np.sin(heel)
    def at(q):
        a, b, w = q; b, w = b * ch - w * sh, b * sh + w * ch
        return np.array([x + a * c - b * s, y + a * s + b * c, z + w])
    return at


boat = placed(9.6, 26.2, .18, .30, .20)                      # the old boat, leaning a little towards us
hf, sh, kl = hull(boat, 7.0, 2.5, 1.0, .85, HULL, 1)
for k, u in enumerate(np.linspace(-.78, .78, 11)):           # ribs inside
    pts = [boat((u * 3.5, s * hf(u) * np.sin(t * np.pi / 2) ** .8 * .93, kl(u) + (sh(u) - kl(u)) * (1 - np.cos(t * np.pi / 2)) ** .85 + .03)) for s, t in [(-1, 1), (-1, .75), (-1, .5), (-1, .2), (1, .2), (1, .5), (1, .75), (1, 1)]]
    for a, b in zip(pts, pts[1:]): beam(a, b, .05, WOOD, 2, 4)
for u in (-.5, .05, .52):                                    # thwarts
    w = hf(u) * .93; a = [boat((u * 3.5 + d, s * w, .78 + z)) for z in (0, .06) for d, s in ((-.16, -1), (.16, -1), (.16, 1), (-.16, 1))]
    add(a, [[4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]], WOOD, 3)
beam(boat((.5, 0, .1)), boat((.35, 0, 6.2)), .085, WOOD, 4)  # mast, and the sail rolled on its yard
ya, yb = np.array(boat((-2.3, .15, 2.0))), np.array(boat((2.2, .10, 3.7)))
beam(ya, yb, .05, WOOD, 5)
for k in range(12):
    a, b = ya + (yb - ya) * (k + .3) / 12.6, ya + (yb - ya) * (k + 1.25) / 12.6
    beam(a - (0, .05, .10 + .05 * np.sin(k * 2.1)), b - (0, .05, .10 + .05 * np.sin(k * 2.1 + 2)), .15 + .035 * np.sin(k * 1.7), SAIL, k, 7)
beam(boat((-3.55, .0, 1.3)), boat((-3.75, 0, .2)), .07, WOOD, 6, 4)
beam(boat((-1.6, -1.2, 1.05)), boat((1.9, -.75, 1.12)), .045, WOOD, 7, 4)                     # an oar along the side

# ---- the shed: half of an older boat, turned over, with a door in its cut end
shed = placed(-15.6, 51.8, 3.2, -.98, 0)
hull(shed, 12.5, 5.4, 3.15, .35, SHED, 20, planks=9, up=-1, cut=.02)
e, u_ = np.array(shed((.0, 0, 0))), np.array(shed((.0, 1, 0))) - np.array(shed((.0, 0, 0)))
end = [e + u_ * (2.66 * np.sin(t)) - np.array((0, 0, 3.15 * (1 - np.cos(t)) ** .85)) for t in np.linspace(-np.pi / 2, np.pi / 2, 21)]
add(end + [e + (0, 0, -3.2)], [[k, k + 1, 21] for k in range(20)], SHED, 40)
out = np.array(shed((.16, 0, 0))) - e
def panel(a, b, z0, z1, mat, cid): add([e + out * .35 + u_ * q + (0, 0, z - 3.2) for q, z in ((a, z0), (b, z0), (b, z1), (a, z1))], [[0, 1, 2, 3]], mat, cid)
panel(-.75, .45, 0, 2.05, DOOR, 2); panel(.80, 1.55, .85, 1.65, GLASS, 1)
for k in range(6):                                          # poles for drying nets
    beam((-12.6 + k * 1.15, 52.5 - k * .5, 0), (-12.55 + k * 1.15, 52.5 - k * .5, 2.1 + .2 * (k % 2)), .07, WOOD, 8, 4)

for k in range(26):                                         # stones lying about on the sand
    x, y = R.uniform(-22, 15), R.uniform(22, 48)
    if 4 < x < 15 and 21 < y < 58: continue
    q = R.uniform(.10, .42); boulder(x, y, q * .2, q * 1.3, q, q * .7, RUBBLE, 3500 + k, 700 + k, .2, (10, 7))

add([(-300, 5, 0), (300, 5, 0), (300, 900, 0), (-300, 900, 0)], [[0, 1, 2, 3]], GROUND, 0)
np.savez_compressed(here / 'place.npz', v=np.array(verts, np.float32), n=np.array([len(p) for p in polys]), idx=np.concatenate(polys).astype(np.int32), mat=np.array(mats), cid=np.array(ids), cam=CAM)
assert np.isfinite(np.array(verts)).all()
print(len(verts), 'corners', len(polys), 'faces')
