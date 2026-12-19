"""The cove as real geometry: a meadow in three swells above the sea, a tree the wind has bent, a dry stone wall that leads to
a small house on stilts under basalt cliffs. Metres; the eye is at (0, 0, 3), the sea at z = -22.
Run: python place.py (then trace.py in Blender)"""
import pathlib
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here.parent))
from solid import *

CAM, F, HORIZON, CX = np.array([0., 0., 3.]), 600., 198., 320.
TURF, ROCK, LEAF, BARK, WOOD, ROOF, GLASS, DOOR, STONE, SEAT = range(10)
h1, h2 = field(1, 9), field(2, 3.2)
PROFILE = PchipInterpolator([-5, 9, 14, 20, 34, 44, 66, 71, 80, 130], [0, 0, .62, -1.0, -.35, -2.1, -1.25, -2.6, -23, -24])
step = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
TREE = (-4.3, 13.2)


def land(x, y):
    """height of the meadow"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    far = step((y - 22) / 25)
    warp = 1.7 * np.sin(x / 6.5 + .6) * (1 - far) + far * (4.0 * np.sin(x / 13 + 1.2) + 2 * np.sin(x / 6))
    z = PROFILE(np.clip(y + warp * step((y - 4) / 8), -5, 130))
    z = z + .42 * np.exp(-((x - TREE[0]) / 2.4) ** 2 - ((y - TREE[1]) / 2.6) ** 2)
    z = z + step((x - 12) / 16) * step((y - 36) / 14) * step((82 - y) / 10) * 1.5                # it rises to the house
    return z + (.10 * h1(x, y) + .05 * h2(x, y)) * (1 + far)


def tree():
    r = np.random.default_rng(5)
    x, y = TREE; z = float(land(x, y))
    def limb(a, b, bow, r0, r1, sd, n=9, sides=11, rough=.10):
        n = n * 2
        t = np.linspace(0, 1, n)[:, None]; a, b, bow = (np.array(q, float) for q in (a, b, bow))
        p = a * (1 - t) + b * t + bow * 4 * t * (1 - t) + gaussian_filter1d(np.random.default_rng(sd).normal(0, 1, (n, 3)), 1.6, axis=0) * .75 * r0 * np.sin(np.pi * t)
        tube(p, r0 + (r1 - r0) * t[:, 0] ** .8, BARK, sd, sides, rough, sd); return p
    for k, a in enumerate(np.linspace(0, 2 * np.pi, 8)[:-1] + .3):                                    # roots
        q = (x + np.cos(a) * .95, y + np.sin(a) * .8); limb((x + np.cos(a) * .18, y + np.sin(a) * .15, z + .55), (*q, float(land(*q)) - .12), (0, 0, .02), .20, .05, 40 + k, 6, 7)
    t1 = limb((x, y, z - .2), (x + .45, y + .1, z + 2.45), (-.32, 0, 0), .48, .30, 1, 11, 17, .12)          # the trunk leans into the wind, then gives way to it
    f = t1[-1]
    a1 = limb(f, (x + 2.6, y - .1, z + 4.15), (-.1, .1, .30), .24, .09, 2); a2 = limb(f, (x - 1.3, y + .4, z + 4.5), (-.30, 0, .1), .20, .08, 3); a3 = limb(f, (x + .75, y + .7, z + 4.9), (-.2, 0, .2), .20, .07, 4)
    b1 = limb(a1[11], (x + 4.3, y - .4, z + 4.05), (0, 0, .25), .11, .035, 5, 8, 7)
    limb(a1[7], (x + 1.5, y - .6, z + 5.0), (0, 0, .1), .09, .04, 6, 7, 7); limb(a2[8], (x - 2.2, y, z + 4.1), (0, 0, .1), .08, .03, 7, 7, 7); limb(a2[13], (x - .6, y, z + 5.4), (0, 0, 0), .07, .03, 8, 7, 7)
    limb(a1[13], (x + 3.4, y + .4, z + 4.9), (0, 0, .1), .07, .03, 9, 7, 7)
    limb(t1[15], (x - 1.15, y - .5, z + 2.95), (-.1, 0, -.1), .07, .02, 10, 7, 6)                        # a dead one
    # the crown: flat shelves of leaves, swept to the right
    pads = [(-2.5, 0, 4.55, 1.15, .42), (-1.3, .4, 5.0, 1.35, .50), (-2.0, .2, 5.45, 1.0, .42), (-.2, .2, 5.75, 1.5, .52), (1.0, .7, 5.35, 1.3, .46), (.6, .2, 6.25, 1.35, .46), (1.9, .1, 5.75, 1.3, .46),
            (2.4, -.2, 4.85, 1.2, .40), (3.5, -.1, 5.15, 1.15, .40), (4.5, -.3, 4.45, 1.0, .33), (3.2, .5, 5.75, 1.0, .36), (5.2, -.2, 4.75, .75, .24), (-3.2, .1, 4.95, .75, .28), (2.0, -.5, 4.45, .8, .26), (-.9, -.4, 4.55, .8, .28)]
    for k, (dx, dy, dz, rr, rz) in enumerate(pads):
        dz = 4.45 + (dz - 4.45) * .80
        boulder(x + dx, y + dy, z + dz, rr * .78, rr * .72, rz * .9, LEAF, 100 + k, 60 + k, .5, (26, 13), 4)
        for q in range(15):                                                                            # smaller tufts break its outline
            a, b = r.uniform(0, 6.28), r.random() ** .5
            s = rr * r.uniform(.20, .38)
            boulder(x + dx + np.cos(a) * b * rr, y + dy + np.sin(a) * b * rr * .8, z + dz + rz * (1 - b * b) * r.uniform(.2, 1.1) - .08, s, s, s * .55, LEAF, 200 + k * 20 + q, 300 + k * 20 + q, .6, (12, 7), 3)
    return b1


def house():
    """on stilts, a little askew, with a turf roof, a porch and a ladder"""
    c, s = np.cos(-.32), np.sin(-.32); X0, Y0 = 22.6, 57.; g = float(land(X0, Y0)) + .1
    at = lambda p: (X0 + p[0] * c - p[1] * s, Y0 + p[0] * s + p[1] * c, g + p[2])
    def block(x0, x1, y0, y1, z0, z1, mat, cid):
        add([at(p) for p in ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))],
            [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7], [3, 2, 1, 0]], mat, cid)
    for k, (a, b) in enumerate([(-2.3, -2.2), (-.8, -2.2), (.8, -2.2), (2.3, -2.2), (-2.3, 1.5), (2.3, 1.5), (0, 1.5)]): beam(at((a, b, -1.5)), at((a, b, 1.7)), .10, WOOD, 1 + k)
    for a, b in ((-2.3, -.8), (.8, 2.3)): beam(at((a, -2.2, .1)), at((b, -2.2, 1.5)), .05, WOOD, 9)
    block(-2.7, 2.7, -2.5, 1.8, 1.65, 1.85, WOOD, 10)
    for k in range(7): block(-2.3 + k * .66, -2.3 + k * .66 + .62, -1.2, 1.5, 1.85, 4.05, WOOD, 20 + k)          # walls of upright boards
    for a, b, m in ((-1.75, -.95, GLASS), (-.35, .40, DOOR), (1.05, 1.85, GLASS)): block(a, b, -1.26, -1.2, 1.9 if m == DOOR else 2.65, 3.6 if m == DOOR else 3.45, m, 1)
    for k in range(6): beam(at((-2.6 + k * 1.04, -2.45, 1.8)), at((-2.6 + k * 1.04, -2.45, 2.6)), .045, WOOD, 30)
    beam(at((-2.65, -2.45, 2.62)), at((2.65, -2.45, 2.62)), .05, WOOD, 31)
    for k in range(10):                                                                                # roof: a turf slab sagging a little
        a, b = -2.95 + k * .59, -2.95 + (k + 1) * .59; sag = lambda q: -.14 * np.cos(q / 2.95 * np.pi / 2)
        for y0, z0, y1, z1 in ((-2.3, 3.75, .15, 5.2), (.15, 5.2, 2.0, 3.9)):
            p = [(a, y0, z0 + sag(a)), (b, y0, z0 + sag(b)), (b, y1, z1 + sag(b)), (a, y1, z1 + sag(a))]
            add([at(q) for q in p] + [at((q[0], q[1], q[2] + .26)) for q in p], [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7], [3, 2, 1, 0]], ROOF, k)
    block(1.35, 1.75, .2, .6, 4.6, 6.0, STONE, 4)
    for q in (-.35, .15): beam(at((q + .1, -3.6, -.25)), at((q + .1, -2.5, 1.8)), .05, WOOD, 32)
    for k in range(6): beam(at((-.28, -3.5 + k * .19, -.05 + k * .35)), at((.28, -3.5 + k * .19, -.05 + k * .35)), .04, WOOD, 33)


def main():
    xs = np.concatenate([np.arange(-75, -16, 2.), np.arange(-16, 16, .35), np.arange(16, 95, 1.2)]); ys = np.concatenate([np.arange(3, 26, .3), np.arange(26, 92, .8)])
    gx, gy = np.meshgrid(xs, ys); gz = land(gx, gy); n = len(xs)
    add(np.stack([gx, gy, gz], -1).reshape(-1, 3), [[j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i] for j in range(len(ys) - 1) for i in range(n - 1)], TURF, 0)
    R = np.random.default_rng(4); n1, n2 = field(11, 14), field(12, 5)
    rim = lambda x: np.interp(x, [17, 20, 23, 27, 33, 43, 56, 69, 90], [-19, -12, 1, 11, 16, 20.5, 23.5, 26, 27])
    front = lambda x: np.interp(x, [17, 30, 50, 70, 90], [146, 139, 130, 122, 116])
    for cid, (c, p) in enumerate(cells(16, 92, 112, 172, 2.1, .14, 13)):
        x, y = c; s = y - front(x) + 3.2 * n1(x, y) + 1.2 * n2(x, y)
        if s < -2.5: continue
        h = rim(x) + 1.1 * n2(x, y) + R.normal(0, .4)
        if s < 0: h = -22 + (h + 22) * np.clip(.12 + .10 * n2(x, y) + R.normal(0, .05), .03, .4)
        elif s < 2.4: h = -22 + (h + 22) * np.clip(.55 + .2 * n2(x, y) + R.normal(0, .07), .2, .95)
        elif s < 4.8: h = -22 + (h + 22) * np.clip(.88 + .10 * n2(x, y) + R.normal(0, .03), .6, 1.)
        z = -23.
        while z < h:
            z1 = min(z + R.uniform(2, 4.5), h)
            if h - z1 < .7: z1 = h
            prism(p + R.normal(0, .05, 2), z, z1, ROCK, cid + 1, R.normal(0, .06, 2) if z1 == h else (0, 0), R.uniform(.94, 1.)); z = z1
    for k in range(5):                                                                                # stacks at the foot of the cliffs
        x, y = 15.5 - k * 1.7 + R.normal(0, .5), 138 + R.normal(0, 3); boulder(x, y, -22, 2.2 - k * .3, 2, [6.5, 3.2, 4.4, 2, 1.4][k], ROCK, 9000 + k, 800 + k, .3)
    tree(); house()
    # the wall, with a gap where the way goes through
    line = np.array([(13.5, 19.5), (12.4, 25), (12.2, 31), (13.0, 38), (14.4, 46), (17.2, 54)]); t = np.linspace(0, 5, 420); wx, wy = np.interp(t, range(6), line[:, 0]), np.interp(t, range(6), line[:, 1])
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(wx), np.diff(wy)))]); q, k = 0., 0
    while q < d[-1]:
        x, y = np.interp(q, d, wx), np.interp(q, d, wy); g = float(land(x, y))
        if not 13.5 < q < 15.6:
            for lay in range(3 if R.random() < .8 else 2): w = R.uniform(.22, .34); boulder(x + R.normal(0, .05), y + R.normal(0, .1), g + .12 + lay * .27, w, w * 1.15, .18, STONE, 600 + k, 1000 + k, .18, (9, 6)); k += 1
        q += .46
    for k in range(9):                                                                                # stones in the grass
        x, y = R.uniform(-9, 9), R.uniform(16, 40); w = R.uniform(.15, .4); boulder(x, y, float(land(x, y)) + w * .2, w * 1.3, w, w * .7, STONE, 2000 + k, 2000 + k, .2, (12, 8))
    bx, by = -1.55, 13.4; g = float(land(bx, by))                                                      # a plank to sit on, facing the sea
    for k in (-.62, .62): box(bx + k - .07, bx + k + .07, by - .15, by + .15, g - .1, g + .40, SEAT, 1)
    box(bx - .85, bx + .85, by - .20, by + .20, g + .40, g + .47, SEAT, 2)
    save(here / 'place.npz', CAM)


if __name__ == '__main__': main()
