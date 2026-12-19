"""Coast in 256 colours: the falls.

Paints ONE still picture of slot numbers (640x400, one byte a pixel) and the 256-colour palette for each hour.
Nothing in the picture ever moves: the page only rotates and swaps the colours.
The shapes and the sunlight come from a small sculpted place (sculpt/place.py, trace.py), the order the water's colours
run in from drops let fall over it (sculpt/water.py). Every rock dot knows which sun can reach it: the morning's, the
evening's, both or neither, so the light moves across the cliff though no dot does.
Five things are painted in that wear their surroundings' colours until their own hour.
Build the page with: python build.py
"""
import pathlib

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, zoom

W, H = 640, 400
Y, X = np.mgrid[0:H, 0:W]
here = pathlib.Path(__file__).parent
FORM, WATER = np.load(here / 'sculpt/form.npz'), np.load(here / 'sculpt/water.npz')
M, CID, P3, N3, SUN, SKYL = (FORM[k] for k in ('M', 'C', 'P', 'N', 'L', 'A'))
ROCK, STEP, LEDGE, WALL, ROOF, CHIM, DOOR, GLASS, FRAME, POOL, CAVE, TALUS, FENCE = range(13)
CAM, F, HZ, CX = (0., -28., 9.), 600., 160., 320.
FOOT_X, FOOT_Y = 331, 258               # where the fall meets the pool


def project(x, y, z):
    d = y - CAM[1]
    return CX + F * (x - CAM[0]) / d, HZ - F * (z - CAM[2]) / d, d


# ---------------------------------------------------------------- slots
PHASES = [4, 8, 8, 8, 8, 1]                # aurora phases at each height of the sky: fewer where it is faint
NB = len(PHASES)
BAND = [sum(PHASES[:b]) for b in range(NB)]
SLOT, _n = {}, 0
for name, n in [
    ('sky', 37), ('star', 4), ('cloud', 5), ('far', 4),
    ('rockA', 5), ('rockB', 5), ('rockC', 5), ('rockS', 7),                        # the morning sun's, the evening's, both, neither
    ('cave', 7), ('stepA', 3), ('stepB', 3), ('stepS', 5),
    ('turf', 4), ('moss', 4), ('tree', 6), ('leaf', 7),
    ('win', 3), ('keep', 1), ('smoke', 5),
    ('fall', 8), ('fallD', 4), ('fallS', 8), ('fallSD', 4), ('run', 8), ('sheet', 4), ('mist', 6),
    ('deep', 5), ('ring', 6), ('mirror', 6), ('mirA', 2), ('mirB', 2),
    ('lamp', 8), ('glow', 4), ('fly', 6),
    ('bow', 5), ('bowF', 20), ('koi', 10), ('bird', 12), ('vein', 8),              # hidden until their hour
]:
    SLOT[name] = (_n, n)
    _n += n
USED = _n
assert USED <= 256, USED

I = np.zeros((H, W), np.uint8)
UNDER = np.zeros((H, W), np.uint8)      # what a hidden thing's pixel covers (for ghosts.py)

B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32
BAYER = np.tile(B4, (H // 4, W // 4))
is_ = lambda *names: np.any([(I >= SLOT[n][0]) & (I < sum(SLOT[n])) for n in names], 0)


def noise(sx, sy, seed, octaves=1):
    r = np.random.default_rng(seed)
    out = np.zeros((H, W))
    amp, tot = 1, 0
    for o in range(octaves):
        gx, gy = max(int(sx / 2**o), 1), max(int(sy / 2**o), 1)
        g = r.random((H // gy + 4, W // gx + 4))
        out += amp * zoom(g, (gy, gx), order=3)[:H, :W]
        tot += amp
        amp *= .5
    out /= tot
    return np.clip((out - out.mean()) / (out.std() * 4) + .5, 0, 1)


def level(shade, n, dither=.55):
    v = np.clip(shade, 0, .9999) * (n - 1)
    b = np.floor(v)
    return (b + ((v - b) > .5 + (BAYER - .5) * dither)).astype(int)


def put(mask, name, shade, dither=.55):
    s, n = SLOT[name]
    if np.ndim(shade) == 0:
        shade = np.full((H, W), float(shade))
    I[mask] = (s + level(shade, n, dither))[mask]


def px(x, y, name, lv):
    if 0 <= x < W and 0 <= y < H:
        s, n = SLOT[name]
        I[int(y), int(x)] = s + min(max(int(lv), 0), n - 1)


def prof(points, rough=0, seed=0):
    xs, ys = zip(*points)
    p = np.interp(np.arange(W), xs, ys)
    if rough:
        p = p + gaussian_filter(np.random.default_rng(seed).normal(0, 1, W), 5) * rough * 3
    return p


# ---------------------------------------------------------------- sky: 6 heights, up to 8 phases
def sky():
    s, _ = SLOT['sky']
    warp = 9 * np.sin(X / 74 + .6) + 5 * np.sin(X / 31)
    v = np.clip(np.clip((Y + warp * .6 - 8) / 130, 0, .999) * NB - .5, 0, NB - 1)
    band = np.clip(np.floor(v) + ((v % 1) > BAYER), 0, NB - 1).astype(int)
    # the phase: tall thin rays, leaning a little, gathered into curtains
    lean = X - (90 - Y) * .16
    fold = 2.6 * np.sin(lean / 61 + .4) + 1.5 * np.sin(lean / 27 + 1.3) + lean * .030
    ray = np.random.default_rng(5).normal(0, 1, W + 80)
    ray = gaussian_filter(ray, .9) * 1.5 + gaussian_filter(ray[::-1], 3) * 2.2
    phase = np.floor(fold + ray[np.clip(lean + 30, 0, W + 79).astype(int)] + (BAYER - .5) * .9).astype(int) % 8
    I[:] = s + np.array(BAND)[band] + phase * np.array(PHASES)[band] // 8
    r = np.random.default_rng(8)
    for _ in range(300):
        x, y = r.integers(0, W), int(r.random() ** 1.2 * 120)
        b = band[y, x]
        if b < 4:
            I[y, x] = SLOT['star'][0] + b
    cover = noise(80, 15, 21, 4) * .75 + noise(34, 8, 22, 3) * .25 - .30 * np.abs(Y - 74) / 80
    th = .555
    mask = cover > th + (BAYER - .5) * .035
    up = np.roll(cover, 4, 0)
    put(mask, 'cloud', .45 + (cover - up) * 5.5 + (cover - th) * 1.6, .9)
    # the country behind: two far ridges
    p = prof([(0, 70), (66, 84), (96, 96), (118, 92), (150, 106), (186, 98), (226, 118), (300, 130), (640, 130)], .9, 3)
    slope = np.gradient(gaussian_filter(noise(11, 22, 51, 3), 1.2), axis=1) * 22                              # ridges running down it, lit on one side
    put(Y > p[None, :], 'far', .72 - (Y - p[None, :]) / 70 + slope, .9)
    p = prof([(0, 112), (110, 120), (160, 130), (200, 124), (250, 130), (640, 140)], .9, 4)
    put(Y > p[None, :], 'far', .30 - (Y - p[None, :]) / 60 + (noise(7, 5, 52, 2) - .5) * .4, .8)


# ---------------------------------------------------------------- stone
rr = np.random.default_rng(17)
TONE = rr.normal(0, 1, 20000)[CID % 20000]                    # every column has its own tone
D3 = np.where(M >= 0, P3[..., 1] - CAM[1], 1e3)
NEXT = (CID != np.roll(CID, -1, 1)) & (M >= 0) & (np.roll(M, -1, 1) >= 0)
CRACK = NEXT & (np.abs(D3 - np.roll(D3, -1, 1)) < 1.6)        # the dark line between two columns that stand side by side
EDGE = (NEXT & (D3 < np.roll(D3, -1, 1) - .25)) | (np.roll(NEXT, 1, 1) & (D3 < np.roll(D3, 1, 1) - .25))   # an arris against what is behind
TOP = N3[..., 2] > .7


def stone():
    stain = noise(5, 30, 61, 2) - .5                                 # rain has streaked it
    grain = noise(3, 4, 62, 1) - .5
    joint = (np.abs(np.roll(N3[..., 2], 1, 0) - N3[..., 2]) > .4) & ~TOP
    wall = np.isin(M, (ROCK, TALUS, LEDGE, WALL, CHIM, FENCE, FRAME))
    nm, ne = (np.clip(N3 @ FORM['suns'][k], 0, 1) for k in (0, 1))
    m, e = SUN[..., 0] > .12 + BAYER * .76, SUN[..., 1] > .12 + BAYER * .76
    face = .22 * N3[..., 0] * np.where(X < 330, 1, -1)              # in shade, the side toward the open catches more sky
    shade = .10 + .82 * np.clip(SKYL * 1.55, 0, 1) ** 1.5 + face + .055 * TONE + .30 * stain + .16 * grain + np.where(TOP, .10, 0) - np.where(joint, .22, 0)
    shade = shade + np.where(EDGE & ~TOP, .10, 0)
    shade -= .16 * np.clip((Y - 205) / 50, 0, 1) * (P3[..., 2] < 3)
    sun = lambda q: -.04 + .92 * q + .10 * TONE + .62 * stain + .22 * grain - np.where(joint, .34, 0) + np.where(EDGE & ~TOP, .22, 0) - .42 * (1 - np.clip(SKYL * 1.7, 0, 1))
    stones = (M == WALL) | (M == CHIM) | (M == FENCE)                # laid stone, not columns
    a = np.floor(P3[..., 2] / .30)
    b = np.floor((P3[..., 0] + (a % 2) * .27 + .12 * np.sin(a * 5)) / (.52 + .10 * np.sin(a * 3.1)))
    laid = ((a * 37 + b * 101) % 17) / 17 - .5
    mortar = (a != np.roll(a, 1, 0)) | (b != np.roll(b, 1, 1))
    masonry = np.where(M == WALL, .24 + laid * .34 - np.where(mortar, .16, 0), np.where(M == CHIM, laid * .3 - .26, np.where(stones, laid * .25, 0)))   # limewashed
    put(wall & ~m & ~e, 'rockS', shade + masonry, .6)
    put(wall & m & ~e, 'rockA', sun(nm) + masonry, .6)
    put(wall & e & ~m, 'rockB', sun(ne) + masonry, .6)
    put(wall & m & e, 'rockC', sun(np.maximum(nm, ne)) + masonry, .6)
    dark = wall & CRACK & ~stones & ~TOP & (M != FRAME)
    I[dark & (noise(4, 14, 63, 2) > .30)] = SLOT['rockS'][0]
    # grass and moss where rain can lie
    lush = noise(16, 10, 64, 2)
    g = wall & TOP & ~stones & (P3[..., 2] > 2.2) & (lush > .34)
    put(g, 'moss', .30 + .5 * np.clip(SUN.max(-1), 0, 1) + (noise(3, 2, 65) - .5) * 1.2, .8)
    r = np.random.default_rng(66)
    for y, x in zip(*np.nonzero(g & ~np.roll(g, -1, 0))):            # and hangs over the edge a little
        if r.random() < .55:
            for k in range(1, int(r.integers(1, 5))):
                if y + k < H and wall[y + k, x]: px(x, y + k, 'moss', 1 if r.random() < .6 else 0)
    put((M == ROOF), 'turf', .42 + .9 * (noise(5, 2.4, 67, 2) - .5) + .30 * (noise(2, 2, 68) - .5) + .22 * N3[..., 2] + .10 * (190 - Y) / 20, .9)


def steps():
    it = M == STEP
    near = gaussian_filter((WATER['kind'] >= 2) * 1., 9)
    grain = noise(4, 2.5, 71, 2) - .5
    v = np.where(TOP, .62 + .22 * np.clip((332 - Y) / 60, -.6, 1), .14 + .16 * np.abs(N3[..., 0])) + .50 * (np.clip(SKYL * 1.4, 0, 1) - .6) + .06 * TONE + np.where(TOP, .22, .30) * grain
    v = v + np.where(TOP, .35 * near, .05 * near) + np.where(TOP & ~np.roll(TOP, -1, 0), .20, 0) + .10 * N3[..., 0]
    m, e = SUN[..., 0] > .12 + BAYER * .76, SUN[..., 1] > .12 + BAYER * .76
    put(it, 'stepS', v, .7)
    lit = np.where(TOP, .86, .18) + .16 * grain + .3 * np.abs(N3[..., 0])
    put(it & m, 'stepA', lit, .8)
    put(it & e & ~m, 'stepB', lit, .8)
    I[it & CRACK & ~TOP] = SLOT['stepS'][0]
    lush = noise(13, 5, 72, 2)                                       # moss, away from the water
    put(it & TOP & (lush > .66) & (near < .04), 'moss', .22 + (noise(3, 2, 73) - .5) * .9, .8)


def cave():
    """The mouth we look out of: almost black, its column ends catching light thrown up from the water."""
    it = M == CAVE
    out = .42 + .58 * np.exp(-np.hypot((X - 340) / 290, (Y - 200) / 230) ** 4)   # nearer the opening, more light
    inward = np.clip(-N3[..., 0] * np.sign(P3[..., 0]), 0, 1)
    v = (.10 + .42 * inward + .50 * np.clip(-N3[..., 2], 0, 1) + .62 * np.clip(N3[..., 2], 0, 1) + .10 * np.clip(-N3[..., 1], 0, 1)) * (.45 + .9 * np.clip(SKYL * 1.4, 0, 1)) * out
    v = v + .045 * TONE + .20 * (noise(4, 22, 81, 2) - .5) + .10 * (noise(3, 3, 82) - .5) + np.where(EDGE, .16, 0) * out
    put(it, 'cave', v, .6)
    I[it & CRACK] = SLOT['cave'][0]


# ---------------------------------------------------------------- water
def reach(k, p):
    """does this sun reach a point in the open? the same cliffs outside the picture as in trace.py"""
    s = FORM['suns'][k]
    side = 26. if k == 0 else -26.
    t = (side - p[..., 0]) / s[0]
    y, z = p[..., 1] + t * s[1], p[..., 2] + t * s[2]
    rag = np.convolve(np.random.default_rng(5).normal(0, 1, 400), np.hanning(17) / 3.2, 'same') + np.convolve(np.random.default_rng(6).normal(0, 1, 400), np.hanning(5) / 5, 'same')
    return np.clip((z - (25.5, 21.2)[k] - 1.1 * np.interp(y, np.arange(400) * .35 - 70, rag)) / 1.6 + .5, 0, 1)


def water():
    kind, when, tone = WATER['kind'], WATER['when'], WATER['tone']
    smooth = np.where(kind >= 2, median_filter(when, (5, 3)), median_filter(when, (3, 1)))
    when = np.where(np.abs(smooth - when) < .5, smooth, when)
    ph = np.floor(when * 26 + (BAYER - .5) * .8).astype(int) % 8
    air = kind == 1
    lit = np.maximum(reach(0, WATER['pos']), reach(1, WATER['pos'])) > .15 + BAYER * .7
    thin = tone + .30 * np.sin(X * .9 + 1.2 * np.sin(X * .23)) * np.clip((Y - 100) / 30, 0, 1) < .04 + (BAYER - .5) * .50
    for a, b, q in (('fall', 'fallD', lit), ('fallS', 'fallSD', ~lit)):
        I[air & q & ~thin] = (SLOT[a][0] + ph)[air & q & ~thin]
        I[air & q & thin] = (SLOT[b][0] + ph // 2)[air & q & thin]
    I[kind == 3] = (SLOT['run'][0] + ph)[kind == 3]
    I[kind == 2] = (SLOT['sheet'][0] + ph // 2)[kind == 2]
    land = (kind == 2) & (np.roll(kind, 1, 0) == 3)                  # it whitens where it lands
    I[land] = (SLOT['mist'][0] + (X // 2 + Y) % 6)[land]


def mist():
    """Spray as a thinning screen of dots, its phase running outward so the cycle makes it breathe."""
    s, n = SLOT['mist']
    puff, fine = noise(26, 14, 31, 3), noise(10, 6, 32, 2)
    d = np.hypot((X - FOOT_X) / 96, np.where(Y < FOOT_Y, (Y - FOOT_Y) / 40, (Y - FOOT_Y) / 15))
    dens = np.clip(1 - d, 0, 1) ** 1.2 * (.30 + 1.2 * puff) + .08 * (fine - .5)
    core = np.clip(1.10 - np.hypot((X - FOOT_X) / 58, (Y - FOOT_Y + 2) / np.where(Y < FOOT_Y - 2, 13, 7)), 0, 1) * (.7 + .8 * puff)
    base = np.clip(1 - np.hypot((X - FOOT_X) / 74, (Y - FOOT_Y + 2) / np.where(Y < FOOT_Y - 2, 22, 7)), 0, 1) ** .7 * (.25 + 1.2 * noise(13, 9, 33, 2))
    dens = np.maximum(np.maximum(dens * .85, core), base)
    m = (dens > BAYER * .92 + .04) & (M != CAVE) & (M != STEP)
    ph = d * 9 + fine * 7 + puff * 5 + (BAYER - .5) * 1.6
    I[m] = (s + np.floor(ph).astype(int) % n)[m]


def pool():
    it = (M == POOL)
    src = I.copy()
    sky0, skyn = SLOT['sky']
    calm = noise(60, 5, 45, 2)
    lum = np.zeros((H, W)); lit = np.zeros((H, W), int)
    for nm, q in (('rockS', 0), ('rockA', 1), ('rockB', 2), ('rockC', 3), ('moss', 0), ('tree', 0)):
        s, n = SLOT[nm]; k = (src >= s) & (src < s + n)
        lum = np.where(k, (src.astype(int) - s) / (n - 1), lum); lit = np.where(k, q, lit)
    lum = gaussian_filter(lum, (3, 2))
    solid = (M >= 0) & (M != POOL) & (M != CAVE)
    far = np.array([np.median(D3[200:262, x][solid[200:262, x]]) if np.any(solid[200:262, x]) else 55. for x in range(W)])
    far = np.clip(gaussian_filter(far, 3), 44, 60)
    for y, x in zip(*np.nonzero(it)):
        d0 = CAM[2] * F / (y + .5 - HZ)                              # how far the water is here, and what it would show if it were glass
        d = y - FOOT_Y
        sway = (.6 + max(d, 0) * .05) * (np.sin(y * .9 + np.sin(x / 41) * 1.6) + .5 * np.sin(y * 2.3 + x / 33))
        zz = max(far[x] - d0, 0) * CAM[2] / d0
        yy = int(np.clip(HZ - (zz - CAM[2]) * F / far[x] + 5 * np.sin(x / 26 + y * .8), 0, H - 1))
        xx = int(np.clip(x + sway, 0, W - 1))
        c, stroke = int(src[yy, xx]), (np.sin(y * 1.7) * .5 + np.sin(y * .63 + 1) * .5) * .55 + np.sin(x / 19 + y * 1.3) * .35 + (calm[y, x] - .5) * 1.1
        if SLOT['fall'][0] <= c < sum(SLOT['fallSD']) or SLOT['mist'][0] <= c < sum(SLOT['mist']):
            if stroke > .30: px(x, y, 'deep', 3)
            else: I[y, x] = SLOT['mirror'][0] + int(y * .9 + calm[y, x] * 14 + np.sin(x * .8) * 1.2 + 9) % 6
        elif lit[yy, xx] and stroke < .22:
            q = lit[yy, xx]
            px(x, y, 'mirA' if q == 1 or (q == 3 and (x + y) % 2) else 'mirB', int(lum[yy, xx] + stroke > .42))
        elif sky0 <= c < sky0 + skyn and stroke < .1: I[y, x] = c
        else: px(x, y, 'deep', int(np.clip((lum[yy, xx] * 1.2 - .05 - stroke * .4) * 4 + .5, 0, 4)))
    s, n = SLOT['ring']                                              # rings walking out from the foot of the fall
    d = np.hypot((X - FOOT_X) / 3.6, (Y - FOOT_Y - 2))
    ph = np.floor((d + noise(50, 4, 41, 2) * 9) * .62).astype(int) % n
    keep = it & (noise(24, 2, 42, 1) > .60 + np.clip(d / 260, 0, .24)) & (d < 100)
    I[keep] = (s + ph)[keep]
    rim = it & ~np.roll(it, 1, 0) | (it & ~np.roll(it, -1, 0))
    r = np.random.default_rng(12)
    for y, x in zip(*np.nonzero(rim)):
        if r.random() < .6: px(x, y, 'ring', int(x / 3) % n)
    # where the fall strikes, the pool is the same white water: it boils, spreads forward in tongues and thins to streaks
    d = Y - FOOT_Y + 2.
    u = (X - FOOT_X) / (62 + 1.5 * np.maximum(d, 0))
    tongue = 9 + 15 * noise(17, 60, 43, 2) * np.clip(1.25 - np.abs(u), 0, 1)
    white = np.clip(1.12 - np.maximum(d, 0) / tongue, 0, 1.12) * np.clip((1.12 - np.abs(u)) * 3, 0, 1) + .8 * (noise(13, 2, 44, 2) - .5) * np.clip(d / 4, 0, 1) * np.clip(2.2 - d / tongue * 1.6, 0, 1)
    m = it & (white > BAYER * .90 + .10) & (np.abs(u) < 1.1)
    s, n = SLOT['mist']
    I[m] = (s + np.floor(d * .50 + 5 * noise(11, 3, 46, 2) + (BAYER - .5) * 1.4).astype(int) % n)[m]
    # and before it leaves by the steps it begins to run
    over = WATER['kind'] >= 2
    lip = np.array([np.argmax(over[280:, x]) + 280 if over[280:310, x].any() else 0 for x in range(W)])
    cols = np.nonzero(lip)[0]
    if len(cols):
        a, b, top = cols.min(), cols.max(), int(np.median(lip[cols]))
        back = top - Y
        draw = np.clip(1 - back / 11, 0, 1) * np.clip(1.15 - np.abs(X - (a + b) / 2) / ((b - a) / 2 + back * 1.6 + 1), 0, .5) * 2
        s, n = SLOT['sheet']
        m = it & (draw * (.55 + .9 * noise(5, 4, 47, 2)) > BAYER * .95 + .04)
        I[m] = (s + np.floor(-back * .45 + 3 * noise(7, 5, 48) + (BAYER - .5)).astype(int) % n)[m]


# ---------------------------------------------------------------- leaves
def clump(cx, cy, rx, ry, name, light, seed, dash=(2, 4), dens=1., ragged=.22):
    """A dark mass with a ragged edge, then short flat dashes of light where it faces the sky."""
    r = np.random.default_rng(seed)
    n = SLOT[name][1]
    ph = r.uniform(0, 6.28, 4)
    for y in range(int(cy - ry * 1.4), int(cy + ry * 1.4) + 1):
        for x in range(int(cx - rx * 1.4), int(cx + rx * 1.4) + 1):
            u, v = (x - cx) / rx, (y - cy) / ry
            a = np.arctan2(v, u)
            e = 1 + ragged * (.5 * np.sin(5 * a + ph[0]) + .4 * np.sin(9 * a + ph[1]) + .5 * np.sin(17 * a + ph[2]))
            if u * u + v * v < e * e * r.uniform(.80, 1.05):
                px(x, y, name, 0 if v > -.1 or r.random() < .6 else 1)
    for _ in range(int(rx * ry * .62 * dens)):
        a, q = r.uniform(0, 6.28), np.sqrt(r.random()) * 1.06
        u, v = np.cos(a) * q, np.sin(a) * q
        z = np.sqrt(max(0, 1 - min(q, 1) ** 2))
        lit = light - .62 * v - .24 * u + .20 * z + r.normal(0, .13)
        lit += .24 * np.sin(u * rx / 3.1 + ph[3]) * np.cos(v * ry / 2.1 + ph[1])   # smaller pads inside the clump
        lv = int(np.clip(lit, 0, .999) * n)
        if lv < 1:
            continue
        x, y = int(cx + u * rx), int(cy + v * ry)
        L = int(r.integers(*dash))
        for i in range(L):
            px(x + i, y, name, lv)
        if L > 2 and lv > 1:
            px(x + 1, y + 1, name, lv - 2)


def drape(x0, x1, yfn, length, name, light, seed):
    """Ivy over a ledge: a bright lip of leaves, strands of uneven length falling below it into shadow."""
    r = np.random.default_rng(seed)
    n = SLOT[name][1]
    g = gaussian_filter(r.normal(0, 1, W + 40), 2.2)
    g /= np.abs(g).max()
    g2 = gaussian_filter(r.normal(0, 1, W + 40), 9)
    g2 /= np.abs(g2).max()
    for x in range(x0, x1):
        e = min(x - x0, x1 - x) / max(1, (x1 - x0) * .3)
        L = length * np.clip(.50 + .55 * g[x] + .45 * g2[x], .04, 1.4) * min(1, e + .12)
        y0 = yfn(x) - 1.5 - 2.5 * max(g2[x], 0)
        for k in range(int(L + 4)):
            f = k / (L + 4)
            if r.random() < .12 + .45 * f ** 2:
                continue
            px(x, y0 + k, name, 0 if f > .25 else 1)
    for _ in range(int((x1 - x0) * length * .20)):
        x = int(r.uniform(x0, x1))
        e = min(x - x0, x1 - x) / max(1, (x1 - x0) * .3)
        L = length * np.clip(.50 + .55 * g[x] + .45 * g2[x], .04, 1.4) * min(1, e + .12)
        f = r.random() ** 1.7
        lv = int(np.clip(light + .42 * (1 - f) - .25 * f + .28 * g[x] + r.normal(0, .12), 0, .999) * n)
        if lv < 1:
            continue
        for i in range(int(r.integers(1, 4))):
            px(x + i, yfn(min(x, W - 1)) - 2 + f * L, name, lv)


def trunk(x, y0, y1, lean, name, lv, thick=1):
    for y in range(int(min(y0, y1)), int(max(y0, y1))):
        t = (y1 - y) / max(1, (y1 - y0))
        for k in range(thick):
            px(int(x + lean * t * t) + k, y, name, lv)


def tree(x, base, h, spread, seed, name='tree', light=.40):
    """Wind-flattened crowns in shelves, as on Coast's rim."""
    r = np.random.default_rng(seed)
    lean = r.uniform(-.35, .35) * h
    trunk(x, base - h * .8, base + 4, lean, name, 0, 2 if h > 24 else 1)
    k = 2 + (h > 22) + (h > 34)
    for i in range(k):
        f = i / max(1, k - 1)
        cy = base - h * (.52 + .46 * f)
        cx = x + lean * (.6 + .4 * f) + r.uniform(-.5, .5) * spread * (1 - f) * 1.3
        rx = spread * (1 - .42 * f) * r.uniform(.75, 1.05)
        trunk(int((x + cx) / 2), cy, base - h * .3, (cx - x) * .5, name, 0)
        clump(cx, cy, rx, max(3, rx * .36), name, light + .10 * f, seed * 13 + i)


def leaf(cx, cy, L, ang, lv):
    """One broad leaf: lit half, shaded half, rib, and a hard highlight along its upper edge."""
    ca, sa = np.cos(ang), np.sin(ang)
    R = int(L) + 2
    for y in range(int(cy) - R, int(cy) + R + 1):
        for x in range(int(cx) - R, int(cx) + R + 1):
            dx, dy = x - cx, (y - cy) * 1.25
            u, v = (dx * ca + dy * sa) / L, (-dx * sa + dy * ca)
            if not 0 <= u <= 1:
                continue
            w = L * .31 * np.sin(np.pi * min(1, u ** .62)) ** .95
            up = -v * np.sign(ca)
            if abs(v) > w + 1:
                continue
            if abs(v) > w:                           # its own thin shadow parts it from the leaf below
                if up < 0: px(x, y, 'leaf', 0)
                continue
            q = lv + (1 if up > 0 else 0)
            if abs(v) < .5 and .08 < u < .85: q = lv - 1
            if up > w - 1.2 and .10 < u < .80: q = lv + 2
            if up < -w + 1.2: q = lv - 1
            px(x, y, 'leaf', max(q, 0))


def leaves(field, count, size, lv, seed, hang=.5, gap=0.):
    r = np.random.default_rng(seed)
    f = np.cumsum(np.clip(field, 0, None).ravel())
    f = f / f[-1]
    pts = []
    for _ in range(count * (6 if gap else 1)):
        y, x = np.unravel_index(np.searchsorted(f, r.random()), (H, W))
        if gap and any((x - a) ** 2 + (2.1 * (y - b)) ** 2 < gap * gap for b, a in pts):
            continue
        pts.append((y, x))
        if len(pts) >= count:
            break
    for y, x in sorted(pts, key=lambda p: p[0]):
        a = hang * r.uniform(.2, 1.4) if r.random() < .5 else np.pi - hang * r.uniform(.2, 1.4)
        leaf(x, y, r.uniform(*size), a, lv + int(r.random() < .3))


def glow_on(cx, base, w, h, seed):
    """the lantern's light on the water running past it"""
    r = np.random.default_rng(seed)
    wet = is_('sheet', 'run', 'deep', 'ring', 'mirror', 'mirA', 'mirB')
    for d in range(1, int(h * 1.9)):
        half = w * .62 * (1 - d / (h * 2.4))
        for x in range(int(cx - half), int(cx + half) + 1):
            if 0 <= x < W and base + d < H and wet[base + d, x] and r.random() < .80 - .62 * d / (h * 1.9):
                px(x, base + d, 'glow', (d + int(r.random() < .3)) % 4)


def lantern(cx, base, w, h, seed):
    """Coast's paper lanterns on the water: dark posts and foot, the candle level brightest."""
    x0 = cx - w // 2
    for y in range(h):
        bow = 1 if 2 < y < h - 3 and w > 8 else 0
        for x in range(-bow, w + bow):
            u, v = abs((x - (w - 1) / 2) / (w / 2)), y / (h - 1)
            lv = 2 + int(np.clip(1.0 - .75 * abs(v - .64) - .36 * u * u, 0, .99) * 6)
            if y in (0, h - 1): lv = 1
            if (x in (0, w - 1) and w > 6) or (w > 12 and x == w // 2 and y % 4 != 3): lv = max(1, lv - 3)
            px(x0 + x, base - h + y, 'lamp', lv)
    for x in range(-1, w + 1): px(x0 + x, base, 'lamp', 0)
    for x in range(2, w - 2): px(x0 + x, base - h - 1, 'lamp', 1)
    glow_on(cx, base, w, h, seed)


def house():
    """Placed dot by dot over the sculpted walls: panes, the door, the lamps by the gate, smoke."""
    s, n = SLOT['win']
    for i in range(3):
        ys, xs = np.nonzero((M == GLASS) & (CID == i))
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        for y, x in zip(ys, xs): I[y, x] = s + (1 if i == 1 else min(int((y - y0) / max(y1 - y0, 1) * 2.99), 2))      # the middle one is a single colour: someone hides in it
        xm = (x0 + x1 + 1) // 2
        if i != 1:
            for y in range(y0, y1 + 1): px(xm, y, 'rockS', 0)
            for x in range(x0, x1 + 1): px(x, (y0 + y1) // 2, 'rockS', 0)
        else:
            KEEP.append((x0, x1, y0, y1))
        for x in range(x0 - 1, x1 + 2): px(x, y1 + 2, 'moss', 1 + (x % 3 == 0)); px(x, y1 + 1, 'rockS', 1)     # something planted under the sill
    ys, xs = np.nonzero(M == DOOR)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    for y, x in zip(ys, xs): px(x, y, 'lamp', 0 if (x - x0) % 3 == 2 or y == y0 else 1)
    px(x1 - 1, (y0 + y1) // 2 + 1, 'lamp', 5)
    for dx, up in ((-5, 13), (x1 - x0 + 5, 13)):                     # a lamp either side of the door
        for k in range(3):
            for q in range(2): px(x0 + dx + q, y1 - up + k, 'lamp', (3, 7, 5)[k])
    for i in (0, 2):                                                 # shutters, folded back
        ys, xs = np.nonzero((M == GLASS) & (CID == i))
        for y in range(ys.min() - 1, ys.max() + 2):
            for x, lv in ((xs.min() - 4, 1), (xs.min() - 3, 0), (xs.max() + 3, 1), (xs.max() + 4, 0)):
                if M[y, x] == WALL: px(x, y, 'lamp', 0 if (y - ys.min()) % 3 == 2 else lv)
    wy, wx = np.nonzero(M == WALL)
    right, foot = wx.max(), wy.max()
    for x in range(wx.min(), right + 1):                              # the roof's shadow on the wall
        col = wy[wx == x]
        if len(col):
            for k in range(3):
                if M[col.min() + k, x] == WALL and (k < 2 or x % 2): px(x, col.min() + k, 'rockS', 1)
    for row in range(3):                                             # split logs against the end wall
        for k in range(5 - row):
            x, y = right - 13 + row + k * 3, foot - 2 - row * 3
            for dx, dy, lv in ((0, 0, 1), (1, 0, 1), (0, 1, 0), (1, 1, 0)): px(x + dx, y + dy, 'lamp', lv)
    for x in range(right, right + 25):                               # washing on a line
        q = (x - right) / 24
        px(x, 184 + 10 * q * (1 - q) + 2 * q, 'rockS', 0)
    for x0, w, h in ((right + 3, 4, 7), (right + 9, 5, 5), (right + 16, 3, 8)):
        for x in range(x0, x0 + w):
            q = (x - right) / 24
            for k in range(h): px(x, 185 + 10 * q * (1 - q) + 2 * q + k, 'cloud', 4 if (x - x0) % 3 else 2)
    for y in range(183, 203): px(right + 25, y, 'lamp', 0)
    # the eave drips grass
    r = np.random.default_rng(91)
    roof = M == ROOF
    for y, x in zip(*np.nonzero(roof & ~np.roll(roof, -1, 0))):
        for k in range(int(r.integers(0, 3))): px(x, y + k, 'turf', 1 if k else 2)
    for y, x in zip(*np.nonzero(roof & ~np.roll(roof, 1, 0))):
        if r.random() < .7: px(x, y, 'turf', 3)
        if r.random() < .35: px(x, y - 1, 'turf', 2)
    # smoke: five slots taking turns up a wandering column
    ys, xs = np.nonzero(M == CHIM)
    cx, top = int(np.median(xs[ys == ys.min()])), ys.min()
    s, n = SLOT['smoke']
    for k in range(84):
        q = k / 84
        x, w = cx + 7 * np.sin(k / 10) * q ** .7 - 20 * q * q, .9 + 4.2 * q
        for j in range(int(-w), int(w) + 1):
            y = top - 1 - k
            if 0 <= y and r.random() < 1.05 - .55 * q - .08 * abs(j) and BAYER[y, int(x + j)] > .50 * q: I[y, int(x + j)] = s + (k // 2 + abs(j)) % n


KEEP = []


def keeper():
    """Someone at the middle window."""
    x0, x1, y0, y1 = KEEP[0]
    c = (x0 + x1) // 2 + 1
    for y in range(y1 - 8, y1 + 1):                                  # a head, a neck, shoulders, leaning on the sill
        k = y - (y1 - 8)
        a, b = ((0, 1), (-1, 2), (-1, 2), (-1, 2), (0, 1), (-2, 3), (-3, 4), (-3, 4), (-4, 4))[k]
        for x in range(c + a, c + b):
            if SLOT['win'][0] <= I[y, x] < sum(SLOT['win']): I[y, x] = SLOT['keep'][0]


def fireflies():
    """Each firefly owns a hidden track of 6 pixels. Few slots are lit, so the light walks the track."""
    r = np.random.default_rng(77)
    s, n = SLOT['fly']
    made = 0
    for _ in range(9000):
        if made >= 34: break
        x, y, a, o = r.uniform(4, W - 4), r.uniform(120, 396), r.uniform(0, 6.28), int(r.integers(n))
        pts = []
        for k in range(n):
            pts.append((int(x), int(y))); a += r.normal(0, .5); x += np.cos(a) * 2.1; y += np.sin(a) * 1.3
        ok = [0 <= p[0] < W and 0 <= p[1] < H and int(I[p[1], p[0]]) == SLOT['leaf'][0] for p in pts]
        if sum(ok) < n - 1: continue
        for k, p in enumerate(pts):
            if ok[k]: I[p[1], p[0]] = s + (k + o) % n
        made += 1


def vines():
    """Strands of leaves let down over the near columns: thick where they start, single leaves at the tip."""
    r = np.random.default_rng(611)
    for x0, y0, L, wide in [(8, 40, 190, 11), (30, 92, 120, 8), (52, 16, 96, 8), (22, 232, 84, 10), (74, 214, 92, 7), (96, 236, 60, 6), (632, 60, 150, 9), (606, 22, 74, 7), (618, 128, 88, 7)]:
        for k in range(int(L * wide / 11)):
            f = r.random() ** 1.35
            y = y0 + f * L
            half = wide * (1 - f) ** .6 + 1
            x = x0 + 3 * np.sin(y / 17 + x0) + r.normal(0, .5) * half
            if not (0 <= int(x) < W and 0 <= int(y) < H) or M[int(y), int(x)] != CAVE: continue
            side = r.random() < .5
            lv = int(np.clip(1.1 + 1.5 * np.sin(y / 11 + x0) + r.normal(0, .7) - 1.2 * f + .8 * (x > x0) * (x0 < 320) + .8 * (x < x0) * (x0 > 320), 0, 4))
            leaf(x, y, r.uniform(4, 7.5), (.9 if side else np.pi - .9) + r.normal(0, .3), lv)


# ---------------------------------------------------------------- hidden until their hour
def hidden(thing):
    before = I.copy()
    thing()
    m = I != before
    old = before[m]
    v = SLOT['vein']
    UNDER[m] = np.where((old >= v[0]) & (old < v[0] + v[1]), UNDER[m], old)


def veins():
    """Light in the stone: the cracks between columns, down which a glow can run."""
    s, n = SLOT['vein']
    r = np.random.default_rng(142)
    where = noise(60, 60, 141, 2)
    for x in range(W):
        run, o = [], int(r.integers(n))
        for y in range(H + 1):
            if y < H and I[y, x] == SLOT['rockS'][0] and CRACK[y, x] and where[y, x] > .36 and M[y, x] in (ROCK, TALUS, LEDGE): run.append(y)
            elif run and (y == H or y - run[-1] > 3):
                if len(run) > 10:
                    for q in run: I[q, x] = s + int(q * .105 + o) % n
                run = []


BOW = (340, 270, 66)


def make_room():
    """The bow needs one exact colour of rock and one kind of water behind every dot. Its dots are the even squares of the
    checkerboard, so in a soft patch round it the even squares are evened out; the odd squares keep the rock and the strands."""
    cx, cy, rad = BOW
    soft = (noise(26, 26, 161, 2) - .5) * .12 + (BAYER - .5) * .14
    even = (np.hypot(X - cx, Y - cy) / (rad + 12) + soft < 1) & ((X + Y) % 2 == 0) & (Y < cy)
    I[even & is_('rockS')] = SLOT['rockS'][0] + 1
    for a, k in (('fall', 1), ('fallD', 2), ('fallSD', 2)):
        q = even & is_(a)
        I[q] = SLOT['fallS'][0] + (I[q] - SLOT[a][0]) * k


def rainbow():
    """A bow in the spray, dotted: across the front of the fall in moving colours, over the stone in still ones."""
    cx, cy, rad = BOW
    d = np.hypot(X - cx, Y - cy)
    f = SLOT['fallS'][0]
    stone_, wet = I == SLOT['rockS'][0] + 1, is_('fallS')
    for k in range(5):
        band = (d >= rad - 2.3 - k * 2.3) & (d < rad - k * 2.3) & (Y < cy - 4) & ((X + Y) % 2 == 0)
        I[band & stone_] = SLOT['bow'][0] + k
        q = band & wet
        I[q] = (SLOT['bowF'][0] + k * 4 + (I.astype(int) - f) // 2)[q]


KOI = (296, 288)


def calm_water():
    """A quiet patch of nearly one colour, where the koi can hide. Surface strokes still cross it."""
    cx, cy = KOI
    quiet = np.hypot((X - cx) / 96, (Y - cy) / 15) + (noise(40, 4, 151, 2) - .5) * .5
    q = (M == POOL) & (quiet < 1) & is_('deep', 'sky', 'star', 'cloud', 'mirA', 'mirB')
    bright = noise(20, 1.6, 152) > .70
    I[q & ~bright] = SLOT['deep'][0] + 1


def koi():
    """Two rings of fish under the water. Ten slots along the ring: four are fish, six are water."""
    s, n = SLOT['koi']
    dp = SLOT['deep'][0]
    for cx, cy, rx, ry, way, o in [(KOI[0], KOI[1], 76, 10, 1, 0), (KOI[0] - 6, KOI[1] - 1, 42, 5, -1, 5)]:
        last, dist = None, 0.
        for a in np.linspace(0, 2 * np.pi, 4000, endpoint=False):
            x = cx + rx * np.cos(a) + 1.5 * np.sin(a * 9)
            y = cy + ry * np.sin(a) + .6 * np.sin(a * 7)
            if last: dist += np.hypot(x - last[0], (y - last[1]) * 1.3)
            last = (x, y)
            k = int(way * dist / 2.2 + o) % n
            for w in range(0, 2):
                xx, yy = int(round(x)), int(round(y + w))
                if 0 <= xx < W and 0 <= yy < H and I[yy, xx] == dp + 1: I[yy, xx] = s + k


WINGS = {'up': [(-5, -4), (-4, -3), (-3, -2), (-2, -1), (-1, 0), (0, 0), (1, 0), (2, -1), (3, -2), (4, -3), (5, -4), (-3, -3), (3, -3), (-2, -2), (2, -2), (0, 1)],
         'flat': [(-5, 0), (-4, -1), (-3, -1), (-2, -1), (-1, 0), (0, 0), (1, 0), (2, -1), (3, -1), (4, -1), (5, 0), (0, 1), (-1, -1), (1, -1)],
         'down': [(-5, 3), (-4, 2), (-3, 1), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (5, 3), (-3, 0), (3, 0), (0, 1)]}


def birds():
    """A flock, drawn once at every place it will ever be, at one height of the sky. A bird's pixels keep the aurora they
    cover (in four phases), so at night the rays run through them and nothing shows."""
    s, n = SLOT['bird']
    b = 1
    lo = SLOT['sky'][0] + BAND[b]
    for i in range(0, 34):
        x, k = 100 + i * 15, i % 3
        if not 6 <= x < W - 6: continue
        warp = 9 * np.sin(x / 74 + .6) + 5 * np.sin(x / 31)
        y = int(round((b + 1) * 130 / NB + 8 - warp * .6 + 3 * np.sin(i * 2.1)))
        for u, v in WINGS[['up', 'flat', 'down'][k]]:
            if 0 <= y + v < H and lo <= I[y + v, x + u] < lo + 8:
                I[y + v, x + u] = s + k * 4 + (int(I[y + v, x + u]) - lo) // 2


# ---------------------------------------------------------------- the picture, back to front
def paint():
    KEEP.clear(); LAMPS.clear()
    sky()
    stone()
    rim = np.array([np.argmax(M[:, x] == ROCK) if np.any(M[:, x] == ROCK) else H for x in range(W)])
    for x, h, sp, sd in [(122, 20, 13, 1), (146, 30, 20, 2), (176, 18, 12, 3), (206, 26, 17, 4), (232, 14, 9, 5), (258, 22, 14, 6),
                         (392, 20, 13, 7), (414, 30, 19, 8), (440, 20, 13, 9), (470, 26, 17, 10), (500, 22, 15, 11)]:
        if rim[x] < 200: tree(x, rim[x] + 3, h, sp, 200 + sd)
    at = lambda dy=0, w=9: (lambda x: rim[min(int(x + 3 * np.sin(x // 17)) // w * w + w // 2, W - 1)] + dy)
    for x0, x1, L, sd in [(128, 168, 20, 1), (196, 226, 26, 2), (244, 276, 20, 3), (384, 408, 24, 4), (424, 462, 22, 5), (476, 520, 26, 6)]:
        drape(x0, x1, at(), L, 'tree', .34, 300 + sd)
    hidden(veins)
    UNDER[is_('vein')] = SLOT['rockS'][0]
    water()
    house()
    u, v, _ = project(9.3, 20.4, 5.5)
    tree(int(u), int(v), 34, 17, 231)                                # one tree the wind has bent, by the gate
    for x, y, rx, ry, sd in [(556, 196, 13, 6, 1), (214, 250, 13, 6, 2), (186, 244, 14, 8, 3), (432, 262, 8, 4, 4), (540, 262, 15, 7, 5), (168, 262, 13, 7, 6)]:
        clump(x, y, rx, ry, 'tree', .34, 400 + sd)
    drape(462, 552, lambda x: 206 + 2 * np.sin(x / 7), 24, 'tree', .34, 331)
    mist()
    pool()
    steps()
    run = WATER['kind'] >= 2
    before = I.copy(); water(); I[~run] = before[~run]
    make_room()
    hidden(rainbow)
    calm_water()
    hidden(koi)
    for q, (y, off, w, h) in enumerate([(17.5, -6.2, 6, 8), (13.0, -1.9, 8, 10), (9.1, .2, 10, 13), (6.0, -.1, 14, 19)]):
        u, v, _ = project(PATH(y) + off, y, 0 if y > 10.6 else (y - 10.6) * .40 - .40)
        LAMPS.append((int(u), int(v))); lantern(int(u), int(v), w, h, q + 1)
    hidden(birds)
    hidden(keeper)
    cave()
    # what grows at the mouth
    low = np.array([(np.nonzero(M[:130, x] == CAVE)[0].max() if np.any(M[:130, x] == CAVE) else 0) for x in range(W)])
    for x0, x1, L, sd in [(112, 152, 44, 1), (160, 196, 26, 2), (214, 250, 30, 3), (290, 316, 16, 4), (396, 430, 22, 5), (452, 486, 34, 6), (520, 566, 40, 7)]:
        drape(x0, x1, lambda x: min(low[min(x, W - 1)], 96), L, 'leaf', .30, 500 + sd)
    shelf = (M == CAVE) & TOP & (Y > 130)                            # ivy on the broken tops of the near columns, hanging down their faces
    for k, (x0, x1) in enumerate([(0, 34), (28, 66), (60, 92), (88, 116), (596, 622), (616, 640)]):
        tops = [np.nonzero(shelf[:, x])[0] for x in range(x0, x1)]
        rows = [int(q.max()) for q in tops if len(q)]
        if rows:
            y = int(np.median(rows)); clump((x0 + x1) / 2, y - 1, (x1 - x0) * .50, 5, 'leaf', .34, 520 + k)
            drape(x0, x1, lambda q, y=y: y, 46 + 14 * (k % 3), 'leaf', .30, 540 + k)
    vines()
    ey = prof([(0, 300), (40, 318), (90, 330), (128, 352), (170, 380), (200, 404), (640, 404)])[None, :] + (noise(24, 18, 94, 2) - .5) * 26
    ex = prof([(0, 404), (470, 404), (510, 388), (548, 366), (590, 352), (640, 330)])[None, :] + (noise(24, 18, 95, 2) - .5) * 24
    under, right = (Y - ey) * 1., (Y - ex) * 1.
    I[(under > 8) | (right > 8)] = SLOT['leaf'][0]
    hl = noise(50, 38, 93, 2)
    for f, sd in ((under, 26), (right, 36)):
        leaves((f > 1) * 1., 330, (6, 11), 0, sd, .75)
        leaves((f > 1) * np.clip(hl[:, ::-1] - .34, 0, None), 120, (8, 13), 1, sd + 1, .70, gap=9)
        leaves(((f > -3) & (f < 14)) * 1., 46, (8, 13), 2, sd + 2, .70, gap=11)
        leaves((f > 2) * np.clip(hl[:, ::-1] - .46, 0, None), 44, (9, 15), 3, sd + 3, .62, gap=12)
        leaves((f > 2) * np.clip(hl[:, ::-1] - .56, 0, None), 22, (10, 16), 4, sd + 4, .55, gap=15)
    fireflies()
    return I


PATH = lambda y: 1.4 - 2.3 * np.sin((10 - y) / 3.1) - .06 * (10 - y)       # the water's way down the steps, as in sculpt/place.py
LAMPS = []


# ---------------------------------------------------------------- light: one set of numbers an hour
def hx(s): return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)]) / 255
def lin(c): return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def mix(a, b, t): return a * (1 - t) + b * t


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def ramp(stops, n):
    c = np.array([hx(s) for s in stops])
    t = np.linspace(0, len(stops) - 1, n)
    return np.stack([np.interp(t, np.arange(len(stops)), c[:, k]) for k in range(3)], 1)


# amb = the sky's fill; A = the evening sun; B = the morning sun
HOURS = [
    dict(t=0.0, name='Midnight', sky=['060a20', '0a1434', '12284c', '1d4058'], amb='1c2c58', A='2c6a78', B='22406e', haze='14304a',
         cloud=['09122a', '0f2040', '1a3656'], deep=['03060f', '06101f', '0a1a2e', '102840', '173850'],
         fall=['14304e', '3a6c8e', '8cc4cc', 'd2f4ea'], aurora=1., star=1., lamp=1., fly=1.),
    dict(t=2.4, name='Deep midnight', sky=['04061a', '080d2a', '0e1a3c', '182c4e'], amb='161f48', A='1f4258', B='1c2c58', haze='102038',
         cloud=['070d22', '0c1834', '152a48'], deep=['02040c', '040a1a', '081424', '0c2034', '123044'],
         fall=['10263e', '2c5874', '74aeb8', 'c4ece4'], aurora=.5, star=1., lamp=1., fly=1.),
    dict(t=4.4, name='Before dawn', sky=['141638', '2a2a58', '5a4a7c', '9a7092'], amb='2c3060', A='3c3e70', B='6a5486', haze='4a4470',
         cloud=['1f1d42', '3c345f', '7c5a80'], deep=['06071a', '0c0e26', '161836', '25244a', '38325e'],
         fall=['26305a', '545c90', 'a49cc6', 'e4d6ee'], aurora=.28, star=.55, lamp=1., fly=.6),
    dict(t=6.4, name='Sunrise', sky=['4a5a9c', '9a82b4', 'f0a294', 'ffdc9a'], amb='4c4670', A='4a3c50', B='ffa65c', haze='e8a08c',
         cloud=['8c6494', 'f08a86', 'ffe2a8'], deep=['0e0f24', '1c1a36', '34284a', '583c5a', '8a5c68'],
         fall=['54508a', 'a884a4', 'f8c8ac', 'fff4dc'], aurora=0, star=0, lamp=.7, fly=0),
    dict(t=9.5, name='Morning', sky=['2a78d8', '4c9cec', '84c4f6', 'd0ecf8'], amb='4a668c', A='64585c', B='fff0c4', haze='a8ccdc',
         cloud=['9cc0e0', 'e0f0fa', 'ffffff'], deep=['06202c', '0c3240', '184a56', '2c6a70', '4c8c8a'],
         fall=['4c88a4', '94c4d0', 'dcf2f0', 'ffffff'], aurora=0, star=0, lamp=.1, fly=0),
    dict(t=14.0, name='Afternoon', sky=['1c68d4', '3c90ec', '74bcf8', 'bce4fa'], amb='46608a', A='fff0c8', B='6c5c5c', haze='9cc4da',
         cloud=['94b8dc', 'dcecf8', 'ffffff'], deep=['061e2c', '0a3040', '164856', '28686e', '468a88'],
         fall=['4884a0', '8ec0ce', 'd8f0ee', 'ffffff'], aurora=0, star=0, lamp=.1, fly=0),
    dict(t=17.8, name='Golden hour', sky=['3468b0', '74a0c8', 'e8cc9c', 'ffd878'], amb='4e5078', A='ffb450', B='8a4e48', haze='f0bc80',
         cloud=['a88a9c', 'f8c08c', 'fff0b8'], deep=['0c1826', '182a38', '303f48', '5c5a50', '947c58'],
         fall=['5a7090', 'a8a4a0', 'f8dca8', 'fff8dc'], aurora=0, star=0, lamp=.45, fly=0),
    dict(t=19.4, name='Sunset', sky=['30306c', '74488c', 'e0607a', 'ffa860'], amb='443a6c', A='e87a54', B='5e3662', haze='c8607c',
         cloud=['5c3a74', 'e2566c', 'ffc070'], deep=['0c0a20', '1a1432', '321f46', '5c3258', '944a62'],
         fall=['443e78', '946092', 'f09a90', 'ffe4c0'], aurora=0, star=.12, lamp=.85, fly=.15),
    dict(t=21.0, name='Blue hour', sky=['0e1644', '1e3070', '3c5494', '7c7ca8'], amb='283868', A='485c94', B='343a70', haze='34487c',
         cloud=['18224e', '283a70', '5a5c92'], deep=['050a1c', '0a142c', '122242', '1e365c', '2e4a74'],
         fall=['203864', '4e70a0', '9cb8d8', 'e0ecf8'], aurora=.35, star=.6, lamp=1., fly=.8),
]


# the hour that is not on the clock: sunset's sky under the aurora, gold on one side of every column and sea-green on the other
EVERY = dict(t=0., name='Every hour at once', sky=['120c34', '3a2468', 'b04880', 'ffa46c'], amb='3c3a70', A='ffa050', B='2c9cae', haze='b05c84',
             cloud=['3c2a68', 'c85a88', 'ffcf86'], deep=['070818', '0e1430', '1c2450', '3a3268', '6c4878'],
             fall=['2c4c88', '7c9cc8', 'd8dce8', 'fffaec'], aurora=.95, star=1., lamp=1., fly=1.)


def palette(h, hidden=0.):
    """hidden: 0 = the hidden things wear their surroundings' colours, 1 = they show."""
    P = np.zeros((256, 3))

    def setr(name, cols):
        s, n = SLOT[name]
        assert len(cols) == n, (name, len(cols), n)
        P[s:s + n] = np.clip(cols, 0, 1)

    amb, A, B, haze = (lin(hx(h[k])) for k in ('amb', 'A', 'B', 'haze'))
    both = np.maximum(A, B) * .75 + np.minimum(A, B) * .25

    def lit(name, n, key, albedo, fog=0., lo=.16, fill=1.):
        s = np.linspace(0, 1, n)[:, None]
        a = lin(hx(albedo))
        if name.startswith('rock') and name != 'rockS': a = mix(a * np.array([.95, .78, .70]), lin(hx('e6c49c')), s ** 1.6)
        c = a * (amb * (lo + 1.05 * s) * 1.9 * fill + key * 1.95 * (.12 + .88 * s ** 1.15))
        setr(name, srgb(mix(c, haze, fog * (.35 + .65 * s))))

    sk, au, S0 = ramp(h['sky'], NB), h['aurora'], SLOT['sky'][0]
    ray = [0, .10, .34, .78, 1., .62, .26, .06]
    tall = [.40, .72, 1., .95, .55, .05]
    hue = ramp(['7a3cc8', '5a58d0', '2cc8a0', '40f0a0', '58e0a0', '206070'], NB)
    beam = lambda b, p, n: srgb(lin(sk[b]) + lin(hue[b]) * au * (np.mean(ray[p * 8 // n:(p + 1) * 8 // n]) if n > 1 else .3) * tall[b] * .85)
    for b in range(NB):
        for p in range(PHASES[b]): P[S0 + BAND[b] + p] = beam(b, p, PHASES[b])
    setr('star', np.array([mix(sk[b], hx('f4f6ff'), h['star'] * [.95, .6, .9, .5][b]) for b in range(4)]))
    setr('cloud', ramp(h['cloud'], 5))
    setr('far', np.array([mix(srgb(lin(hx('5c6c84')) * (amb * 2 + both * t)), hx(h['haze']), .55) for t in (.1, .3, .6, .95)]))
    # stone: what the sun of the hour can reach is warm, the rest keeps the sky's colour
    rock = 'b48a66'
    lit('rockA', 5, B, rock, .10); lit('rockB', 5, A, rock, .10); lit('rockC', 5, both, rock, .10)
    lit('rockS', 7, both * .035, '98868c', .12, .06)
    lit('stepS', 5, both * .03, '6c6874', .03, .05, .95); lit('stepA', 3, B, '8c7466', .02); lit('stepB', 3, A, '8c7466', .02)
    c = lin(hx('84789a')) * np.linspace(0, 1, 7)[:, None] ** 1.5 * (amb * 2.1 + both * .16)
    setr('cave', srgb(c + lin(hx('07060f')) * .8))
    lit('turf', 4, A * .9, '8aa840', .02); lit('moss', 4, both * .55, '86a03c', .06)
    lit('tree', 6, both * .62, '6d8a3c', .07, .05); s = np.linspace(0, 1, 7)[:, None]                                 # leaves: cool in the gaps, yellow where the light goes through them
    green = mix(lin(hx('1c5a4c')), lin(hx('8cc43c')), s ** .8)
    setr('leaf', srgb(green * (amb * (.03 + 1.5 * s ** 1.4) * 1.7 + both * 1.95 * (.02 + .80 * s ** 1.9))))
    L = h['lamp']
    glass = np.array([mix(srgb(amb * k), hx(c), np.clip(L * 1.15 - .1, 0, 1)) for k, c in ((.5, 'ffb64c'), (.35, 'ffd474'), (.25, 'ffa83c'))])
    setr('win', glass)
    grey = srgb(amb * .9 + both * .35)
    setr('smoke', np.array([mix(mix(grey, np.ones(3), .25), hx(h['haze']), q) for q in (.1, .25, .45, .6, .35)]))
    # falling bands: a long soft body, one bright crest, one dark gap
    w = np.array([.64, .80, .95, 1., .88, .74, .80, .62])
    R = ramp(h['fall'], 64)
    at = lambda q: R[(np.clip(np.asarray(q), 0, 1) * 63).astype(int)]
    cool = lambda c, k: mix(c, srgb(amb * 1.5), k)
    two = w.reshape(4, 2).mean(1)
    setr('fall', at(.10 + .92 * w ** 1.5)); setr('fallD', cool(at(two * .58), .18))
    body = cool(at(w * .66), .30); setr('fallS', body); setr('fallSD', cool(at(two * .44), .34))
    dp = ramp(h['deep'], 5)
    sheet = np.array([mix(dp[2], cool(at(q * .50), .25), .46 + .3 * (q - .7)) for q in two])
    setr('run', cool(at(w * w * .74), .26)); setr('sheet', sheet)
    setr('mist', cool(at(.76 + .18 * np.cos(np.arange(6) / 6 * 2 * np.pi)), .10))
    setr('deep', dp)
    setr('ring', np.array([mix(dp[2], mix(R[44], sk[4], .3), q * .75) for q in (0, .20, .75, 1, .4, .1)]))
    setr('mirror', np.array([mix(dp[3], at(.32 + .40 * (.5 + .5 * np.cos(i / 6 * 2 * np.pi))), .60) for i in range(6)]))
    for nm, src in (('mirA', 'rockA'), ('mirB', 'rockB')):
        q = P[SLOT[src][0]:sum(SLOT[src])]; setr(nm, np.array([mix(dp[2], q[2], .55), mix(dp[3], q[4], .62)]))
    day = ramp(['2a1c1a', '6a4a38', 'b08a66', 'ccaa80', 'dcc29a', 'e8d4b0', 'f2e4c8', 'faf0dc'], 8) * (.30 + .55 * srgb(amb + both * .5).max())
    fire = ramp(['1c0c0a', '6a2410', 'b8480e', 'e87414', 'fc9c2c', 'ffc054', 'ffe08c', 'fff6cc'], 8)
    setr('lamp', mix(day, fire, L))
    base = sheet.mean(0)
    setr('glow', np.array([mix(base, mix(hx('c8500c'), hx('ffc860'), q), L * (.30 + .6 * q)) for q in (1, .6, .35, .7)]))
    setr('fly', np.array([mix(P[SLOT['leaf'][0]], hx('e8ff70'), q * h['fly']) for q in (0, 0, 0, .35, 1., .4)]))
    # hidden things: first the colour that hides them, then the colour that shows them
    sl = lambda name, i: P[SLOT[name][0] + i]
    sun = np.clip(srgb(amb * 1.2 + both).max(), .45, 1)
    def hide(name, off, on, a):
        setr(name, np.array([mix(off, hx(c) * sun if name in ('bow', 'koi') else hx(c), q * hidden) for c, q in zip(on, a)]))
    hide('bow', sl('rockS', 1), ['ff6a70', 'ffb050', 'f8f080', '60e0a0', '8078ff'], [.80, .80, .78, .78, .80])
    # over the fall: each colour has four moving slots. Hidden, they run like the water; shown, the water runs through them.
    tint = ['ff5560', 'ff9c38', 'f4e850', '3cd88c', '7468ff']
    four = body.reshape(4, 2, 3).mean(1)
    lively = np.clip(body.mean(0) + (four - body.mean(0)) * (1.17 * body.std(0).mean() / four.std(0).mean()), 0, 1)     # four steps shimmer less than eight: make up for it
    setr('bowF', np.array([mix(lively[p], hx(c) * sun * (.62 + .42 * two[p]), .80 * hidden) for c in tint for p in range(4)]))
    hide('koi', sl('deep', 1), ['ff7a28'] * 6 + ['ff6a20', 'fff2e0', 'ff6a20', 'ffa060'], [0] * 5 + [.40, .95, .95, .95, .75])
    setr('bird', np.array([beam(1, p, 4) for k in range(3) for p in range(4)]))
    hide('vein', sl('rockS', 0), ['2fd8d0'] * 2 + ['7cfff0'] * 4 + ['2fd8d0'] * 2, [.12, .26, .60, 1., 1., .65, .32, .16])
    hide('keep', glass[1], ['2a1410'], [.92])
    return np.round(P * 255).astype(np.uint8)


# rotating ranges: first slot, how many, steps a second
SKY_SPEED = [round((.55 + .06 * (b % 3)) / 8, 4) for b in range(NB)]         # turns a second
CYCLES = [[SLOT['sky'][0] + BAND[b], PHASES[b], SKY_SPEED[b] * PHASES[b]] for b in range(NB - 1)] + [
    [*SLOT['fall'], 12], [*SLOT['fallD'], 6], [*SLOT['fallS'], 12], [*SLOT['fallSD'], 6], [*SLOT['run'], 10], [*SLOT['sheet'], 5],
    [*SLOT['mist'], 2.3], [*SLOT['ring'], 2.4], [*SLOT['mirror'], 6], [*SLOT['glow'], 2.8], [*SLOT['fly'], 2.0], [*SLOT['koi'], 4],
    [*SLOT['vein'], 4], [*SLOT['smoke'], 1.6]] + [
    [SLOT['bowF'][0] + k * 4, 4, 6] for k in range(5)] + [
    [SLOT['bird'][0] + k * 4, 4, SKY_SPEED[1] * 4] for k in range(3)]
# the flock: of its twelve slots, the four of one place at a time go dark
FLOCK = dict(s=SLOT['bird'][0], rows=1, places=3, phases=4, speed=3.4, dark=[42, 22, 54])
