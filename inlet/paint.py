"""Coast in 256 colours: the inlet, where the tide goes out.

One still picture of slot numbers and a palette for each hour, as for the falls. New here: the beach between the tide lines is
cut into 13 strips of five slots. A strip's dots are drawn once and mean two things: dry, they are ripple marks in the sand; wet,
they are waves. The tide is thirteen strips changing colours one after another (tide(), and the same sums in page.html).
The stepping stones and the footprints wear the live colour of the exact slot they cover.
"""
import pathlib
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here.parent))
from kit import *

FORM = np.load(here / 'form.npz')
M, CID, P3, N3, SUN, SKYL = (FORM[k] for k in ('M', 'C', 'P', 'N', 'L', 'A'))
ROCK, RUBBLE, ISLE, HULL, SHED, DOOR, GLASS, WOOD, GROUND, NEAR, HUT, SAIL = range(12)
CAM, F, HZ, CX = (0., 0., 7.), 600., 183., 320.
SUNX = 452                                # where on the horizon the sun goes down
NB, LOW = 8, 3                            # heights of the sky; the top three carry the aurora, the rest the glow round the sun
BANDS = 13
TABLE = [('sky', 12 + 5 * 4), ('star', 3), ('cloud', 5), ('sun', 4), ('far', 5),
         ('rockA', 5), ('rockB', 5), ('rockS', 7), ('near', 4), ('moss', 4), ('leaf', 6),
         ('woodS', 6), ('woodA', 4), ('woodB', 4), ('win', 2), ('lamp', 8), ('glow', 4),
         ('seaF', 6), ('seaN', 6), ('seaD', 4), ('glit', 6), ('surf', 6), ('band', BANDS * 5),
         ('sand', 7), ('sandA', 2), ('sandB', 2), ('river', 28),
         ('foot', 10), ('stone', 6)]
USED = slots(TABLE)
TOP = N3[..., 2] > .7
D3 = np.where(M >= 0, P3[..., 1], 1e3)
NEXT = (CID != np.roll(CID, -1, 1)) & (M >= 0) & (np.roll(M, -1, 1) >= 0)
CRACK = NEXT & (np.abs(D3 - np.roll(D3, -1, 1)) < 1.8)
EDGE = (NEXT & (D3 < np.roll(D3, -1, 1) - .3)) | (np.roll(NEXT, 1, 1) & (D3 < np.roll(D3, 1, 1) - .3))
TONE = np.random.default_rng(17).normal(0, 1, 20000)[CID % 20000]


def line(pts, seed=0, amp=0.):
    p = np.interp(np.arange(W), *zip(*pts))
    return p + gaussian_filter1d(np.random.default_rng(seed).normal(0, 1, W), 9) * amp * 4 if amp else p


def soft(pts, seed, amp): return gaussian_filter1d(line(pts), 22, mode='nearest') + line([(0, 0), (639, 0)], seed, amp)


LO = soft([(0, 212), (185, 222), (236, 238), (320, 247), (420, 256), (540, 261), (640, 260)], 71, .5)          # lowest water
HI = soft([(0, 222), (170, 238), (205, 254), (250, 276), (310, 302), (390, 326), (470, 334), (560, 328), (640, 314)], 72, 1.)   # highest
OPEN = (M == GROUND) | (M < 0)            # nothing standing there: sky, sea or sand
ALIAS = {}                                # hidden slot -> the slot whose live colour it wears
LAMPS = []


# ---------------------------------------------------------------- sky
def sky():
    s = SLOT['sky'][0]
    warp = 5 * np.sin(X / 80 + .6) + 3 * np.sin(X / 33)
    v = np.clip((Y + warp * .5 + 4) / 186 * NB - .5, 0, NB - 1)
    band = np.clip(np.floor(v) + ((v % 1) > BAYER), 0, NB - 1).astype(int)
    lean = X - (90 - Y) * .16
    ray = np.random.default_rng(15).normal(0, 1, W + 80)
    ray = gaussian_filter(ray, .9) * 1.5 + gaussian_filter(ray[::-1], 3) * 2.2
    fold = 2.6 * np.sin(lean / 71 + .4) + 1.5 * np.sin(lean / 29 + 1.3) + lean * .030
    ph = np.floor(fold + ray[np.clip(lean + 30, 0, W + 79).astype(int)] + (BAYER - .5) * .9).astype(int) % 4
    g = 3.6 * np.exp(-np.hypot((X - SUNX) / 190, (Y - 178) / 78) ** 1.5)
    g = np.clip(np.floor(g) + ((g % 1) > np.roll(BAYER, (1, 2), (0, 1))), 0, 3).astype(int)
    I[:] = np.where(band < LOW, s + band * 4 + ph, s + 12 + (band - LOW) * 4 + g)
    r = np.random.default_rng(8)
    for _ in range(330):
        x, y = r.integers(0, W), int(r.random() ** 1.2 * 150)
        if band[y, x] < 6: I[y, x] = SLOT['star'][0] + int(band[y, x] * 3 / 6)
    disc = np.hypot(X - SUNX, (Y - 170) * 1.02)
    low = np.clip(band, NB - 2, NB - 1)
    I[disc < 15] = (s + 12 + (low - LOW) * 4 + 3)[disc < 15]
    m = disc < 13.5                                                  # each dot of the sun keeps the height of sky it covers
    I[m] = (SLOT['sun'][0] + (low - NB + 2) * 2 + (disc < 10 + BAYER * 3))[m]
    cover = noise(96, 13, 31, 4) * .72 + noise(38, 7, 32, 3) * .28 - .34 * np.abs(Y - 92) / 90
    th = .545
    put((cover > th + (BAYER - .5) * .035) & (disc > 19), 'cloud', .42 + (cover - np.roll(cover, 4, 0)) * 5.5 + (cover - th) * 1.4, .9)
    # the country across the water, in two folds, and a low island far out
    for pts, sd, base, hgt in (([(0, 190), (470, 190), (500, 178), (545, 164), (575, 146), (612, 136), (640, 120)], 3, .70, 60),
                               ([(0, 190), (530, 190), (565, 181), (600, 172), (640, 163)], 4, .30, 30)):
        p = line(pts, sd, 1.1)
        slope = np.gradient(gaussian_filter(noise(13, 20, 50 + sd, 3), 1.2), axis=1) * 20
        put((Y > p[None, :]) & (Y < HZ), 'far', base - (Y - p[None, :]) / hgt * .5 + slope, .9)
    p = line([(0, 190), (330, 190), (336, 180), (350, 178), (362, 181), (372, 179), (385, 190), (640, 190)], 5, .2)
    put((Y > p[None, :]) & (Y < HZ), 'far', .55, .9)


# ---------------------------------------------------------------- water and sand
def sea():
    it = OPEN & (Y >= HZ) & (Y < LO[None, :] + 1)
    q = np.log(np.maximum(Y - HZ + 2., 1)) * 8.5
    wob = noise(54, 4, 41, 2) * 7 + noise(16, 2, 42) * 1.6
    ph = np.floor((q * .55 + wob + (BAYER - .5) * .10) * 6 / 2.2).astype(int) % 6
    near = np.clip((Y - 186) / 44, 0, 1) > .25 + .5 * noise(11, 2, 49, 2) + (BAYER - .5) * .1
    I[it] = np.where(near, SLOT['seaN'][0] + ph, SLOT['seaF'][0] + ph)[it]
    # what stands in it, upside down
    solid = np.isin(M, (ROCK, RUBBLE, ISLE, HUT))
    for x in range(W):
        rows = np.nonzero(solid[183:262, x])[0]
        if not len(rows): continue
        base = int(rows.max() + 183)
        for y in range(base + 1, min(int(LO[x]) + 1, H)):
            if not it[y, x]: continue
            yy, xx = int(2 * base - y - (y - base) * .6), int(np.clip(x + 2.2 * np.sin(y * 1.1 + x / 30), 0, W - 1))
            if yy > 0 and solid[yy, xx] and np.sin(y * 1.9 + x / 23) * .5 + wob[y, x] * .16 - .55 < .28: I[y, x] = SLOT['seaD'][0] + ph[y, x] % 4
    # the sun's road, or the moon's
    dash = noise(9, 1.2, 43) + .20 * (noise(30, 3, 44) - .5)
    road = np.exp(-((X - SUNX - 5 * np.sin(Y / 6)) / (9 + (Y - HZ) * .62)) ** 2)
    calm = 1 - np.exp(-np.hypot((X - 400) / 34, (Y - 236) / 30) ** 4)                             # leave the crossing clear
    m = it & (dash > 1.02 - .62 * road * calm - .10 * calm)
    I[m] = (SLOT['glit'][0] + (np.floor(dash * 31).astype(int) + X // 7 + Y * 2) % 6)[m]
    e = LO[None, :] - Y + 6.4 * (noise(34, 5, 45, 2) - .5)                                        # breakers on the bar
    k = np.floor((12 - e) * .5 + noise(60, 8, 46, 2) * 6).astype(int) % 6
    m = it & (e < 12) & (e > 0) & (noise(5, 2, 47) > .42) & (k < 3)
    I[m] = (SLOT['surf'][0] + k)[m]
    foot = np.zeros((H, W), bool)                                                                 # a white line round whatever stands in the sea
    for d in (1, 2, 3): foot |= np.roll(solid, d, 0) & it
    base = np.array([np.nonzero(solid[:, x])[0].max() if solid[:, x].any() else H for x in range(W)])
    for d in (-3, -2, -1, 1, 2, 3): foot |= np.roll(solid & (Y > base - 3), d, 1) & it              # only at the waterline, not up its sides
    foot &= (noise(6, 2, 48) > .40) & (X > 8) & (X < W - 8)
    I[foot] = (SLOT['surf'][0] + (X // 5 + Y) % 6)[foot]


BEACH = 13 * (Y - LO[None, :]) / np.maximum(HI - LO, 4)[None, :]      # how far up the beach, in strips


def strip_of():
    return np.floor(BEACH + (noise(46, 6, 51, 2) - .5) * 2.1 + (noise(9, 3, 52) - .5) * .5 + (BAYER - .5) * .5).astype(int)


def beach():
    ground = OPEN & (Y >= LO[None, :])
    k = strip_of()
    fine = BEACH * .85 + 3.3 * noise(54, 4, 53, 2) + .9 * noise(16, 2, 54)
    j = np.floor(fine * 4 + (BAYER - .5) * .7).astype(int) % 4
    dash = noise(10, 2, 55) + .22 * (noise(36, 5, 56) - .5)
    road = np.exp(-((X - SUNX - 7 * np.sin(Y / 9)) / (26 + (Y - 250) * .42)) ** 2)
    j = np.where(dash > 1.0 - .56 * road, 4, j)
    tidal = ground & (k < BANDS)
    I[tidal] = (SLOT['band'][0] + np.clip(k, 0, BANDS - 1) * 5 + j)[tidal]
    dry = ground & (k >= BANDS)
    d = np.maximum(Y - HI[None, :], 0)
    swell = noise(70, 16, 57, 2) - .5
    ripple = np.sin((Y + 22 * noise(54, 14, 58, 2) + X * .05) * np.clip(46 / np.maximum(Y - 215., 1), .25, 1.4) * 1.5)
    v = .54 + .50 * swell + .26 * ripple * np.clip(2.6 * noise(26, 7, 64, 2) - 1.0, 0, 1) + .30 * (noise(17, 3, 65, 2) - .5) + .20 * (noise(3, 2, 59) - .5) + .35 * (np.clip(SKYL, 0, 1) - .9) + .22 * road * np.clip(1 - d / 50, 0, 1) - .10 * np.clip((Y - 350) / 50, 0, 1)
    put(dry, 'sand', v, .9)
    a, b = SUN[..., 1] < .5 - (BAYER - .5) * .5, SUN[..., 0] < .5 - (BAYER - .5) * .5             # shadow of the evening sun, of the morning's
    put(dry & a & (M == GROUND), 'sandA', v, .9)
    put(dry & b & ~a & (M == GROUND), 'sandB', v, .9)
    wrack = dry & (np.abs(k - BANDS - .4 - 1.4 * noise(30, 6, 60, 2)) < .8) & (noise(4, 2, 61) > .60)       # weed left by the highest tide
    I[wrack] = SLOT['woodS'][0] + 1
    r = np.random.default_rng(62)
    for _ in range(420):                                                                            # shells and pebbles
        x, y = int(r.integers(0, W)), int(r.integers(270, 398))
        if dry[y, x]:
            px(x, y, 'sand', 6 if r.random() < .5 else 0)
            if y > 330: px(x + 1, y, 'sand', 6 if r.random() < .4 else 0)
    for _ in range(26):                                                                             # bigger pebbles, each with its shadow
        x, y = int(r.integers(250, 620)), int(r.integers(338, 396)); w = int(r.integers(2, 6))
        if not dry[y, min(x + w, W - 1)]: continue
        for q in range(w): px(x + q, y - 1, 'rockS', 5 if q < w - 1 else 3); px(x + q, y, 'rockS', 2); px(x + q - 1, y + 1, 'sand', 0)
    for k in range(64):                                                                             # a length of driftwood
        x, y = 300 + k, int(372 - 7 * np.sin(k / 24) + .5 * np.sin(k / 3)); th = 2 if 6 < k < 50 else 1
        for q in range(-th, th + 1): px(x, y + q, 'woodS', 5 - (q + th) - (k % 11 == 0))
        for q in range(1, 4): px(x - 2, y + th + q, 'sand', 0 if q < 3 else 1)
    for k in range(17): px(318 + k * .5, 367 - k, 'woodS', 3); px(319 + k * .5, 367 - k, 'woodS', 1)
    q, _ = along([(474, 338, 0), (462, 348, 0), (446, 345, 0), (430, 353, 0), (416, 362, 0), (398, 359, 0)], 260)        # the boat's rope, and its anchor
    for x, y, _ in q: px(x, y + 1, 'sand', 0); px(x, y, 'woodS', 4 + (int(x) % 3 == 0))
    for k in range(13): px(398 - k, 359 + k * .25, 'woodS', 0); px(398 - k, 360 + k * .25, 'woodS', 1)
    for k in range(-5, 6): px(386 + abs(k) * .5, 362 + k, 'woodS', 0); px(387 + abs(k) * .5, 362 + k, 'woodS', 2)


RIVER = [(-10, 277, 11), (50, 281, 12), (110, 290, 14), (170, 303, 17), (230, 317, 20), (284, 320, 19), (322, 309, 16), (342, 295, 13), (354, 282, 10), (366, 272, 9)]
MOUTH = [[(366, 272, 9), (380, 265, 8), (398, 259, 7), (424, 254, 6)],                   # over the flat it spreads into a fan of shallow arms
         [(366, 272, 8), (374, 265, 7), (380, 258, 7), (384, 250, 7)],
         [(362, 274, 6), (362, 266, 5), (356, 258, 5), (350, 248, 5)],
         [(384, 264, 5), (410, 263, 4), (438, 261, 4), (462, 256, 4)]]
ARMS = 6                                  # the tidal part of the stream: the strips in pairs, then all that lies above the tide


def along(points, n=900):
    p = np.array(points, float); t = np.linspace(0, len(p) - 1, n)
    q = np.stack([gaussian_filter1d(np.interp(t, np.arange(len(p)), p[:, k]), n / 40, mode='nearest') for k in range(p.shape[1])], 1)
    return q, np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))])


def river():
    """Above the tide it has its own flow. Below, it is drawn with the very waves of the beach round it, so when the sea comes
    over it, its dots take the sea's colours and nothing is left of it."""
    wob = line([(0, 0), (639, 0)], 63, 1.2)
    d2 = np.full((H, W), 1e9); s = np.zeros((H, W)); side = np.zeros((H, W)); wid = np.ones((H, W))
    for path in [RIVER] + MOUTH:
        q, dist = along(path)
        for (x, y, w), a in zip(q[::2], dist[::2]):
            x0, x1, y0, y1 = int(max(x - 40, 0)), int(min(x + 40, W)), int(max(y - 24, 0)), int(min(y + 24, H))
            yy, xx = np.mgrid[y0:y1, x0:x1]
            e = np.hypot((xx - x) * .55, (yy - y - wob[xx] * .5)) / (w / 2)
            box = (slice(y0, y1), slice(x0, x1)); t = e < d2[box]
            for grid, val in ((d2, e), (s, np.full(e.shape, a)), (side, yy - y), (wid, np.full(e.shape, w))): grid[box] = np.where(t, val, grid[box])
    k, r0 = strip_of(), SLOT['river'][0]
    ground = OPEN & (Y >= LO[None, :])
    flat = np.clip((BANDS - k) / 6, 0, 1)                            # how soft its edge is: cut into dry sand, spilling over wet
    wet = ground & (d2 < 1 + (noise(16, 4, 64, 2) - .5) * (.5 + .5 * flat) + (BAYER - .5) * .22 * flat)
    flow = s / np.clip(wid * .9, 4, 15) + 2.6 * noise(30, 4, 65, 2) + 1.8 * np.abs(side) / wid + noise(5, 2, 66) * .8
    up, dn = wet & (k >= BANDS), wet & (k < BANDS)
    I[up] = (r0 + ARMS * 4 + np.floor(flow * 4 / 1.6 + (BAYER - .5)).astype(int) % 4)[up]
    arm = np.clip(k // 2, 0, ARMS - 1)
    j = (I.astype(int) - SLOT['band'][0]) % 5
    I[dn] = (r0 + arm * 4 + np.where(j == 4, 2, j))[dn]
    # fresh water running out over the salt, thinning as it goes
    e = LO[None, :] - Y
    d = np.hypot((X - 396) / 52, e / 11)
    clear = np.min([np.hypot((X - x) / (w * .9 + 3), (Y - y) / (h * .9 + 2)) for x, y, w, h in STONES], 0) > 1
    out = is_('seaN', 'surf', 'glit', 'seaD') & (e > 0) & clear & ((1 - d) * (.45 + 1.1 * noise(12, 2, 67, 2)) > BAYER * .9)
    I[out] = (r0 + (I.astype(int) - SLOT['seaN'][0]) % 6 * 4 // 6)[out]
    bank = ground & ~wet & (k >= BANDS)                              # the cut bank: lit lip, dark side
    I[bank & (np.roll(wet, 1, 0) | np.roll(wet, 2, 0))] = SLOT['sand'][0] + 6
    I[bank & np.roll(wet, -1, 0)] = SLOT['sand'][0]
    I[bank & np.roll(wet, -2, 0) & (BAYER > .4)] = SLOT['sand'][0] + 1


# ---------------------------------------------------------------- stone, wood
def stone():
    wall = np.isin(M, (ROCK, RUBBLE, ISLE, HUT))
    stain, grain = noise(6, 26, 81, 2) - .5, noise(3, 3, 82) - .5
    joint = (np.abs(np.roll(N3[..., 2], 1, 0) - N3[..., 2]) > .35) & ~TOP
    nb, na = (np.clip(N3 @ FORM['suns'][k], 0, 1) for k in (0, 1))
    m, e = SUN[..., 0] > .12 + BAYER * .76, SUN[..., 1] > .12 + BAYER * .76
    z = P3[..., 2]
    edge = (-P3[..., 0] - 15) * .62 + 5.5 * (noise(22, 40, 92, 2) - .5) + 2.2 * (noise(7, 12, 93) - .5)      # the headland across the bay shades the rest
    e &= (z > edge) | (M != ROCK)
    wet = np.clip((1.7 + .9 * noise(20, 4, 83, 2) - z) / 1.2, 0, 1) * (M != HUT)                     # the sea has blackened its foot
    white = (M == HUT) * .34
    shade = .06 + .80 * np.clip(SKYL * 1.25, 0, 1) ** 1.6 + .15 * N3[..., 0] + .065 * TONE + .30 * stain + .18 * grain + np.where(TOP, .12, 0) - np.where(joint, .20, 0) + np.where(EDGE & ~TOP, .10, 0) - .45 * wet + white - .34 * ((M == ROCK) & (np.abs(P3[..., 0] + 22.6) < 4.2) & (z < 9.8) & (SKYL < .46))
    sun = lambda q: -.02 + .86 * q + .11 * TONE + .55 * stain + .22 * grain - np.where(joint, .32, 0) + np.where(EDGE & ~TOP, .20, 0) - .40 * (1 - np.clip(SKYL * 1.3, 0, 1)) - .55 * wet + white
    put(wall, 'rockS', shade, .6)
    put(wall & m, 'rockB', sun(nb), .6)
    put(wall & e, 'rockA', sun(na) + .04, .6)
    I[wall & CRACK & ~TOP & (M != HUT) & (noise(4, 12, 84, 2) > .28)] = SLOT['rockS'][0]
    weed = wall & (wet > .25) & (z < 1.5) & (noise(5, 3, 85, 2) > .52) & (M != HUT)
    put(weed, 'moss', .15 + .3 * noise(3, 2, 86), .8)
    lush = noise(18, 8, 87, 2)
    g = wall & (M == ROCK) & (N3[..., 2] > .6) & (z > 7) & (lush > .30)
    put(g, 'moss', .42 + .30 * np.clip(SUN.max(-1), 0, 1) + (noise(3, 2, 88) - .5) * 1.1, .8)
    put(wall & (M == ISLE) & TOP & (z > 4.5), 'moss', .42 + (noise(3, 2, 89) - .5), .8)
    r = np.random.default_rng(90)
    for y, x in zip(*np.nonzero(g & ~np.roll(g, -1, 0))):
        for q in range(1, int(r.integers(1, 6))):
            if y + q < H and wall[y + q, x]: px(x, y + q, 'moss', 1 if r.random() < .6 else 0)
    rim = np.array([np.argmax(M[:, x] == ROCK) if np.any(M[:, x] == ROCK) else H for x in range(W)])
    for x0, x1, L, sd in [(0, 60, 20, 1), (52, 108, 15, 2), (104, 150, 17, 3), (150, 196, 12, 4), (196, 226, 9, 5)]:
        drape(x0, x1, lambda x: rim[min(max(int(x), 0), W - 1)] + 1, L, 'moss', .44, 900 + sd)


def wood():
    nb, na = (np.clip(N3 @ FORM['suns'][k], 0, 1) for k in (0, 1))
    m, e = SUN[..., 0] > .12 + BAYER * .76, SUN[..., 1] > .12 + BAYER * .76
    it = np.isin(M, (HULL, SHED, WOOD, SAIL))
    grain = noise(12, 2, 91, 2) - .5
    seam = it & (CID != np.roll(CID, -1, 0)) & (M == np.roll(M, -1, 0)) & np.isin(M, (HULL, SHED))
    tone = .10 * TONE + .40 * grain + np.where(M == SAIL, .42, 0) + np.where(M == WOOD, .12, 0)
    put(it, 'woodS', .12 + .52 * np.clip(SKYL * 1.1, 0, 1) ** 1.3 + .12 * N3[..., 2] + tone, .7)
    put(it & m, 'woodB', .10 + .75 * nb + tone, .8)
    put(it & e, 'woodA', .15 + .75 * na + tone, .8)
    I[seam] = SLOT['woodS'][0]
    I[M == DOOR] = SLOT['woodS'][0] + (X % 3 != 0)[M == DOOR]
    I[M == GLASS] = SLOT['win'][0] + (BAYER > .5)[M == GLASS]
    # nets hung between the poles by the shed
    top = [(int(CX + F * (-12.55 + k * 1.15) / (52.5 - k * .5)), int(HZ + F * (7 - 2.1 - .2 * (k % 2)) / (52.5 - k * .5))) for k in range(6)]
    for (x0, y0), (x1, y1) in zip(top, top[1:]):
        for x in range(x0, x1 + 1):
            q = (x - x0) / max(x1 - x0, 1); sag = 16 * q * (1 - q); y = y0 + (y1 - y0) * q + sag
            for d in range(13):
                if d < 1 or ((x + d) % 3 == 0 and (x - d) % 2 == 0 and d < 12 - sag * .6): px(x, y + d, 'woodS', 1 if d else 0)


def foreground():
    bank = line([(0, 296), (40, 300), (84, 316), (126, 340), (166, 362), (204, 384), (244, 408), (560, 412), (596, 396), (640, 372)], 101, 1.4)[None, :]
    deep = Y - bank
    it = deep > 0
    put(it, 'near', .62 - deep / 40 + .5 * (noise(9, 6, 102, 2) - .5) + .3 * (noise(3, 2, 103) - .5), .8)
    # marram grass, bent by the wind off the sea
    r = np.random.default_rng(105)
    edge = np.array([np.argmax(it[:, x]) if it[:, x].any() else H for x in range(W)])
    blades = []
    for _ in range(760):
        left = r.random() < .80
        x = r.uniform(-14, 250) if left else r.uniform(556, 652)
        xi = int(np.clip(x, 0, W - 1)); y = min(edge[xi] + r.random() ** 1.3 * 100, 412) if edge[xi] < H else r.uniform(396, 408)
        blades.append((y, x, r.uniform(16, 46) * (1 if left else .85), r.uniform(.25, 1.0) * (1 if left else -.6), r.random()))
    for y, x, L, bend, q in sorted(blades):
        lv = 0 if q < .30 else 1 if q < .55 else 2 if q < .80 else 3 if q < .93 else 4
        for t in np.linspace(0, 1, int(L * 1.6)):
            xx, yy = x + bend * L * .62 * t ** 2.2, y - L * t * (1 - .16 * abs(bend) * t)
            px(int(xx), int(yy), 'leaf', lv + (t > .72) * (lv > 0))
            if t < .45 and L > 34: px(int(xx) + 1, int(yy), 'leaf', max(lv - 1, 0))
        if q > .955:                                                  # seed heads
            for k in range(9):
                a, b = int(xx + k * .5 * np.sign(bend)), int(yy - 3 + k * .9)
                px(a, b, 'sand', 5 + (k % 2)); px(a + 1, b, 'sand', 4)
    # a bough hanging into the corner
    ex = line([(0, 96), (34, 70), (66, 50), (104, 40), (150, 26), (196, 8), (214, -6), (640, -60)], 106, 1.6)[None, :] + (noise(20, 14, 107, 2) - .5) * 26
    f = ex - Y
    I[f > 9] = SLOT['leaf'][0]
    hl = noise(40, 26, 108, 2)
    leaves((f > 0) * 1., 190, (6, 11), 0, 109, .9)
    leaves((f > 0) * np.clip(hl - .34, 0, None), 80, (7, 12), 1, 110, .9, gap=8)
    leaves(((f > -5) & (f < 12)) * 1., 46, (7, 12), 2, 111, 1., gap=9)
    leaves((f > 0) * np.clip(hl - .50, 0, None), 26, (8, 13), 3, 112, .8, gap=11)


# ---------------------------------------------------------------- what the tide hides
STONES = [(411, 246, 13, 5), (398, 240, 11, 5), (407, 234, 10, 4), (396, 229, 9, 4), (402, 224, 8, 3), (393, 220, 7, 3), (397, 216, 6, 3), (390, 213, 5, 2)]
PRINTS = [(416, 263), (426, 266), (428, 273), (440, 276), (441, 284), (455, 288), (456, 298), (471, 302), (471, 313), (488, 318)]


def stones():
    """Their dots keep the wave each one covers: two shades of stone for each of three. The water round them is evened out to the same three."""
    s, n0 = SLOT['stone'][0], SLOT['seaN'][0]
    near = np.min([np.hypot((X - x) / (w + 8), (Y - y) / (h + 4)) for x, y, w, h in STONES], 0) + (noise(14, 3, 68) - .5) * .5 < 1
    q = near & is_('seaN')
    I[q] -= ((I - n0) % 2)[q].astype(np.uint8)
    for q, (x, y, w, h) in enumerate(STONES):
        for yy in range(y - h, y + h + 1):
            for xx in range(x - w, x + w + 1):
                u, v = (xx - x) / (w / 2 + .3), (yy - y) / (h / 2 + .3)
                if abs(u) ** 2.6 + abs(v) ** 2.2 > 1 + .18 * np.sin(5 * np.arctan2(v, u) + q): continue
                p = int(I[yy, xx])
                if not n0 <= p < n0 + 6: p = n0 + (xx // 4 + yy) % 6
                I[yy, xx] = s + (p - n0) // 2 + (0 if v < .15 + .2 * np.sin(u * 4 + q) else 3)
    for k in range(6): ALIAS[s + k] = n0 + k % 3 * 2


def prints():
    """Each print is one slot, over a patch of sand that is one slot."""
    s = SLOT['foot'][0]
    k = strip_of()
    for q, (x, y) in enumerate(PRINTS):
        w = 2.2 + (y - 258) * .055; h = max(w * .40, 1.)
        under = SLOT['band'][0] + int(np.clip(k[y, x], 0, BANDS - 1)) * 5 + 1
        u, v = (X - x) + (Y - y) * .7, (Y - y) - (X - x) * .22       # along the step and across it
        patch = (np.hypot(u / (w * 1.5), v / (h * 1.5)) < 1) & is_('band')
        I[patch] = under
        foot = (np.hypot((u - w * .35) / (w * .75), v / h) < 1) | (np.hypot((u + w * .85) / (w * .38), v / (h * .72)) < 1)   # sole and heel
        I[foot & patch] = s + q
        ALIAS[s + q] = under


# ---------------------------------------------------------------- the picture, back to front
def paint():
    I[:] = 0; ALIAS.clear(); LAMPS.clear()
    sky(); sea(); beach(); river(); stones(); prints(); stone(); wood();
    wet = ('river', 'seaN', 'seaF', 'glit', 'band', 'seaD')
    for q, (x, y, w, h) in enumerate([(497, 199, 2, 3), (478, 212, 4, 5), (366, 271, 6, 8), (330, 309, 9, 12), (214, 317, 13, 17)]):
        LAMPS.append((x, y)); lantern(x, y, w, h, q + 1, wet)
    foreground()
    return I


# ---------------------------------------------------------------- light
# glow, gk: the colour round the low sun and how strong; sun: how much the disc shows; spark: sparkle on the water
HOURS = [
    dict(t=0.0, name='Midnight', sky=['060a20', '0a1434', '12284c', '1d4058'], amb='1c2c58', A='2c6a78', B='22406e', haze='14304a', glow='1d4058', gk=0., sun=0, spark=.30,
         cloud=['09122a', '0f2040', '1a3656'], deep=['040a18', '08162a', '0c2440', '14344e'], foam='8cb4c4', aurora=1., star=1., lamp=1.),
    dict(t=2.4, name='Deep midnight', sky=['04061a', '080d2a', '0e1a3c', '182c4e'], amb='161f48', A='1f4258', B='1c2c58', haze='102038', glow='182c4e', gk=0., sun=0, spark=.25,
         cloud=['070d22', '0c1834', '152a48'], deep=['030714', '061022', '0a1c34', '102a44'], foam='6c98a8', aurora=.5, star=1., lamp=1.),
    dict(t=4.4, name='Before dawn', sky=['141638', '2a2a58', '5a4a7c', '9a7092'], amb='2c3060', A='3c3e70', B='6a5486', haze='4a4470', glow='a87890', gk=.3, sun=0, spark=.2,
         cloud=['1f1d42', '3c345f', '7c5a80'], deep=['0a0c22', '161838', '2c2a50', '4c4068'], foam='b8a8cc', aurora=.28, star=.55, lamp=1.),
    dict(t=6.4, name='Sunrise', sky=['4a5a9c', '9a82b4', 'f0a294', 'ffdc9a'], amb='4c4670', A='4a3c50', B='ffa65c', haze='e8a08c', glow='ffd8a8', gk=.2, sun=0, spark=.3,
         cloud=['8c6494', 'f08a86', 'ffe2a8'], deep=['1c1f40', '3a3a60', '74607e', 'b88c8c'], foam='fff0dc', aurora=0, star=0, lamp=.7),
    dict(t=9.5, name='Morning', sky=['2a78d8', '4c9cec', '84c4f6', 'd0ecf8'], amb='4a668c', A='64585c', B='fff0c4', haze='a8ccdc', glow='d0ecf8', gk=0., sun=0, spark=.35,
         cloud=['9cc0e0', 'e0f0fa', 'ffffff'], deep=['0c4460', '146a84', '2c94a0', '74c4bc'], foam='ffffff', aurora=0, star=0, lamp=.1),
    dict(t=14.0, name='Afternoon', sky=['1c68d4', '3c90ec', '74bcf8', 'bce4fa'], amb='4a6690', A='8c7c70', B='fff0cc', haze='9cc4da', glow='e4f4f8', gk=0., sun=0, spark=.5,
         cloud=['94b8dc', 'dcecf8', 'ffffff'], deep=['0a4468', '10708c', '2a9ca6', '7cccc0'], foam='ffffff', aurora=0, star=0, lamp=.1),
    dict(t=17.8, name='Golden hour', sky=['3468b0', '74a0c8', 'e8cc9c', 'ffd878'], amb='4e5078', A='ffb450', B='8a5e50', haze='f0bc80', glow='fff2b8', gk=.8, sun=.75, spark=1.,
         cloud=['a88a9c', 'f8c08c', 'fff0b8'], deep=['1c3450', '3c5c74', '8c8c84', 'd8b884'], foam='fff6dc', aurora=0, star=0, lamp=.45),
    dict(t=19.4, name='Sunset', sky=['30306c', '74488c', 'd8607c', 'f89060'], amb='443a6c', A='f0825a', B='5e3662', haze='c8607c', glow='ffd888', gk=1., sun=1., spark=1.,
         cloud=['5c3a74', 'e2566c', 'ffc070'], deep=['1c1a40', '40305e', '8c4c70', 'd87868'], foam='ffe4cc', aurora=0, star=.12, lamp=.85),
    dict(t=21.0, name='Blue hour', sky=['0e1644', '1e3070', '3c5494', '7c7ca8'], amb='283868', A='485c94', B='343a70', haze='34487c', glow='a88ca4', gk=.5, sun=0, spark=.4,
         cloud=['18224e', '283a70', '5a5c92'], deep=['0a1432', '142450', '28406c', '4c5c88'], foam='b4c4e0', aurora=.35, star=.6, lamp=1.),
]
EVERY = dict(t=0., name='Every hour at once', sky=['120c34', '3a2468', 'b04880', 'ffa46c'], amb='3c3a70', A='ffa050', B='2c9cae', haze='b05c84', glow='ffe090', gk=1., sun=1., spark=1.,
             cloud=['3c2a68', 'c85a88', 'ffcf86'], deep=['101038', '2a2c5c', '4c5c8c', 'c08088'], foam='fff0e0', aurora=.95, star=1., lamp=1.)

# colours that belong to no dot: what the strips are mixed from. They follow the 256 in each hour's table.
AT, SIZE = {}, 256
for _k, _c in [('dry', 5), ('wet', 5), ('shal', 5), ('deepw', 5), ('foam', 1), ('rockTop', 1), ('rockSide', 1), ('seaflat', 1)]:
    AT[_k] = (SIZE, _c); SIZE += _c


def palette(h, hidden=0.):
    P = np.zeros((SIZE, 3))

    def setr(name, cols):
        s, n = SLOT[name] if name in SLOT else AT[name]
        assert len(cols) == n, (name, len(cols), n)
        P[s:s + n] = np.clip(cols, 0, 1)

    amb, A, B, haze = (lin(hx(h[k])) for k in ('amb', 'A', 'B', 'haze'))
    both = np.maximum(A, B) * .75 + np.minimum(A, B) * .25

    def lit(name, n, key, dark, light, fog=0., lo=.16, fill=1.):
        s = np.linspace(0, 1, n)[:, None]
        a = mix(lin(hx(dark)), lin(hx(light)), s ** 1.3)
        c = a * (amb * (lo + 1.05 * s) * 1.9 * fill + key * 1.95 * (.12 + .88 * s ** 1.15))
        setr(name, srgb(mix(c, haze, fog * (.35 + .65 * s))))

    sk, au, glow = ramp(h['sky'], NB), h['aurora'], hx(h['glow'])
    ray, tall, hue = [.06, .55, 1., .34], [.55, 1., .80], ramp(['7a3cc8', '3cb0b0', '40f0a0'], 3)
    sky_ = [srgb(lin(sk[b]) + lin(hue[b]) * au * ray[p] * tall[b] * .85) for b in range(LOW) for p in range(4)]
    for b in range(LOW, NB):
        fade = au * .30 * max(0, 1 - (b - LOW) / 3)
        for g in range(4): sky_.append(mix(srgb(lin(sk[b]) + lin(hx('40e0a0')) * fade * .5), glow, [0, .30, .62, .92][g] * h['gk']))
    setr('sky', np.array(sky_))
    setr('sun', np.array([mix(sky_[b], mix(glow, hx('fff8d8'), q), h['sun']) for b in (-5, -1) for q in (.45, 1.)]))
    setr('star', np.array([mix(sk[b * 2], hx('f4f6ff'), h['star'] * [.95, .7, .8][b]) for b in range(3)]))
    setr('cloud', ramp(h['cloud'], 5))
    setr('far', np.array([mix(srgb(lin(hx('5c6c84')) * (amb * 2 + both * t)), hx(h['haze']), .50) for t in (.05, .25, .5, .75, 1.)]))
    lit('rockA', 5, np.maximum(A, B * .9), '8c6a56', 'e6c49c', .06); lit('rockB', 5, B, '8c6a56', 'e0c4a0', .06)
    lit('rockS', 7, both * .035, '80747c', 'a0949a', .12, .05)
    c = lin(hx('84789a')) * np.linspace(0, 1, 4)[:, None] ** 1.5 * (amb * 2.0 + both * .42); setr('near', srgb(c + lin(hx('07060f')) * .8))
    lit('moss', 4, both * .50, '5c7030', '9cb04c', .05)
    s = np.linspace(0, 1, 6)[:, None]
    setr('leaf', srgb(mix(lin(hx('1c5a4c')), lin(hx('9cc048')), s ** .8) * (amb * (.03 + 1.5 * s ** 1.4) * 1.7 + both * 1.95 * (.02 + .80 * s ** 1.9))))
    lit('woodS', 6, both * .05, '4c3c38', 'b0a090', .04, .10); lit('woodA', 4, np.maximum(A, B * .9), '7a5440', 'e0bc94', .02, .3); lit('woodB', 4, B, '7a5440', 'e0bc94', .02, .3)
    L = h['lamp']
    setr('win', np.array([mix(srgb(amb * k), hx(c), np.clip(L * 1.15 - .1, 0, 1)) for k, c in ((.5, 'ffb64c'), (.35, 'ffd878'))]))
    day = ramp(['2a1c1a', '6a4a38', 'b08a66', 'ccaa80', 'dcc29a', 'e8d4b0', 'f2e4c8', 'faf0dc'], 8) * (.30 + .55 * srgb(amb + both * .5).max())
    fire = ramp(['1c0c0a', '6a2410', 'b8480e', 'e87414', 'fc9c2c', 'ffc054', 'ffe08c', 'fff6cc'], 8)
    setr('lamp', mix(day, fire, L))
    # the sea: the hour's four depths, its crests turned to the sky, its faces to the deep
    dp = ramp(h['deep'], 33)
    d_ = lambda q: dp[(np.clip(np.asarray(q), 0, 1) * 32).astype(int)]
    low = sk[NB - 1]
    wave = np.array([0., .25, .7, 1., .6, .2])
    setr('seaF', mix(d_(.50 + .34 * wave), low, .16)); seaN = d_(.26 + .50 * wave); setr('seaN', seaN)
    setr('seaD', d_(np.array([.04, .12, .26, .12])))
    spark = mix(low, mix(glow, np.ones(3), .25), .75)
    setr('glit', np.array([mix(d_(.70), spark, h['spark'] * q) for q in (.12, .45, 1., .85, .40, .12)]))
    foam = hx(h['foam'])
    setr('surf', np.array([mix(seaN[3], mix(foam, hx('38f8e0'), hidden), q) for q in (.30, 1., .65, .10, 0, 0)]))
    # sand
    alb, key = lin(hx('c4a27c')), np.maximum(A, B) * .85 + both * .15
    key = mix(key, key.mean(), .38)
    sand = lambda q, sun=1.: srgb(alb * q * (amb * 1.55 + key * .78 * sun))
    setr('sand', np.array([sand(q) for q in (.50, .68, .82, .94, 1.05, 1.17, 1.36)]))
    sh = lambda k: np.clip(1 - (k.sum() / key.sum()) ** 1.5 * .95, .08, 1)                          # whose shadows are strong at this hour
    setr('sandA', np.array([sand(q, sh(A)) for q in (.74, 1.02)])); setr('sandB', np.array([sand(q, sh(B)) for q in (.74, 1.02)]))
    setr('dry', np.array([sand(q) for q in (.80, .97, 1.10, .98, 1.06)]))
    damp = np.array([srgb(alb * q * (amb * 1.2 + key * .36)) for q in (.60, .74, .86, .76, .80)])
    sheen = mix(damp, low, np.array([.16, .30, .46, .34, .40])[:, None]); sheen[4] = mix(sheen[4], spark, .75 * h['spark']); setr('wet', sheen)
    shal = np.array([mix(d_(q), damp[1], .30) for q in (.62, .80, .98, .82, .84)]); shal[4] = mix(shal[4], spark, .85 * h['spark']); setr('shal', shal)
    deepw = d_(np.array([.30, .48, .74, .50, .60])); deepw[4] = mix(deepw[4], spark, .85 * h['spark']); setr('deepw', deepw)
    setr('foam', np.array([mix(foam, hx('38f8e0'), hidden)]))
    run = np.array([.05, .45, 1., .5])
    rv = mix(d_(.45 + .40 * run), low, (.12 + .34 * run)[:, None]); setr('river', np.tile(rv, (ARMS + 1, 1)))
    setr('glow', np.array([mix(rv.mean(0), mix(hx('c8500c'), hx('ffc860'), q), L * (.30 + .6 * q)) for q in (1, .6, .35, .7)]))
    setr('rockTop', srgb(lin(hx('a08c80'))[None] * (amb * 1.5 + key * .75))); setr('rockSide', srgb(lin(hx('5c5058'))[None] * (amb * .8 + key * .12)))
    setr('seaflat', seaN.mean(0)[None])
    return np.round(P * 255).astype(np.uint8)


CYCLES = [[SLOT['sky'][0] + b * 4, 4, (.5, .42, .55)[b]] for b in range(3)] + [
    [*SLOT['seaF'], 1.5], [*SLOT['seaN'], 2.0], [*SLOT['seaD'], 1.6], [*SLOT['glit'], 4.2], [*SLOT['surf'], 1.9], [SLOT['river'][0] + ARMS * 4, 4, 4.7], [*SLOT['glow'], 2.8]]


# ---------------------------------------------------------------- the tide. page.html does the same sums.
WAVE = 6.5                                # seconds from one wave to the next


def height(t): return 5.6 + 7.2 * np.cos(2 * np.pi * (t - 7) / 12)              # high at 7 and 19, low at 1 and 13, in strips


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def shown(a, b, t): return float(smooth(min(t - a, b - t) / .6))


def tide(P, level, sec, show_stone, show_foot):
    """P: the palette of the moment (floats, cycled, with the mixing colours after it). Colours the strips in place."""
    dry, wet, shal, deepw, foam = (P[AT[k][0]:sum(AT[k])] for k in ('dry', 'wet', 'shal', 'deepw', 'foam'))
    edge = level + .95 * np.sin(2 * np.pi * (sec / WAVE - .30)) + .25 * np.sin(sec * .37)   # the water's edge runs up the sand and back
    s, drift, wetness = SLOT['band'][0], sec * 1.5, []
    for k in range(BANDS):
        x = edge - k
        w = smooth(x + .5); wetness.append(w)
        damp = np.clip((level + 4.2 - k) / 2.6, 0, 1)
        f = np.exp(-((x - .25) / .50) ** 2) * .95
        for q in (0., .5):                                           # two waves on their way in
            v = (sec / (WAVE * 2) + q) % 1
            c = -3 + (edge + 3.2) * min(v / .8, 1.)
            f = max(f, np.exp(-((k - c) / .55) ** 2) * min(v * 4, 1.) * (1 - smooth((v - .85) / .15)) * w * .85)
        for j in range(5):
            p = (j - drift) % 4; i, r = int(p), p - int(p)
            water = lambda c: c[4] if j == 4 else c[i] * (1 - r) + c[(i - 1) % 4] * r
            sea_ = mix(water(shal), water(deepw), np.clip((x - .5) / 6, 0, 1))
            P[s + k * 5 + j] = mix(mix(mix(dry[j], wet[j], damp), sea_, w), foam[0], f * (1., .75, .55, .80, .9)[j])
    r0, run = SLOT['river'][0], sec * 4.7
    for a in range(ARMS + 1):                                        # the stream: its own colours, the sea's as it nears the sea, and where the sea covers it only the sea's
        k = min(a * 2 + .5, BANDS - 1.5) if a < ARMS else BANDS + 1.5
        near = np.clip(1 + (edge - k) / 6, 0, 1) * (.75 if a < ARMS else .4)
        own = [P[r0 + a * 4 + p].copy() for p in range(4)]
        for p in range(4):
            c = own[p]
            if a < ARMS:
                v = (p + run) % 4; i, r = int(v), v - int(v); c = own[i] * (1 - r) + own[(i + 1) % 4] * r
            c = mix(c, shal[p], near)
            if a < ARMS:
                f = .30 * np.exp(-((edge - k - .25) / .8) ** 2) * (1., .5, .2, .6)[p]
                both = [a * 2, a * 2 + 1] + ([BANDS - 1] if a == ARMS - 1 else [])
                w = np.mean([wetness[b] for b in both])
                c = mix(mix(c, foam[0], f), np.mean([P[s + b * 5 + p] for b in both], 0), w)
            P[r0 + a * 4 + p] = c
    q = SLOT['surf'][0]
    P[q:q + 6] = mix(P[q:q + 6], P[AT['seaflat'][0]], np.clip((level - 2) / 6, 0, .8))     # no breakers on the bar when it is deep
    q = SLOT['stone'][0]
    for i in range(6): P[q + i] = mix(P[ALIAS[q + i]], P[AT['rockTop' if i < 3 else 'rockSide'][0]], show_stone)
    q = SLOT['foot'][0]
    for i in range(10):
        a = ALIAS[q + i]
        P[q + i] = P[a] * (1 - .60 * show_foot(i) * (1 - wetness[(a - s) // 5]))
    return P


def live(t, sec=0., every=False, hide=False):
    """the 256 colours at any moment, as the page shows them"""
    if every: base = palette(EVERY, 1).astype(float)
    else:
        i = max(k for k, h in enumerate(HOURS) if h['t'] <= t); a, b = HOURS[i], HOURS[(i + 1) % len(HOURS)]
        k = (t - a['t']) / ((b['t'] or 24) - a['t'])
        base = mix(palette(a, 0).astype(float), palette(b, 0).astype(float), k); on = mix(palette(a, 1).astype(float), palette(b, 1).astype(float), k)
        q = [AT['foam'][0], *range(SLOT['surf'][0], sum(SLOT['surf']))]; base[q] = mix(base[q], on[q], max(shown(22.4, 28.2, t), shown(22.4, 28.2, t + 24)))
    P = base.copy()
    for s, n, v in CYCLES:
        sh = (sec * v) % n; w = int(sh); f = sh - w
        for i in range(n): P[s + i] = mix(base[s + (i - w) % n], base[s + (i - w - 1) % n], f)
    lv = -1. if every else height(t)
    foot = (lambda i: 0.) if hide else (lambda i: 1.) if every else (lambda i: shown(12.2 + i * .16, 17., t))
    return np.clip(np.round(tide(P, lv, sec, 0. if hide else 1. if every else smooth((1.6 - lv) / 1.5), foot)), 0, 255).astype(np.uint8)[:256]
