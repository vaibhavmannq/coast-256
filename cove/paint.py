"""Coast in 256 colours: the cove, where the wind shows itself.

One still picture of slot numbers and a palette for each hour, as before. New here: every blade of grass knows when a gust
reaches the place it grows, and wears one of ten slots for it. Turn the ten and the wind crosses the meadow; make them equal
and it stops. The tree's leaves do the same in five. The fox, the fireflies and the rain wear the colour of the dot they cover.
"""
import pathlib
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

here = pathlib.Path(__file__).parent
sys.path[:0] = [str(here.parent), str(here)]
from kit import *
from solid import field

FORM = np.load(here / 'form.npz')
M, CID, P3, N3, SUN, SKYL = (FORM[k] for k in ('M', 'C', 'P', 'N', 'L', 'A'))
TURF, ROCK, LEAF, BARK, WOOD, ROOF, GLASS, DOOR, STONE, SEAT = range(10)
F, HZ, CX, EYE = 600., 198., 320., 3.
SUNX = 268
GUST, RUSTLE = 10, 5                      # slots from one gust to the next: for grass, for leaves
NG, NM, NL = 5, 4, 4                      # shades of near grass, of far grass, of leaves
PLAIN = 5                                 # the upper heights of the sky have one slot each; the three lowest have three, for the glow round the sun
TABLE = [('sky', PLAIN + 9), ('star', 3), ('cloud', 5), ('sun', 2), ('far', 4), ('sea', 6), ('glit', 4),
         ('rockA', 5), ('rockB', 5), ('rockS', 6), ('woodS', 4), ('woodA', 4), ('win', 2), ('smoke', 3), ('barkS', 4), ('barkA', 3), ('barkB', 3),
         ('dark', 1), ('leaf', NL * RUSTLE), ('grass', NG * GUST), ('mdark', 1), ('mid', NM * GUST), ('stone', 4), ('petal', 7),
         ('lamp', 8), ('glow', 4), ('fox', 8), ('tail', 6), ('fly', 6), ('rain', (PLAIN + 1) * 3), ('drip', 3)]
USED = slots(TABLE)
D3 = np.where(M >= 0, P3[..., 1], 1e3)
TOP = N3[..., 2] > .7
NEXT = (CID != np.roll(CID, -1, 1)) & (M >= 0) & (np.roll(M, -1, 1) >= 0)
CRACK = NEXT & (np.abs(D3 - np.roll(D3, -1, 1)) < 3.)
EDGE = (NEXT & (D3 < np.roll(D3, -1, 1) - .5)) | (np.roll(NEXT, 1, 1) & (D3 < np.roll(D3, 1, 1) - .5))
TONE = np.random.default_rng(17).normal(0, 1, 20000)[CID % 20000]
ALIAS, LAMPS = {}, []                     # hidden slot -> the slot whose live colour it wears
bend, patch, clusters = field(31, 13), field(32, 3.2), field(33, 4.5)
NEAR = 25.                                # metres: nearer than this the grass is drawn blade by blade


def line(pts, seed=0, amp=0.):
    p = np.interp(np.arange(W), *zip(*pts))
    return p + gaussian_filter1d(np.random.default_rng(seed).normal(0, 1, W), 9) * amp * 4 if amp else p


def gust(x, y):
    """when the wind gets here, in gusts: it comes in from the sea on the left, its front ragged"""
    return (x * .88 - y * .40) / 15. + .50 * bend(x, y) * .62


# ---------------------------------------------------------------- behind the meadow
def sky():
    s = SLOT['sky'][0]
    warp = 4 * np.sin(X / 90 + 2.) + 2.5 * np.sin(X / 37)
    v = np.clip(((Y + warp * .5 + 4) / 200) ** 1.12 * 8 - .5, 0, 7)
    band = np.clip(np.floor(v) + ((v % 1) > BAYER), 0, 7).astype(int)
    g = 2.7 * np.exp(-np.hypot((X - SUNX) / 180, (Y - 194) / 70) ** 1.5)
    g = np.clip(np.floor(g) + ((g % 1) > np.roll(BAYER, (1, 2), (0, 1))), 0, 2).astype(int)
    I[:] = np.where(band < PLAIN, s + band, s + PLAIN + (band - PLAIN) * 3 + g)
    r = np.random.default_rng(8)
    milk = np.exp(-((X - 520 + (Y - 20) * 1.5 + 20 * np.sin(Y / 23)) / 62) ** 2) * (.4 + noise(30, 22, 9, 3))          # the Milky Way leans over the cliffs
    for _ in range(5200):
        x, y = r.integers(0, W), int(r.random() ** 1.1 * 150)
        if band[y, x] < 3 and r.random() < .05 + .62 * milk[y, x] ** 1.6: I[y, x] = SLOT['star'][0] + band[y, x]
    disc = np.hypot(X - SUNX, (Y - 187) * 1.02)
    I[disc < 14] = (s + PLAIN + (np.maximum(band, 6) - PLAIN) * 3 + 2)[disc < 14]
    I[disc < 12.5] = (SLOT['sun'][0] + (band == 7))[disc < 12.5]                                                        # each dot of the sun keeps the height of sky it covers
    cover = noise(120, 14, 131, 4) * .70 + noise(44, 8, 132, 3) * .30 - .30 * np.abs(Y - 96) / 90 + .10 * np.exp(-((X - 470) / 150) ** 2)
    th = .575
    put((cover > th + (BAYER - .5) * .035) & (disc > 19), 'cloud', .42 + (cover - np.roll(cover, 4, 0)) * 5.5 + (cover - th) * 1.4, .9)
    for pts, sd, base, hgt in (([(0, 168), (60, 160), (110, 166), (170, 183), (236, 193), (300, 202), (640, 206)], 3, .75, 46), ([(0, 184), (70, 181), (130, 190), (180, 200), (640, 206)], 4, .30, 26)):
        p = line(pts, sd, .9)
        slope = np.gradient(gaussian_filter(noise(13, 20, 50 + sd, 3), 1.2), axis=1) * 20
        put((Y > p[None, :]) & (Y < HZ), 'far', base - (Y - p[None, :]) / hgt * .5 + slope, .9)


def rain():
    """Streaks, drawn once at every place a drop will pass: one in three is lit. By the height of sky they cover they have three slots;
    over the dark between leaves and blades, three more."""
    s, sk = SLOT['rain'][0], SLOT['sky'][0]
    col = np.floor(X - .32 * Y).astype(int)
    r = np.random.default_rng(140); h, o = r.random(1200), r.integers(0, 21, 1200)
    on = h[col % 1200] < .30
    ph = ((Y + o[col % 1200]) // 7) % 3
    q = on & (I >= sk) & (I <= sk + PLAIN)
    I[q] = (s + (I.astype(int) - sk) * 3 + ph)[q]
    for k in range((PLAIN + 1) * 3): ALIAS[s + k] = sk + k // 3
    q = (h[col % 1200] < np.where(M == LEAF, .12, .42)) & (I == SLOT['dark'][0])
    I[q] = (SLOT['drip'][0] + ph)[q]
    for k in range(3): ALIAS[SLOT['drip'][0] + k] = SLOT['dark'][0]


def sea():
    it = (M < 0) & (Y >= HZ)
    q = np.log(np.maximum(Y - HZ + 2., 1)) * 8.5
    ph = np.floor((q * .8 + noise(54, 3, 41, 2) * 7 + noise(14, 2, 42) * 1.8 + (BAYER - .5) * .10) * 6 / 2.2).astype(int) % 6
    I[it] = (SLOT['sea'][0] + ph)[it]
    dash = noise(8, 1.2, 43) + .20 * (noise(30, 3, 44) - .5)
    road = np.exp(-((X - SUNX - 4 * np.sin(Y / 5)) / (8 + (Y - HZ) * .75)) ** 2)
    m = it & (dash > 1.02 - .62 * road)
    I[m] = (SLOT['glit'][0] + (np.floor(dash * 31).astype(int) + X // 6 + Y * 2) % 4)[m]
    foot = np.zeros((H, W), bool)
    for d in (1, 2, 3, 4): foot |= np.roll(M == ROCK, -d, 1) & it
    foot &= (Y > 226) & (noise(5, 2, 48) > .45)
    I[foot] = (SLOT['glit'][0] + (X // 4 + Y) % 4)[foot]


def mid_slot(shade, x=None, y=None):
    """slot numbers of far grass at a given shade, carrying the wind"""
    lv = np.clip(np.floor(shade * (NM + 1) + (BAYER - .5) * .9), 0, NM).astype(int)
    w = np.floor(gust(P3[..., 0], P3[..., 1]) * GUST + (BAYER - .5) * .8).astype(int) % GUST
    return np.where(lv == 0, SLOT['mdark'][0], SLOT['mid'][0] + (lv - 1) * GUST + w)


def cliffs():
    it = M == ROCK
    stain, grain = noise(7, 26, 81, 2) - .5, noise(3, 3, 82) - .5
    joint = (np.abs(np.roll(N3[..., 2], 1, 0) - N3[..., 2]) > .35) & ~TOP
    nb, na = np.clip(N3 @ FORM['suns'][0], 0, 1), np.clip(N3 @ FORM['suns'][2], 0, 1)
    m, e = SUN[..., 0] > .12 + BAYER * .76, SUN[..., 1] > .12 + BAYER * .76
    low = np.clip((-9 - P3[..., 2]) / 12, 0, 1)
    put(it, 'rockS', .10 + .72 * np.clip(SKYL * 1.2, 0, 1) ** 1.5 + .12 * N3[..., 0] + .07 * TONE + .26 * stain + .14 * grain + np.where(TOP, .12, 0) - np.where(joint, .18, 0) + np.where(EDGE & ~TOP, .10, 0) - .25 * low, .6)
    sun = lambda q: .02 + .80 * q + .11 * TONE + .46 * stain + .20 * grain - np.where(joint, .28, 0) + np.where(EDGE & ~TOP, .16, 0) - .35 * (1 - np.clip(SKYL * 1.3, 0, 1)) - .3 * low
    put(it & m, 'rockB', sun(nb), .6); put(it & e, 'rockA', sun(na) + .06, .6)
    I[it & CRACK & ~TOP & (noise(4, 12, 84, 2) > .30)] = SLOT['rockS'][0]
    g = it & TOP & (P3[..., 2] > 0) & (noise(16, 8, 87, 2) > .30)
    I[g] = mid_slot(.50 + .5 * (noise(3, 2, 88) - .5))[g]
    r = np.random.default_rng(90)
    for y, x in zip(*np.nonzero(g & ~np.roll(g, -1, 0))):
        for q in range(1, int(r.integers(1, 7))):
            if y + q < H and it[y + q, x] and r.random() < .8: I[y + q, x] = SLOT['mdark'][0] if r.random() < .5 else mid_at(x, y, 1)


def mid_at(x, y, lv):
    p = P3[min(max(int(y), 0), H - 1), min(max(int(x), 0), W - 1)]
    return SLOT['mid'][0] + (min(max(int(lv), 1), NM) - 1) * GUST + int(np.floor(gust(p[0], p[1]) * GUST)) % GUST


# ---------------------------------------------------------------- the house, the wall, the tree
def made():
    nb, na = np.clip(N3 @ FORM['suns'][0], 0, 1), np.clip(N3 @ FORM['suns'][2], 0, 1)
    near = D3 < 40; na = np.where(near, np.clip(N3 @ FORM['suns'][1], 0, 1), na)
    lit = np.maximum(SUN[..., 0] * nb, SUN[..., 1] * na); sunny = np.maximum(SUN[..., 0], SUN[..., 1]) > .12 + BAYER * .76
    it = M == WOOD
    put(it, 'woodS', .10 + .62 * np.clip(SKYL * 1.1, 0, 1) + .14 * TONE, .7); put(it & sunny, 'woodA', .15 + .75 * lit + .12 * TONE, .8)
    I[it & NEXT] = SLOT['woodS'][0]
    I[M == DOOR] = SLOT['woodS'][0]
    I[M == GLASS] = (SLOT['win'][0] + (BAYER > .5))[M == GLASS]
    it = M == ROOF
    I[it] = mid_slot(.30 + .42 * lit + .25 * SKYL + .55 * (noise(3, 2, 91) - .5))[it]
    eave = it & (np.roll(M, -1, 0) != ROOF) & (Y > 170); I[eave] = SLOT['mdark'][0]
    it = M == STONE
    put(it, 'stone', -.10 + .40 * np.clip(SKYL * 1.2, 0, 1) + .50 * lit + .25 * np.clip(N3[..., 2], 0, 1) + .10 * TONE + .25 * (noise(3, 2, 92) - .5), .8)
    I[it & (CID != np.roll(CID, -1, 1)) & (SKYL < .75)] = SLOT['stone'][0]
    it = np.isin(M, (BARK, SEAT))
    furrow = (noise(3, 22, 93, 2) - .5) * 2.2 * (M == BARK)
    put(it, 'barkS', -.05 + .55 * np.clip(SKYL * 1.15, 0, 1) + .22 * N3[..., 0] + .34 * furrow + .22 * (noise(3, 7, 94, 2) - .5) + .25 * (M == SEAT), .8)
    for nm, k, q in (('barkB', 0, nb), ('barkA', 1, na)): put(it & (SUN[..., k] > .12 + BAYER * .76), nm, -.10 + 1.0 * q + .42 * furrow + .22 * (noise(3, 7, 95, 2) - .5) + .2 * (M == SEAT), .8)
    under = it & (Y < 92) & (M == BARK) & (noise(8, 6, 96, 2) > .40 + (Y - 40) / 110); I[under] = SLOT['dark'][0]          # the crown's shade on the limbs


def smoke(x, y):
    """from the chimney, bent over by the wind"""
    s, n = SLOT['smoke']; r = np.random.default_rng(150); puff = noise(12, 8, 151, 2)
    for k in range(150):
        t = k / 150; cx, cy = x + 62 * t ** .9, y - 17 * t ** .6 - 4 * np.sin(t * 9) * t; w = 1.4 + 7 * t
        for yy in range(int(cy - w), int(cy + w) + 1):
            xx = int(cx)
            if 0 <= xx < W and abs(yy - cy) < w * (.5 + .8 * puff[yy, xx]) and (1 - t) ** .8 * .85 > BAYER[yy, xx] and M[yy, xx] in (ROCK, -1): I[yy, xx] = s + int(k / 6 + (yy - cy) * .3) % n


def crown():
    it = M == LEAF
    nb, na = np.clip(N3 @ FORM['suns'][0], 0, 1), np.clip(N3 @ FORM['suns'][1], 0, 1)
    up = np.clip(N3[..., 2], -1, 1)
    s = gaussian_filter(np.where(it, .20 + .36 * SUN[..., 0] * nb + .34 * SUN[..., 1] * na + .30 * np.clip(SKYL, 0, 1) ** 1.2 + .26 * up, 0.), 1.1) / np.maximum(gaussian_filter(it * 1., 1.1), .2)
    phase = np.floor(gust(P3[..., 0] * 1.5, P3[..., 1]) * RUSTLE * 2 + 1.6 * noise(7, 5, 160, 2)).astype(int) % RUSTLE
    I[it] = SLOT['dark'][0]
    dim = it & (s + .5 * (noise(4, 2, 161) - .5) > .28 + (BAYER - .5) * .3)
    I[dim] = (SLOT['leaf'][0] + phase)[dim]
    r = np.random.default_rng(162); ys, xs = np.nonzero(it)
    pick = r.integers(0, len(ys), 11000)
    for y, x, q, L, v in sorted(zip(ys[pick], xs[pick], r.random(11000), r.integers(2, 6, 11000), r.normal(0, .15, 11000)), key=lambda a: -a[0]):
        lv = int(np.clip((s[y, x] - .12 + v) * 1.45, 0, .999) * (NL + 1))
        if lv < 1: continue
        x += int(q * 5) - 2; y += int(q * 37) % 3 - 1; p = SLOT['leaf'][0] + (lv - 1) * RUSTLE + phase[min(max(y, 0), H - 1), min(max(x, 0), W - 1)]
        for i in range(L):
            yy = y + (i > L // 2) * (1 if q > .5 else 0)
            if 0 <= x + i < W and 0 <= yy < H:
                I[yy, x + i] = p
                if lv > 2 and yy + 1 < H and it[yy + 1, x + i] and i: I[yy + 1, x + i] = SLOT['dark'][0]


# ---------------------------------------------------------------- the meadow
def lay():
    """how much light each bit of ground gets, before any blade is drawn"""
    x, y = P3[..., 0], P3[..., 1]
    s = .50 + .23 * patch(x, y) + .10 * bend(x * 1.7, y) + 2.2 * (N3[..., 2] - .985) + .25 * (SKYL - .9) - .20 * (1 - SUN[..., 0])
    s -= .20 * np.exp(-((y - 19.5) / 2.8) ** 2) + .12 * np.exp(-((y - 45) / 5.) ** 2)               # the hollows
    s += .14 * np.exp(-((y - 33.5) / 4.) ** 2) + .18 * np.exp(-((y - 64) / 7.) ** 2)                  # the crests catch more
    return s


BUSH = (414, 286, 50, 27)                 # a bramble, and the dark under it
FOX = (396, 268)                          # its top left corner


def meadow():
    ground = M == TURF
    s = lay(); r = np.random.default_rng(170)
    far = ground & (D3 >= NEAR)
    I[far] = mid_slot(s - .12 + .55 * (noise(2, 5, 171) - .5) + .25 * (noise(6, 3, 172) - .5))[far]
    near = ground & ~far
    I[near] = SLOT['dark'][0]
    blades = []
    ys, xs = np.nonzero(far); k = r.integers(0, len(ys), 15000)
    for y, x in zip(ys[k], xs[k]): blades.append((D3[y, x], y, x, 0))
    ys, xs = np.nonzero(near); k = r.integers(0, len(ys), 14500)
    for y, x in zip(ys[k], xs[k]): blades.append((D3[y, x], y, x, 1))
    for _ in range(1500): blades.append((r.uniform(7.2, 8.9), r.uniform(400, 440), r.uniform(-10, 650), 2))          # those that grow below the picture's edge
    blades.sort(key=lambda b: -b[0])
    U = r.random((len(blades), 5)); done = False
    way = lambda x, y: np.exp(-((x - np.interp(y, [8, 14, 20, 28, 36, 46, 56], [5.2, 6.5, 8.6, 10.2, 11.0, 12.6, 17.5])) / (.55 + .012 * y)) ** 2)           # the trodden way to the house
    for (d, y, x, kind), (u, v, w, a, b) in zip(blades, U):
        if not done and d < 18.2: bramble(); fox(); done = True
        xi, yi = int(min(max(x, 0), W - 1)), int(min(y, H - 1))
        wx, wy = (x - CX) / F * d, d
        g = gust(wx, wy); sh = s[yi, xi] + (u - .5) * .42; tr = way(wx, wy)
        sat = np.exp(-((wx + 1.55) / 1.15) ** 4 - ((d - 12.4) / 1.5) ** 4); hid = np.exp(-((x - FOX[0] - 16) / 26) ** 4) * (14 < d < 18.2)
        L = F / d * (.20 + .26 * v) * (1 + .25 * patch(wx * .8 + 9, wy)) * (1 - .62 * tr) * (1 - .72 * sat) * (1 - .55 * hid); sh += .16 * tr
        if L < 2: L = 2
        lean = (.35 + .5 * w) * (1 if a > .12 else -.5)
        n = int(L * 1.25) + 1
        ph = int(np.floor(g * GUST + (b - .5) * .9)) % GUST
        thick = kind and L > 24 and a < .45
        for t in np.linspace(0, 1, n):
            xx, yy = int(x + lean * L * .55 * t ** 2), int(y - L * t * (1 - .14 * t))
            if not (0 <= xx < W and 0 <= yy < H) or D3[yy, xx] < d - .4: continue
            if kind == 0:
                lv = int(sh * (NM + .6) + (t - .45) * 2.0)
                I[yy, xx] = SLOT['mdark'][0] if lv < 1 else SLOT['mid'][0] + (min(lv, NM) - 1) * GUST + ph
            else:
                lv = int(sh * (NG + .2) + (t - .60) * 3.0)
                p = SLOT['dark'][0] if lv < 1 else SLOT['grass'][0] + (min(lv, NG) - 1) * GUST + ph
                I[yy, xx] = p
                if thick and t < .6 and xx + 1 < W: I[yy, xx + 1] = SLOT['dark'][0] if lv < 2 else p - GUST
    return s


def bramble():
    cx, cy, rx, ry = BUSH; r = np.random.default_rng(180); ph = r.uniform(0, 6.28, 3)
    u, v = (X - cx) / rx, (Y - cy) / ry; a = np.arctan2(v, u)
    e = .96 + .15 * np.sin(3 * a + ph[0]) + .11 * np.sin(7 * a + ph[1]) + .08 * np.sin(17 * a + ph[2])
    it = (np.hypot(u, v) < e) & (D3 > 17) & (Y < cy + ry * .55)
    I[it] = SLOT['dark'][0]
    for _ in range(2600):
        t, q = r.uniform(0, 6.28), r.random() ** .42
        ed = .96 + .15 * np.sin(3 * t + ph[0]) + .11 * np.sin(7 * t + ph[1]) + .08 * np.sin(17 * t + ph[2])
        x, y = cx + np.cos(t) * rx * q * 1.05 * ed, cy + np.sin(t) * ry * q * 1.05 * ed
        hollow = np.hypot((x - FOX[0] - 19) / 24, (y - FOX[1] - 14) / 16)                                             # leave its mouth dark
        if hollow < .82 + r.normal(0, .12) and r.random() > .10 + .22 * hollow ** 2 or y > cy + ry * .5 or (-2 < x - FOX[0] < 19 and -2 < y - FOX[1] < 13): continue
        lv = 1 if hollow < .9 else int(np.clip(.50 - .40 * np.sin(t) * q + r.normal(0, .17), 0, .99) * 4)
        if lv < 1: continue
        p = SLOT['grass'][0] + (lv - 1) * GUST + int(np.floor(gust((x - CX) / F * 20, 20) * GUST + r.normal(0, 2.2))) % GUST
        for i in range(int(r.integers(2, 5))):
            if 0 <= int(x) + i < W and D3[int(y), int(x) + i] > 17: I[int(y), int(x) + i] = p
    for k in range(46):                                                                             # canes arching over, some hanging across its mouth
        x0 = cx + r.uniform(-.8, .8) * rx; reach, fall, up = r.uniform(9, 30) * r.choice([-1, 1]), r.uniform(8, 26), r.uniform(2, 8); y0 = cy - ry * np.sqrt(max(0, 1 - ((x0 - cx) / rx) ** 2)) * r.uniform(.35, 1.02)
        lv = int(r.choice([1, 2, 2, 3])); p = SLOT['grass'][0] + (lv - 1) * GUST + int(np.floor(gust((x0 - CX) / F * 20, 20) * GUST + r.normal(0, 2.2))) % GUST
        for t in np.linspace(0, 1, 70):
            x, y = int(x0 + reach * t), int(y0 - up * 4 * t * (1 - t) + fall * t * t)
            if FOX[0] + 1 < x < FOX[0] + 25 and y > FOX[1] - 2 or not (0 <= x < W) or D3[y, x] < 17 or y > cy + ry * .5: continue
            I[y, x] = p
            if int(t * 70) % 6 == 0:
                for q in (-1, 1): I[y + (q > 0), min(max(x + q, 0), W - 1)] = p + (GUST if lv < 4 else 0)


# o O d: fur, fur in the light, fur in shade; w v: white, white in shade; k: dark; e: the eyes; n: the nose
SITTING = """
....k.........k...........
....kO.......Ok...........
...kdOO.....OOdk..........
...kdoO.....Oodk..........
...kdooOOOOOoodk..........
...oooOOOOOOOooo..........
..oooooOOOOOooooo.........
..oooeeoOOOoeeooo.........
..ookeeoOOOoeekoo.........
..wwwoooOOOooowww.........
...wwwwoOOOowwww..........
....wwwwnnnwwww...........
......wwwnwww.............
.....dvwwwwwvd............
....ddwwwwwwwdoo..........
....dowwwwwwwooOO.........
....oowwwwwwwoooOO........
....ooowwwwwooooooO.......
....oooowwwoooooooOO......
....ooooowooooodoooO......
....oodooooooodooooOO.....
....okdoookoodoooooOO.....
....kk.dook.oodooooOo.....
....kk..kkk.odooooooo.....
....kk..kkk..dooooood.....
....kkk.kkkk.ddoooodd.....
""".strip('\n').split('\n')


def fox():
    """Drawn only over the one dark colour under the bramble, so every slot of it can wear exactly that."""
    s, dark = SLOT['fox'][0], SLOT['dark'][0]; x0, y0 = FOX
    def dot(x, y, p):
        if 0 <= x < W and 0 <= y < H and I[y, x] == dark: I[y, x] = p
    t0 = SLOT['tail'][0]
    for pose, path in enumerate((((19, 22), (25, 24), (31, 24), (37, 21), (40, 16)), ((19, 21), (25, 20), (30, 15), (32, 8), (30, 2)))):
        q = np.array(path, float); tt = np.linspace(0, 1, 90)
        px_, py_ = (gaussian_filter1d(np.interp(tt * 4, range(5), q[:, k]), 9, mode='nearest') for k in (0, 1))
        for t, x, y in zip(tt, px_, py_):
            w = 1.2 + 2.7 * np.sin(np.pi * min(t * .86 + .06, 1)) ** .8
            for j in np.arange(-w, w + .5, .5):
                for i in (0, .5): dot(int(x0 + x + i + (j * .75 if pose and t > .4 else 0)), int(y0 + y + j * (.6 if pose and t > .4 else 1)), t0 + pose * 3 + (2 if t > .80 else 1 if j > w * .35 else 0))
    for y, row in enumerate(SITTING):
        for x, c in enumerate(row):
            if c != '.' and 0 <= x0 + x < W:
                k = 'oOdwvken'.index(c); p = y0 + y
                if I[p, x0 + x] == dark or t0 <= I[p, x0 + x] < t0 + 6: I[p, x0 + x] = s + k
    for k in range(8): ALIAS[s + k] = dark
    for k in range(6): ALIAS[t0 + k] = dark


def flowers(s):
    """poppies, oxeyes and thrift, in drifts"""
    r = np.random.default_rng(190); st = SLOT['petal'][0]; out = []
    ys, xs = np.nonzero((M == TURF) & (D3 < 60)); k = r.integers(0, len(ys), 5200)
    for y, x in zip(ys[k], xs[k]):
        d = D3[y, x]; wx = (x - CX) / F * d; drift = clusters(wx, d)
        if drift < .55 + .5 * r.random() - .25 * (d > 26) or r.random() > (.16 if d < 13 else .30 if d < 25 else .42): continue
        out.append((d, x, y, int(np.clip(round(1.0 + .95 * clusters(wx + 37, d) + r.normal(0, .55)), 0, 2)), r.random()))
    for _ in range(26): d = r.uniform(7, 8.8); out.append((d, r.uniform(170, 560), r.uniform(392, 420), int(r.choice([0, 0, 1, 2])), r.random()))
    for d, x, y, c, q in sorted(out, key=lambda a: -a[0]):
        y = y - F / d * (.30 + .20 * q); x = x + F / d * .10
        if not (0 <= int(y) < H) or not (3 <= x < W - 3) or D3[int(y), int(x)] < d - .4 or np.hypot((x - BUSH[0]) / 50, (y - BUSH[1]) / 30) < 1: continue
        R = F / d * (.056 if c == 0 else .050 if c == 1 else .040) * (.8 + .5 * q)
        if R < 1.1:
            px(x, y, 'petal', c * 2); 
            if R > .75: px(x + 1, y, 'petal', c * 2 + (1 if c != 1 else 0))
            continue
        for k in range(int(R * 3.4)):                                                              # a stalk
            if int(y) + k < H and D3[min(int(y) + k, H - 1), int(x)] > d - .4: px(x - k * .12, y + k, 'grass', 2 * GUST - 1 if k % 3 else 0)
        for yy in range(int(y - R - 1), int(y + R + 2)):
            for xx in range(int(x - R - 2), int(x + R + 3)):
                u, v = (xx - x) / (R * 1.15), (yy - y) / (R * .86); a, e = np.arctan2(v, u), np.hypot(u, v)
                edge = 1 + (.16 * np.cos(4 * a + q * 6) if c == 0 else .26 * np.cos(9 * a + q * 6) if c == 1 else .18 * np.cos(6 * a + q * 6))
                if e > edge:
                    if e < edge + .5 and v > 0 and 0 <= yy < H: I[yy, min(max(xx, 0), W - 1)] = SLOT['dark'][0]
                    continue
                if e < .30: px(xx, yy, 'petal', 6)
                else: px(xx, yy, 'petal', c * 2 + (1 if v > .25 + .3 * np.sin(5 * a + q * 9) else 0))
    r = np.random.default_rng(195)                                                                 # tall seeding grasses at the sides
    for _ in range(84):
        left = r.random() < .42; x = r.uniform(-12, 105) if left else r.uniform(520, 652); y, L, b = 412, r.uniform(52, 128) * (.8 if left else 1), r.uniform(.15, .55); ph = int(gust((x - CX) / 75, 7.5) * GUST + r.random()) % GUST
        lv = int(r.choice([1, 2, 2, 3]))
        for t in np.linspace(0, 1, int(L * 1.4)):
            xx, yy = int(x + b * L * t ** 2.2), int(y - L * t)
            if 0 <= xx < W and 0 <= yy < H: I[yy, xx] = SLOT['grass'][0] + (lv - 1 + (t > .6)) * GUST + ph
        for k in range(int(11 + L * .06)):
            for e in (-1, 0, 1):
                xx, yy = int(x + b * L + k * .42 * (1 + b) + e * (k % 2 + .5)), int(y - L - k * .86)
                if 0 <= xx < W and 0 <= yy < H: I[yy, xx] = SLOT['grass'][0] + min(lv + 1 + (e == 1), NG - 1) * GUST + ph


def fireflies():
    """Short tracks over the grass; a few places on each are lit at a time, so the light walks."""
    s, n = SLOT['fly']; r = np.random.default_rng(200); dark = SLOT['dark'][0]
    for k in range(40):
        d = r.uniform(8.5, 24) ; x, y = r.uniform(20, 620), HZ + F * 2.1 / d - r.uniform(0, 26); a, o = r.uniform(0, 6.28), int(r.integers(0, n)); size = 1 + (d < 16)
        for j in range(int(r.integers(7, 14))):
            a += r.normal(0, .5); x += np.cos(a) * 60 / d; y += np.sin(a) * 26 / d
            for q in range(size):
                for w in range(size):
                    xx, yy = int(x) + q, int(y) + w
                    if 0 <= xx < W and 0 <= yy < H and D3[yy, xx] > 8 and (is_at(xx, yy, 'grass') or I[yy, xx] == dark): I[yy, xx] = s + (j + o) % n
    for k in range(n): ALIAS[s + k] = dark


def is_at(x, y, name): return SLOT[name][0] <= I[y, x] < sum(SLOT[name])


# ---------------------------------------------------------------- the picture, back to front
def paint():
    I[:] = 0; ALIAS.clear(); LAMPS.clear()
    sky(); sea(); cliffs()
    for q, (x, y, w, h) in enumerate([(330, 214, 3, 4), (306, 226, 5, 6)]): LAMPS.append((x, y)); lantern(x, y, w, h, q + 1, ('sea', 'glit'))
    made()
    ys, xs = np.nonzero((M == STONE) & (Y < 178)); smoke(int(xs[ys == ys.min()].mean()) + 1, int(ys.min()) - 1)
    s = meadow(); flowers(s); crown()
    # one lantern someone hung from the long bough
    ys, xs = np.nonzero((M == BARK) & (X > 290)); k = np.argmin(np.abs(xs - 306)); x, y = int(xs[k]), int(ys[xs == xs[k]].max())
    for q in range(17): px(x, y + q, 'barkS', 0)
    LAMPS.append((x, y + 34)); lantern(x, y + 34, 11, 15, 9, ('sea',))
    fireflies(); rain()
    return I


# ---------------------------------------------------------------- light
# wind: how strong it blows; wet: how much rain hangs in the air
HOURS = [
    dict(t=0.0, name='Midnight', sky=['050818', '0a1230', '122446', '1e3a58'], amb='1c2c58', A='24506a', B='22406e', haze='14304a', glow='1d4058', gk=0., sun=0, spark=.30,
         cloud=['0a132c', '10203e', '1a3252'], deep=['040a18', '08162a', '0c2440', '14344e'], star=1., lamp=1., wind=.6),
    dict(t=2.4, name='Deep midnight', sky=['03050f', '070c24', '0e1a3a', '182c4a'], amb='1e2c5c', A='20445c', B='1c2c58', haze='102038', glow='182c4e', gk=0., sun=0, spark=.25,
         cloud=['070c20', '0c1832', '142844'], deep=['030714', '061022', '0a1c34', '102a44'], star=1., lamp=1., wind=0.),
    dict(t=4.4, name='Before dawn', sky=['141638', '2a2a58', '5a4a7c', '9a7092'], amb='2c3060', A='3c3e70', B='6a5486', haze='4a4470', glow='a87890', gk=.3, sun=0, spark=.2,
         cloud=['1f1d42', '3c345f', '7c5a80'], deep=['0a0c22', '161838', '2c2a50', '4c4068'], star=.55, lamp=1., wind=.35),
    dict(t=6.4, name='Sunrise', sky=['4a5a9c', '9a82b4', 'f0a294', 'ffdc9a'], amb='4c4670', A='4a3c50', B='ffa65c', haze='e8a08c', glow='ffd8a8', gk=.2, sun=0, spark=.3,
         cloud=['8c6494', 'f08a86', 'ffe2a8'], deep=['1c1f40', '3a3a60', '74607e', 'b88c8c'], star=0, lamp=.7, wind=.7),
    dict(t=9.2, name='Morning', sky=['2a78d8', '4c9cec', '84c4f6', 'd0ecf8'], amb='4a668c', A='64585c', B='fff0c4', haze='a8ccdc', glow='d0ecf8', gk=0., sun=0, spark=.35,
         cloud=['9cc0e0', 'e0f0fa', 'ffffff'], deep=['0c4460', '146a84', '2c94a0', '74c4bc'], star=0, lamp=.1, wind=1.),
    dict(t=10.9, name='Clouds coming', sky=['3c74ac', '6494bc', '94b4c8', 'c4d4d8'], amb='506884', A='5c5858', B='c8c4ac', haze='a8bcc8', glow='c4d4d8', gk=0., sun=0, spark=.2,
         cloud=['6c8094', 'a0b0bc', 'dce4e8'], deep=['143e54', '1e5a6c', '3a7c86', '78aca8'], star=0, lamp=.15, wind=1.15),
    dict(t=12.2, name='Rain', sky=['424e62', '58667a', '748292', '8e9aa4'], amb='4c5a70', A='343c48', B='4c5662', haze='7c8a96', glow='8e9aa4', gk=0., sun=0, spark=.05,
         cloud=['363f50', '4a5566', '667484'], deep=['1a3040', '28444e', '3c5c64', '60807e'], star=0, lamp=.6, wind=1.25, wet=1.),
    dict(t=13.7, name='After the rain', sky=['2a6cc0', '5498dc', '90c4ec', 'd4ecf4'], amb='4a668c', A='9c8868', B='fff0cc', haze='b0d0dc', glow='e4f4f8', gk=0., sun=0, spark=.5,
         cloud=['8cacc8', 'd4e4ee', 'ffffff'], deep=['0a4468', '10708c', '2a9ca6', '7cccc0'], star=0, lamp=.1, wind=.8),
    dict(t=17.6, name='Golden hour', sky=['3468b0', '74a0c8', 'e8cc9c', 'ffd878'], amb='4e5078', A='ffb450', B='8a5e50', haze='f0bc80', glow='fff2b8', gk=.8, sun=.75, spark=1.,
         cloud=['a88a9c', 'f8c08c', 'fff0b8'], deep=['1c3450', '3c5c74', '8c8c84', 'd8b884'], star=0, lamp=.45, wind=1.),
    dict(t=19.4, name='Sunset', sky=['30306c', '74488c', 'd8607c', 'f89060'], amb='443a6c', A='f0825a', B='5e3662', haze='c8607c', glow='ffd888', gk=1., sun=1., spark=1.,
         cloud=['5c3a74', 'e2566c', 'ffc070'], deep=['1c1a40', '40305e', '8c4c70', 'd87868'], star=.12, lamp=.85, wind=.9),
    dict(t=21.0, name='Blue hour', sky=['0e1644', '1e3070', '3c5494', '7c7ca8'], amb='283868', A='485c94', B='343a70', haze='34487c', glow='a88ca4', gk=.5, sun=0, spark=.4,
         cloud=['18224e', '283a70', '5a5c92'], deep=['0a1432', '142450', '28406c', '4c5c88'], star=.6, lamp=1., wind=.8),
]
EVERY = dict(t=0., name='Every hour at once', sky=['120c34', '3a2468', 'b04880', 'ffa46c'], amb='3c3a70', A='ffa050', B='2c9cae', haze='b05c84', glow='ffe090', gk=1., sun=1., spark=1.,
             cloud=['3c2a68', 'c85a88', 'ffcf86'], deep=['101038', '2a2c5c', '4c5c8c', 'c08088'], star=1., lamp=1., wind=1.1, wet=.8, open=1)

# after the 256: the colour each row of grass and leaves has when nothing blows. The page leans from it towards the gust.
ROWS = [(SLOT['grass'][0] + k * GUST, GUST) for k in range(NG)] + [(SLOT['mid'][0] + k * GUST, GUST) for k in range(NM)] + [(SLOT['leaf'][0] + k * RUSTLE, RUSTLE) for k in range(NL)]
CALM, SIZE = 256, 256 + len(ROWS)
TURN = 4.4                                # seconds from one gust to the next
CYCLES = [[*SLOT['sea'], 1.6], [*SLOT['glit'], 4.2], [*SLOT['glow'], 2.8], [*SLOT['smoke'], 1.9], [*SLOT['fly'], 1.5], [*SLOT['drip'], 13]] + [
    [SLOT['rain'][0] + k * 3, 3, 13] for k in range(PLAIN + 1)] + [[s, n, n / TURN] for s, n in ROWS]
crest10 = np.array([0., 0., .06, .24, .72, 1., .66, .22, .04, 0.]); wake10 = np.array([.50, .25, .10, 0, 0, 0, 0, .55, 1., .85])
crest5 = np.array([0., .20, 1., .55, .10]); wake5 = np.array([.6, 0, 0, .3, 1.])


def palette(h, hidden=0.):
    """hidden: 1 shows the fox, the fireflies and the rain, and closes the flowers"""
    P = np.zeros((SIZE, 3))

    def setr(name, cols):
        s, n = SLOT[name]
        assert len(cols) == n, (name, len(cols), n)
        P[s:s + n] = np.clip(cols, 0, 1)

    amb, A, B, haze = (lin(hx(h[k])) for k in ('amb', 'A', 'B', 'haze'))
    both = np.maximum(A, B) * .75 + np.minimum(A, B) * .25
    wet, wind = h.get('wet', 0), h['wind']

    def lit(name, n, key, dark, light, fog=0., lo=.16, fill=1.):
        s = np.linspace(0, 1, n)[:, None]
        a = mix(lin(hx(dark)), lin(hx(light)), s ** 1.3)
        c = a * (amb * (lo + 1.05 * s) * 1.9 * fill + key * 1.95 * (.12 + .88 * s ** 1.15))
        setr(name, srgb(mix(c, haze, fog * (.35 + .65 * s))))

    sk, glow = ramp(h['sky'], 8), hx(h['glow'])
    sky_ = [sk[b] for b in range(PLAIN)] + [mix(sk[b], glow, [0, .34, .70][g] * h['gk']) for b in range(PLAIN, 8) for g in range(3)]
    setr('sky', np.array(sky_))
    setr('sun', np.array([mix(sky_[b], mix(glow, hx('fff8d8'), q), h['sun']) for b, q in ((-4, .9), (-1, .8))]))
    setr('star', np.array([mix(sk[b], hx('f4f6ff'), h['star'] * [.95, .75, .85][b]) for b in range(3)]))
    setr('cloud', ramp(h['cloud'], 5))
    setr('far', np.array([mix(srgb(lin(hx('5c6c84')) * (amb * 2 + both * t)), hx(h['haze']), .52 + .3 * wet) for t in (.1, .35, .65, 1.)]))
    fog = .10 + .34 * wet
    lit('rockA', 5, np.maximum(A, B * .9), '8c6a56', 'e6c49c', fog); lit('rockB', 5, B, '8c6a56', 'e0c4a0', fog); lit('rockS', 6, both * .035, '80747c', 'a0949a', .14 + .34 * wet, .06)
    key = np.maximum(A, B) * .85 + both * .15
    lit('woodS', 4, both * .05, '4c3c38', 'a09080', .08, .10); lit('woodA', 4, key, '7a5440', 'e0bc94', .05, .3)
    lit('barkS', 4, both * .03, '3c2c30', '8c7a74', 0., .10, .85); lit('barkA', 3, A, '6a4638', 'd8a880', 0., .3); lit('barkB', 3, B, '6a4638', 'd8a880', 0., .3)
    lit('stone', 4, key * .62, '6c6468', 'b8aca0', .03, .12)
    L = h['lamp']
    setr('win', np.array([mix(srgb(amb * k), hx(c), np.clip(L * 1.15 - .1, 0, 1)) for k, c in ((.5, 'ffb64c'), (.35, 'ffd878'))]))
    grey = srgb(amb * .9 + both * .35)
    setr('smoke', np.array([mix(mix(grey, np.ones(3), .25), hx(h['haze']), q) for q in (.1, .5, .3)]))
    day = ramp(['2a1c1a', '6a4a38', 'b08a66', 'ccaa80', 'dcc29a', 'e8d4b0', 'f2e4c8', 'faf0dc'], 8) * (.30 + .55 * srgb(amb + both * .5).max())
    setr('lamp', mix(day, ramp(['1c0c0a', '6a2410', 'b8480e', 'e87414', 'fc9c2c', 'ffc054', 'ffe08c', 'fff6cc'], 8), L))
    dp = ramp(h['deep'], 33); d_ = lambda q: dp[(np.clip(np.asarray(q), 0, 1) * 32).astype(int)]
    water = mix(d_(.34 + .40 * np.array([0., .25, .7, 1., .6, .2])), sk[7], .12); setr('sea', water)
    spark = mix(sk[7], mix(glow, np.ones(3), .25), .75)
    setr('glit', np.array([mix(d_(.66), spark, h['spark'] * q) for q in (.12, .6, 1., .4)]))
    setr('glow', np.array([mix(water.mean(0), mix(hx('c8500c'), hx('ffc860'), q), L * (.30 + .6 * q)) for q in (1, .6, .35, .7)]))
    # grass and leaves: their own green, then what the gust does: it lays the blades over, and their pale backs catch the sky
    ink = srgb(lin(hx('2a5044')) * (amb * .62 + both * .13)); setr('dark', ink[None])
    def growth(name, n, cols, sheen, fog, crest, wake, k0, top=1.):
        s, w = SLOT[name][0], len(crest)
        for k in range(n):
            q = (k + .55) / (n - .45)
            c = lin(ramp(cols, 21)[int(q * 20)]) * (amb * (.25 + 1.15 * q) * 1.45 + key * 1.75 * top * (.05 + .75 * q ** 1.7))
            back = lin(hx(sheen)) * (amb * 1.5 + key * 1.25) * (.24 + .92 * q)
            calm = mix(c, haze, fog)
            P[CALM + k0 + k] = np.clip(srgb(calm), 0, 1)
            for j in range(w):
                g = mix(c, back, min(.74 * crest[j] * wind, .86)) * (1 - .46 * wake[j] * wind)
                P[s + k * w + j] = np.clip(srgb(mix(g, haze, fog)), 0, 1)
    growth('grass', NG, ['1c4c38', '28683a', '50903a', '98b444', 'dcd868'], 'c8dc8c', .0, crest10, wake10, 0)
    growth('mid', NM, ['2c5c40', '487c3c', '84a03c', 'd0c458'], 'd0dc94', .10 + .22 * wet, crest10, wake10, NG)
    growth('leaf', NL, ['1c5040', '30703c', '70a040', 'c4c458'], 'b4cc90', .0, crest5, wake5, NG + NM, .9)
    setr('mdark', srgb(mix(lin(hx('2c4c44')) * (amb * .62 + both * .08), haze, .08 + .18 * wet))[None])
    light = amb * 1.5 + key * .95
    shut = 0. if h.get('open') else hidden
    bud = P[CALM + 1]
    cols = []
    for c in ('f0303c', 'fff8ec', 'e070b0'):
        full, dim = srgb(lin(hx(c)) * light), srgb(lin(hx(c)) * light * .42)
        cols += [mix(full, bud, shut * .92), mix(dim, mix(bud, dim, .5), shut)]
    setr('petal', np.array(cols + [mix(srgb(lin(hx('ffc430')) * light * .9), bud, shut * .8)]))
    # what is hidden
    dusk = amb * 2.4 + key * 1.1; dusk = np.clip(mix(dusk, dusk.mean(), .55), .10, 1)
    fur = {'o': 'd86820', 'O': 'ffa850', 'd': '8c3c1c', 'w': 'fff0dc', 'v': 'b49c94', 'k': '2c1818', 'e': 'ffe080', 'n': '180c10'}
    on = np.array([srgb(lin(hx(fur[c])) * dusk) if c != 'e' else hx(fur[c]) for c in 'oOdwvken'])
    setr('fox', mix(ink, on, hidden)); setr('tail', mix(ink, np.tile(on[[0, 2, 3]], (2, 1)), hidden))
    setr('fly', np.array([mix(ink, hx('e8ff70'), q * hidden) for q in (0, 0, .10, .60, 1., .30)]))
    drop = mix(sk[7], np.ones(3), .42)
    setr('rain', np.array([mix(sky_[b], drop, q * hidden) for b in range(PLAIN + 1) for q in (0, .55, .12)]))
    setr('drip', np.array([mix(ink, drop, q * hidden) for q in (0, .42, .08)]))
    return np.round(P * 255).astype(np.uint8)


# ---------------------------------------------------------------- what the page does each frame. page.html does the same sums.
SECRETS = dict(fox=(18.7, 21.8), petal=(20.4, 30.2), fly=(25.4, 27.7), rain=(11.2, 13.3))         # from and to which hour; some run past midnight
HIDDEN = dict(fox=('fox', 'tail'), petal=('petal',), fly=('fly',), rain=('rain', 'drip'))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def shown(a, b, t): return float(max(smooth(min(q - a, b - q) / .6) for q in (t, t + 24)))


def breath(sec): return float(np.clip(.72 + .30 * np.sin(sec * .31) + .22 * np.sin(sec * .137 + 2), .2, 1.15))       # gusts come in spells


def flick(sec):
    """which way the fox holds its tail: 0 low, 1 up"""
    v = sec % 7.
    return float(smooth((v - 4.6) / .18) * (1 - smooth((v - 5.5) / .22)))


def live(t, sec=0., every=False, hide=False):
    """the 256 colours at any moment, as the page shows them"""
    if every: base = palette(EVERY, 1).astype(float)
    else:
        i = max(k for k, h in enumerate(HOURS) if h['t'] <= t); a, b = HOURS[i], HOURS[(i + 1) % len(HOURS)]
        k = (t - a['t']) / ((b['t'] or 24) - a['t'])
        base = mix(palette(a, 0).astype(float), palette(b, 0).astype(float), k); on = mix(palette(a, 1).astype(float), palette(b, 1).astype(float), k)
        if not hide:
            for name, (p, q) in SECRETS.items():
                for n in HIDDEN[name]: z = slice(SLOT[n][0], sum(SLOT[n])); base[z] = mix(base[z], on[z], shown(p, q, t))
    P = base.copy()
    for s, n, v in CYCLES:
        sh = (sec * v) % n; w = int(sh); f = sh - w
        for i in range(n): P[s + i] = mix(base[s + (i - w) % n], base[s + (i - w - 1) % n], f)
    g = breath(sec)
    for k, (s, n) in enumerate(ROWS): P[s:s + n] = P[CALM + k] + (P[s:s + n] - P[CALM + k]) * g
    s, up, ink = SLOT['tail'][0], flick(sec), P[SLOT['dark'][0]]
    P[s:s + 3] = mix(P[s:s + 3], ink, up); P[s + 3:s + 6] = mix(P[s + 3:s + 6], ink, 1 - up)
    return np.clip(np.round(P), 0, 255).astype(np.uint8)[:256]
