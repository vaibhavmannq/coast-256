"""Coast in 256 colours: the arch, where the lanterns reach the sea.

One still picture of slot numbers and a palette for each hour, as before. New here: the moon. It is painted at every place it will
ever be, the places overlapping like scales; every scale knows which of the moons it belongs to, and which piece of sky it covers.
Lighting one moon after another makes it cross the sky, go behind the rock and shine through the opening. The ship, the house in the
water and the lanterns that rise wear the colour of the dot they cover.
"""
import pathlib
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here.parent))
from kit import *

FORM = np.load(here / 'form.npz')
M, P3, N3, SUN, SKYL = (FORM[k] for k in 'MPNLA')
ARCH, RUBBLE, STACK, FORE, STEP = range(5)
HZ, CX, F = 232, 320., 600.
SUNX = 322                                # where the sun comes up: in the opening, on the horizon
SOLID, D3 = M >= 0, np.where(M >= 0, P3[..., 1], 1e3)
TOP = N3[..., 2] > .62
PLAIN, NB = 5, 8
ALIAS, LAMPS = {}, []                     # hidden slot -> the slot whose live colour it wears


def line(pts, seed=0, amp=0.):
    p = np.interp(np.arange(W), *zip(*pts))
    return p + gaussian_filter1d(np.random.default_rng(seed).normal(0, 1, W), 9) * amp * 4 if amp else p


def ragged(pts, seed, amp): return line(pts, seed, amp) + gaussian_filter1d(np.random.default_rng(seed + 1).normal(0, 1, W), 2) * amp * 1.3


# ---------------------------------------------------------------- the sky, worked out first: the moon has to know what it covers
COAST = ragged([(0, 158), (18, 160), (34, 172), (58, 181), (78, 199), (100, 209), (124, 221), (150, 229), (172, 234), (640, 236)], 3, .9)
LOWC = line([(0, 204), (40, 210), (84, 221), (118, 229), (140, 234), (640, 236)], 5, .7)
OVER = line([(0, 236), (470, 236), (500, 231), (560, 227), (640, 222)], 7, .5)


def heights():
    warp = 4 * np.sin(X / 85 + .9) + 2.5 * np.sin(X / 35)
    v = np.clip((Y + warp * .5 + 4) / 234 * NB - .5, 0, NB - 1)
    band = np.clip(np.floor(v) + (np.clip((v % 1 - .5) * 1.7 + .5, 0, 1) > BAYER), 0, NB - 1).astype(int)
    g = np.maximum(3.2 * np.exp(-np.hypot((X - SUNX) / 33, (Y - 230) / 34) ** 2) - .55, 0)
    g = np.clip(np.floor(g) + ((g % 1) > np.roll(BAYER, (1, 2), (0, 1))), 0, 2).astype(int)
    return band, np.where(band < PLAIN, band, PLAIN + (band - PLAIN) * 3 + g)                         # height, and the sky slot


BAND, SKYSLOT = heights()
CLEAR = ~SOLID & (Y < HZ) & (Y < COAST[None, :]) & (Y < OVER[None, :])                               # nothing but sky

# ---------------------------------------------------------------- the moon's places
RAD, STRIDE = 14.2, 16.5
_th = np.linspace(0, np.pi, 4000); _px, _py = 343 - 285 * np.cos(_th), 252 - 94 * np.sin(_th)
_len = np.concatenate([[0], np.cumsum(np.hypot(np.diff(_px), np.diff(_py)))])
COUNT = int(_len[-1] / STRIDE) + 1
MOONS = np.stack([np.interp(np.arange(COUNT) * STRIDE, _len, q) for q in (_px, _py)], 1)
COVER = [(np.hypot(X + .5 - x, Y + .5 - y) < RAD) for x, y in MOONS]
SEEN = np.array([(c & CLEAR).sum() / c.sum() for c in COVER])                                         # how much of each moon the rock leaves free
_u = np.linspace(0, 1, 4000); _w = _u - .045 * np.sin(4 * np.pi * _u)                                   # it lingers in the opening and hurries behind the rock
RISE, SET = 18.4, 30.1                    # hours
WHEN = RISE + (SET - RISE) * np.interp(np.arange(COUNT) / (COUNT - 1), _w, _u)                           # when each place has its turn


FIRST, LAST = np.full((H, W), -1), np.full((H, W), -1)
for _k, _c in enumerate(COVER): FIRST[_c & (FIRST < 0)] = _k; LAST[_c] = _k


def scales():
    """splits the moon's way into pieces: same moons, same sky behind -> one slot"""
    first, last = FIRST, LAST; it = (first >= 0) & CLEAR; under = SKYSLOT.copy(); cells = {}
    for a, b in sorted(set(zip(first[it].tolist(), last[it].tolist()))):
        m = it & (first == a) & (last == b); v, n = np.unique(under[m], return_counts=True)
        keep = v[n >= max(3, n.sum() * .035)] if (n >= max(3, n.sum() * .035)).any() else v[[n.argmax()]]
        for q in v[~np.isin(v, keep)]: under[m & (under == q)] = keep[np.abs(keep - q).argmin()]          # a stray dot or two takes its neighbours' sky
        for q in keep: cells[(a, b, int(q))] = m & (under == q)
    return cells


CELLS = scales()

near_moon = np.min([np.hypot(X - x, Y - y) for x, y in MOONS], 0)
COVERED = noise(130, 12, 231, 4) * .72 + noise(46, 7, 232, 3) * .28 - .22 * np.abs(Y - 74) / 80 - .35 * np.clip(1 - (near_moon - RAD - 2) / 16, 0, 1) - .562 - .07 * np.exp(-((X - 300) / 190) ** 2 - ((Y - 30) / 34) ** 2)
CLOUD = (COVERED > (BAYER - .5) * .035) & CLEAR & (near_moon > RAD + 2)

# ---------------------------------------------------------------- where the last lanterns rise
# Each way up is cut in pieces, and the pieces take turns: one in three is lit, then the next one up. So a few slots make an endless stream
# of lanterns. Pieces are told apart by the sky they cover, and where they cross the moon's way, by the moons they lie on.
TURNS, STEP_UP, ROOM = 3, 11, 32
_r = np.random.default_rng(210)
WAYS = [(x, x + _r.uniform(-5, 5), int(230 - _r.integers(0, 9)), 118, _r.uniform(0, 6.28), int(_r.integers(0, 4))) for x in (290, 303, 337, 352, 372, 389)]                # through the opening
WAYS += [(x, 320 + (x - 320) * 1.75 + _r.uniform(-12, 12), int(74 - _r.integers(0, 12)), _r.uniform(3, 22), _r.uniform(0, 6.28), int(_r.integers(0, 4))) for x in np.linspace(205, 445, 17) + _r.uniform(-6, 6, 17)]   # out from behind the arch


def rising():
    """(turn, sky slot, first moon, last moon) -> dots"""
    free = CLEAR & ~CLOUD & (np.hypot(X - SUNX, Y - 224) > 13) & ~((X > 366) & (X < 396) & (Y > 214)); out = {}
    for x0, x1, y0, y1, o, turn in WAYS:
        for k in range(int((y0 - y1) / STEP_UP) + 1):
            y = y0 - k * STEP_UP; s = (y0 - y) / (y0 - y1); x = x0 + (x1 - x0) * s + 2.4 * np.sin(y / 17 + o)
            w, h = (5, 6) if y > 196 else (4, 5) if y > 160 else (3, 4) if y > 48 else (3, 3) if y > 26 else (2, 2)
            for yy in range(y - h, y):
                for xx in range(int(x), int(x) + w):
                    if w > 3 and xx in (int(x), int(x) + w - 1) and yy in (y - h, y - 1): continue      # rounded, like paper
                    if 0 <= xx < W and 0 <= yy < H and free[yy, xx]: out.setdefault(((k + turn) % TURNS, int(SKYSLOT[yy, xx]), int(FIRST[yy, xx]), int(LAST[yy, xx])), []).append((yy, xx))
    best = sorted(out, key=lambda k: -len(out[k]))[:ROOM]               # a dot without a slot of its own is left out: nothing may show before its time
    print('rising: dots kept', sum(len(out[k]) for k in best), 'of', sum(map(len, out.values())), 'kinds', len(out))
    return {k: out[k] for k in best}


LIFTS = rising()
GROUPS, GW, GX = 12, 41., 56.             # the light on the water stands in columns, one for each stretch of sky
# The lanterns on the water have to leave without a trace, so each of their dots knows which slot it covers: three moments of the near waves, two
# columns of light with two slots each, three moments of the far waves. Three brightnesses over the first seven, two over the last three.
FLOATS = [(lv, u) for lv in range(3) for u in range(7)] + [(lv, u) for lv in (0, 2) for u in (7, 8, 9)]
UNDER = [('seaN', 0), ('seaN', 2), ('seaN', 4), ('road', 12), ('road', 13), ('road', 14), ('road', 15), ('seaF', 0), ('seaF', 2), ('seaF', 4)]
TABLE = [('sky', PLAIN + 9), ('star', 4), ('cloud', 4), ('sun', 2), ('far', 5), ('rockF', 5), ('rockL', 4), ('rockR', 4), ('rockC', 4), ('rockS', 5), ('moss', 5),
         ('lamp', 8), ('float', len(FLOATS)), ('glow', 3), ('seaF', 6), ('seaN', 6), ('seaD', 4), ('road', GROUPS * 2), ('house', 6), ('ship', 4), ('rise', len(LIFTS)), ('moon', len(CELLS))]
USED = slots(TABLE)


# ---------------------------------------------------------------- painting
def sky():
    s = SLOT['sky'][0]
    I[:] = s + SKYSLOT
    r = np.random.default_rng(8); way = np.any(COVER, 0)
    for _ in range(620):
        x, y = r.integers(0, W), int(r.random() ** 1.15 * 165)
        if BAND[y, x] < 4 and not way[y, x]: I[y, x] = SLOT['star'][0] + BAND[y, x]
    disc = np.hypot(X - SUNX, (Y - 224) * 1.02)
    m = (disc < 11.5) & CLEAR & ~way
    I[m] = (s + PLAIN + (np.maximum(BAND, 6) - PLAIN) * 3 + 2)[m]; m &= disc < 10; I[m] = (SLOT['sun'][0] + (BAND == 7))[m]
    put(CLOUD, 'cloud', .42 + (COVERED - np.roll(COVERED, 4, 0)) * 5.5 + COVERED * 1.4, .9)


def coast():
    """The far shore, and on it, very small, the places the lanterns have come from."""
    for p, sd, base, hgt in ((COAST, 3, .80, 60), (OVER, 7, .55, 18), (LOWC, 5, .42, 34)):
        slope = np.gradient(gaussian_filter(noise(9, 18, 50 + sd, 3), .9), axis=1) * 11
        m = (Y > p[None, :]) & (Y < HZ) & ~SOLID
        put(m, 'far', base - (Y - p[None, :]) / hgt * .42 + slope + .15 * (noise(4, 3, 60 + sd) - .5), .9)
    for y in range(172, 217):                                          # the falls
        for x in (27, 28) if y < 206 else (26, 27, 28, 29): px(x + (y > 190), y, 'far', 4)
    for x in range(23, 34): px(x, 217, 'far', 4 if x % 3 else 3)
    for y in range(212, 216): px(44, y, 'far', 0); px(45, y, 'far', 0)                                  # the house in the cove
    for x in range(42, 48): px(x, 211, 'far', 0)
    px(44, 213, 'lamp', 6); px(45, 213, 'lamp', 5)
    for q, w in enumerate((1, 1, 2, 3, 4, 5)):                                                         # the beacon on its islet
        for x in range(136 - w, 137 + w): px(x, 226 + q, 'far', 0 if q else 1)
    for y in range(221, 226): px(136, y, 'far', 3)
    px(136, 220, 'lamp', 6); px(137, 220, 'lamp', 5)


def water():
    it = ~SOLID & (Y >= HZ)
    q = np.log(np.maximum(Y - HZ + 2., 1)) * 8.5
    wob = noise(60, 4, 41, 2) * 7 + noise(17, 2, 42) * 1.7
    ph = np.floor((q * .55 + wob + (BAYER - .5) * .10) * 6 / 2.2).astype(int) % 6
    near = np.clip((Y - 240) / 70, 0, 1) > .22 + .56 * noise(15, 2, 49, 2) + (BAYER - .5) * .12
    I[it] = np.where(near, SLOT['seaN'][0] + ph, SLOT['seaF'][0] + ph)[it]
    # the stone upside down: whole near its foot, drawn out and broken towards us
    body = np.isin(M, (ARCH, RUBBLE, STACK)); foot = np.array([np.nonzero(body[:, x])[0].max() if body[:, x].any() else 0 for x in range(W)])
    foot = np.where(foot > 244, foot, np.where(body[:, np.arange(W)].any(0), 259, 0))                  # in the opening the stone overhead is mirrored too, far down
    cut = noise(26, 1.7, 45, 1)
    MIR = np.zeros((H, W), bool); wander = noise(40, 2.2, 46, 2)
    for y in range(HZ, H):
        d = np.clip((y - 258) / 140, 0, 1); sway = (1.2 + 9 * d) * np.sin(y * (.95 - .35 * d) + 2.2 * np.sin(y / 11)) * .55
        xx = np.clip(np.arange(W) + sway + (5 + 16 * d) * (wander[y] - .5), 0, W - 1).astype(int); b = foot[xx]
        yy = np.clip(2 * b - y, 0, H - 1)
        MIR[y] = (b > 0) & (y > b) & body[yy, xx] & (cut[y] < .93 - .30 * d)
    m = MIR & it; I[m] = (SLOT['seaD'][0] + ph * 4 // 6)[m]
    # light on the water, in columns; it widens towards us
    r = noise(24, 3, 47, 2) - .5
    col = np.clip(np.floor((X - CX + (X - CX) * .0 + r * (10 + (Y - HZ) * .42) + CX - GX) / GW + .5), 0, GROUPS - 1).astype(int)
    dash = noise(11, 1.25, 43) + .20 * (noise(34, 3, 44) - .5); depth = np.clip((Y - HZ) / 168, 0, 1)
    m = it & (dash > .60 + .05 * depth + .26 * MIR) & (X > GX - 40)
    I[m] = (SLOT['road'][0] + col * 2 + (np.floor(dash * 23).astype(int) + X // 9 + Y) % 2)[m]
    edge = np.zeros((H, W), bool)                                       # a bright thread where stone meets water
    for d in (1, 2): edge |= np.roll(SOLID, d, 0) & it
    edge &= noise(7, 2, 48) > .46; I[edge] = (SLOT['seaF'][0] + (X // 4 + Y) % 6)[edge]
    return MIR


def stone():
    L, z = FORM['lights'], P3[..., 2]
    v = FORM['inner'] - P3; v = v / (np.linalg.norm(v, axis=-1)[..., None] + 1e-9)
    nl = [np.clip(N3 @ L[k], 0, 1) for k in range(3)] + [np.clip((N3 * v).sum(-1), 0, 1)]
    near = D3 < 30; big, small = noise(26, 20, 81, 3) - .5, noise(3, 2, 82) - .5
    wet = np.clip((np.where(near, .0, 1.5) + .9 * noise(22, 4, 83, 2) - z) / np.where(near, .5, 1.2), 0, 1)
    s0, s1 = FORM['steps'][0], FORM['steps'][-1]; way = (s1 - s0)[:2] / 8                             # each step: a pale lip, then the dark drop to the next
    u = ((P3[..., :2] - s0[:2]) @ way / (way @ way)) % 1; on = M == STEP
    tread = on * (.16 - .62 * ((u > .557) & (u < .72)) + .30 * ((u > .42) & (u <= .557)) - .30 * (N3[..., 2] < .5))
    curve = np.clip(gaussian_filter(SKYL, 2.2) - SKYL, -.2, .2)                                          # darker in the folds, lighter on their backs
    base = .05 + .78 * np.clip(SKYL * 1.12, 0, 1) ** 1.5 + .18 * N3[..., 2] + .10 * N3[..., 0] + .24 * big + .10 * small - 1.6 * curve - .34 * wet + tread
    put(SOLID, 'rockS', base - .10 * near, .7)
    lit = lambda k, t=.5: (SUN[..., k] * np.clip(nl[k] * 5, 0, 1) > .12 + BAYER * .76) & SOLID
    tone = .30 * big + .14 * small - 1.5 * curve - .45 * wet + tread
    put(lit(0), 'rockF', .00 + .84 * nl[0] + tone, .7)
    put(lit(1) & (nl[1] > .16), 'rockL', .02 + .95 * nl[1] + tone, .7)
    put(lit(2) & (nl[2] > .16) & ~(lit(1) & (nl[1] > nl[2])), 'rockR', .02 + .95 * nl[2] + tone, .7)
    put(lit(3) & (nl[3] > .12), 'rockC', .10 + .95 * nl[3] + tone, .7)
    deep = SOLID & (SKYL < .24 + .12 * noise(5, 5, 84)); I[deep] = SLOT['rockS'][0]
    # turf on its back, hanging over the edges
    g = (M == ARCH) & (z > 17.5) & (N3[..., 2] > .30 + .5 * (noise(12, 6, 85, 2) - .5)) & (SUN[..., 3] < .5) & (Y < 118)
    put(g, 'moss', .36 + .25 * SUN[..., 0] + .9 * (noise(3, 2, 86) - .5), .8)
    put(np.isin(M, (STACK,)) & (N3[..., 2] > .55) & (z > 6) & (noise(6, 3, 87, 2) > .42), 'moss', .40 + .7 * (noise(3, 2, 88) - .5), .8)
    rim = np.array([np.argmax(M[:200, x] == ARCH) if np.any(M[:200, x] == ARCH) else H for x in range(W)])
    for x0, x1, ln, sd in [(186, 224, 24, 1), (216, 262, 34, 2), (256, 300, 20, 3), (296, 346, 15, 4), (340, 392, 27, 5), (386, 440, 36, 6), (428, 462, 22, 7)]:
        drape(x0, x1, lambda x: min(rim[min(max(int(x), 0), W - 1)], 120) + 2, ln, 'moss', .40, 900 + sd)
    r = np.random.default_rng(89)
    for x0 in (303, 309, 358, 365, 384):                                                                  # a few strands down into the opening
        ys = np.nonzero((M[100:200, x0] == ARCH))[0]
        if not len(ys): continue
        y0 = 100 + int(ys.max()); n = int(r.integers(9, 22))
        for q in range(-5, n):
            px(x0, y0 + q, 'moss', 1)
            if q < n - 3 and q % 2: px(x0 + (1 if q % 4 == 1 else -1), y0 + q, 'moss', 2 if q % 4 == 1 else 0)
    weed = SOLID & ~on & (wet > .35) & (noise(6, 3, 91, 2) > np.where(near, .56, .50)) & (z < np.where(near, .5, 1.5)); put(weed, 'moss', .10 + .25 * noise(3, 2, 92), .8)


def house(MIR):
    """It stands at the foot of the rock, but only in the water: upside down from the shoreline, drawn out, pulled apart by the ripples towards us,
    its windows running down the water as light. Its dots keep the two waves they cover; where a bright wave crosses, the wave wins."""
    s, d0 = SLOT['house'][0], SLOT['seaD'][0]; cx, top, tall = 452, 266, 1.5
    v = (Y - top) / tall; deep = np.clip((Y - top) / 66, 0, 1)            # v: height on the house, 0 at its feet
    band = (Y + (noise(30, 3, 71, 2) * 3).astype(int)) // 2              # ripples two dots high, each pulled its own way
    pull = np.sin(band * 1.9) * .6 + np.sin(band * .83 + 1.) * .4 + (np.random.default_rng(72).random(400)[band % 400] - .5) * 1.1
    u = X - cx + np.round(pull * (.45 + 4.6 * deep ** 1.15)); a = np.abs(u)
    wall = (v >= 4) & (v < 19) & (a < 17); roof = (v >= 19) & (v < 33) & (a < 22 - (v - 19) * 1.15); pipe = (v >= 30) & (v < 37) & (u >= 7) & (u < 11)
    feet = (v >= 0) & (v < 4) & np.isin(a, (15, 14, 5, 4)) | (v >= 3) & (v < 4.7) & (a < 19); door = (v >= 4) & (v < 14) & (a < 3)
    pane = (v >= 7.4) & (v < 15.4) & (a >= 5) & (a < 12); bars = pane & ((a == 8) | (Y == top + 17))
    trail = (v >= 15) & (v < 46) & (np.abs(a - 8.5) < 3.4 - 1.6 * deep)   # the light of each window, down the water
    gap = noise(13, 1.1, 73) + .16 * (BAYER - .5)                          # where the water shows through, more and more towards us
    kind = np.full((H, W), -1)
    kind[(wall | roof | pipe | feet) & (gap > .20 + .30 * deep)] = 1
    kind[(roof | pipe | feet | door) & (kind == 1)] = 2
    kind[pane & (gap > .20)] = 0; kind[bars] = 2
    kind[trail & (gap > .50 + .22 * deep)] = 0
    # calmer water round it, so that it can be read, but the bright waves still cross
    zone = np.hypot((X - cx) / 34, (Y - top - 30) / 40) + (noise(14, 3, 68) - .5) * .5 < 1
    q = zone & (is_('seaD') | (is_('seaN', 'seaF', 'road') & (noise(24, 1.5, 70) < .52))); I[q] = d0 + (2 * ((X // 5 + Y + (noise(16, 2, 69) * 6).astype(int)) % 2))[q]
    for o in (0, 2): m = (I == d0 + o) & (kind >= 0); I[m] = (s + kind * 2 + o // 2)[m]
    for k in range(6): ALIAS[s + k] = d0 + (k % 2) * 2


SHIP = ["..........|.......|......",
        ".........s|......s|......",
        "........ss|.....ss|......",
        ".......sss|....sss|......",
        "......ssss|...ssss|s.....",
        ".....sssss|..sssss|ss....",
        "....ssssss|.ssssss|sss...",
        "...sssssss|sssssss|ssss..",
        "..........|.......|......",
        "...ssssss.|ssssss.|sssss.",
        "...ssssss.|ssssss.|ssssss",
        "..........|.......|......",
        "hh.....o..|...o...|.o..hh",
        "hhhhhhhhhhhhhhhhhhhhhhhhh",
        ".hhhhhhhhhhhhhhhhhhhhhhh.",
        "..hhhhhhhhhhhhhhhhhhhhh.."]


def ship():
    """Hull and sails, at anchor on the horizon. By the two heights of sky they cover they have two slots, its lamps two more."""
    s, a = SLOT['ship'][0], SLOT['sky'][0] + PLAIN + 3; x0, y0 = 368, HZ - len(SHIP)
    for k, row in enumerate(SHIP):
        for j, c in enumerate(row):
            y, x = y0 + k, x0 + j
            if c != '.' and I[y, x] in (a, a + 3): I[y, x] = s + (2 if c == 'o' else 0) + (I[y, x] == a + 3)
    for k in range(4): ALIAS[s + k] = a + (k % 2) * 3


def moons():
    s, a = SLOT['moon'][0], SLOT['sky'][0]
    for k, ((i, j, q), m) in enumerate(CELLS.items()): I[m] = s + k; ALIAS[s + k] = a + q


def lifts():
    s, a = SLOT['rise'][0], SLOT['sky'][0]; is_sky = is_('sky', 'moon')
    for k, ((p, q, i, j), dots) in enumerate(LIFTS.items()):
        ALIAS[s + k] = a + q
        for y, x in dots:
            if is_sky[y, x]: I[y, x] = s + k


def paint():
    I[:] = 0; ALIAS.clear(); LAMPS.clear()
    sky(); moons(); ship(); lifts(); coast(); MIR = water(); house(MIR); stone()
    on = ('seaN', 'seaF', 'seaD', 'road'); before = I.astype(int)
    spots = [(351, 240, 1, 2), (345, 244, 2, 3), (352, 250, 2, 3), (343, 257, 3, 4), (334, 266, 4, 5), (345, 275, 5, 6), (326, 286, 6, 8), (338, 299, 7, 9), (314, 313, 9, 11), (330, 331, 10, 14), (297, 347, 12, 16), (318, 371, 15, 20), (283, 390, 17, 23)]
    for q, s in enumerate(spots): lantern(*s, q + 1, on)
    # round them the water is made of fewer kinds, with a ragged edge, so that the slots for what lies beneath suffice
    mark = is_('lamp', 'glow') & (Y > HZ); zone = gaussian_filter(mark.astype(float), 5) + .12 * (noise(9, 3, 95, 2) - .5) > .07
    was = before.copy(); at = lambda n: (was >= SLOT[n][0]) & (was < sum(SLOT[n])); far = Y < 268
    wide = zone | (gaussian_filter(mark.astype(float), 11) + .06 * (noise(14, 3, 96, 2) - .5) > .05)
    m = wide & at('seaD'); was[m] = (SLOT['seaN'][0] + (was - SLOT['seaD'][0]) * 6 // 4)[m]
    m = zone & far & at('seaN'); was[m] += SLOT['seaF'][0] - SLOT['seaN'][0]
    m = zone & ~far & at('seaF'); was[m] += SLOT['seaN'][0] - SLOT['seaF'][0]
    m = zone & at('road'); was[m] = (SLOT['road'][0] + 12 + (X > 322) * 2 + (was - SLOT['road'][0]) % 2)[m]
    kind = np.full((H, W), -1)
    for k, (n, o) in enumerate(UNDER): kind[(was == SLOT[n][0] + o) | ((was == SLOT[n][0] + o + 1) & (n != 'road'))] = k
    v = np.array([0, 0, .35, .8, 1.15, 1.5, 1.8, 2.])[np.clip(I.astype(int) - SLOT['lamp'][0], 0, 7)]; level = np.clip(np.floor(v + BAYER), 0, 2).astype(int)
    lamp, light = is_('lamp') & (Y > HZ), is_('glow'); I[:] = np.where(wide | mark, was, before)
    level = np.where(kind >= 7, (level > 0) * 2, level)
    for k, f in enumerate(FLOATS): I[lamp & (kind == f[1]) & (level == f[0])] = SLOT['float'][0] + k
    for u in range(3): I[light & (kind == u)] = SLOT['glow'][0] + u
    print('lantern dots', int(lamp.sum()), 'without a match', int((lamp & (kind < 0)).sum()))
    LAMPS.extend(s[:2] for s in spots)
    for x, y, w, h in ((244, 349, 11, 15), (112, 340, 14, 19)): LAMPS.append((x, y)); lantern(x, y, w, h, 40 + x, ('cloud',))                # two wait on the steps
    return I


# ---------------------------------------------------------------- light
# F: the sun behind us. L, R: what comes from the left and from the right of the arch. C: what comes through it.
# moon: its colour; dawn: how strongly the rising sun lights the water
HOURS = [
    dict(t=0.0, name='Midnight', sky=['050818', '0a1434', '162c58', '34547c'], amb='1e3060', F='14203c', L='34507c', R='34507c', C='a8c8f4', haze='24406a', glow='34547c', moon='fffbe6', spark=.16,
         cloud=['0c1634', '182a52', '3c5a88'], deep=['050a1c', '0a1836', '143058', '2c5480'], star=1., lamp=1.),
    dict(t=2.4, name='Deep midnight', sky=['04061a', '080f2c', '10224a', '264468'], amb='1a2a58', F='121c38', L='223660', R='7c9cd4', C='3c5c94', haze='1a3058', glow='264468', moon='fff4d4', spark=.14,
         cloud=['0a1230', '16264c', '385480'], deep=['040818', '08142e', '10284c', '24486e'], star=1., lamp=1.),
    dict(t=4.7, name='Before dawn', sky=['10143c', '2a2c64', '6c5088', 'd08c94'], amb='2c3468', F='282c54', L='443c6c', R='5c6cac', C='a86c88', haze='5c4c7c', glow='f0a890', moon='ffe2c0', spark=.2,
         cloud=['1c1c48', '4c3c70', 'b87088'], deep=['0c1030', '1c2250', '44407a', '8c6c94'], star=.6, lamp=1.),
    dict(t=6.3, name='Sunrise', sky=['3c5498', '8c84c0', 'f0a08c', 'ffdc90'], amb='444a80', F='4c4470', L='b06c74', R='c87c70', C='ffb860', haze='e89c88', glow='fff4c0', moon='fbdcc0', spark=.45, sun=1., gk=1., dawn=1.,
         cloud=['7c6ca0', 'f08c84', 'ffe0a0'], deep=['1c2450', '40447c', '8c6c8c', 'e0a090'], star=0, lamp=.7),
    dict(t=8.8, name='Morning', sky=['2a78d8', '4c9cec', '84c4f6', 'd4eef8'], amb='4c6c98', F='7c8494', L='a89c90', R='fff0c8', C='e4e0cc', haze='a8ccdc', glow='f4faf4', moon='d4eef8', spark=.55, gk=.5, dawn=.2,
         cloud=['a0c4e4', 'e4f2fa', 'ffffff'], deep=['0c4864', '14708c', '2c9aa8', '80ccc4'], star=0, lamp=.1),
    dict(t=13.0, name='Afternoon', sky=['1c68d4', '3c90ec', '74bcf8', 'c4e8fa'], amb='4a6894', F='fff0cc', L='b8ac98', R='d0c4a8', C='8c98a4', haze='a0c8dc', glow='c4e8fa', moon='c4e8fa', spark=.5,
         cloud=['94b8dc', 'dcecf8', 'ffffff'], deep=['0a4468', '10708c', '2a9ca6', '80d0c4'], star=0, lamp=.1),
    dict(t=17.0, name='Golden hour', sky=['3c70b8', '6c9ccc', 'a8c4d8', 'f0d8b8'], amb='505888', F='ffb450', L='e8985c', R='8c6058', C='6c6880', haze='d0b8a8', glow='f0d8b8', moon='f8e4d0', spark=.4,
         cloud=['a090a8', 'f4c498', 'fff0c8'], deep=['1c3c60', '34607c', '6c8c98', 'ccb49c'], star=0, lamp=.4),
    dict(t=18.9, name='Sunset', sky=['34407c', '6c5c98', 'c47ca0', 'f4a898'], amb='4c4478', F='ff7c4c', L='e8705c', R='5c3c60', C='5c4470', haze='b07898', glow='f4a898', moon='ffd8b0', spark=.3,
         cloud=['5c4880', 'd8688c', 'ffb494'], deep=['1c2048', '3c3468', '7c5484', 'd08894'], star=.1, lamp=.85),
    dict(t=20.6, name='Blue hour', sky=['0e1848', '20347c', '4458a0', '9088b8'], amb='2a3c74', F='2c3464', L='8ca0dc', R='28345c', C='3c4c80', haze='44548c', glow='9088b8', moon='ffe8c4', spark=.2,
         cloud=['182454', '34447c', '7470a8'], deep=['0a1438', '16265c', '2c447c', '5c6ca0'], star=.6, lamp=1.),
    dict(t=22.4, name='Night', sky=['070c26', '0e1c48', '1e3a70', '486894'], amb='223468', F='182448', L='98b8ec', R='283c68', C='6c8cc8', haze='2c4878', glow='486894', moon='fff8e0', spark=.18,
         cloud=['0e1a3e', '1e3262', '4a6a9c'], deep=['060e28', '0c1e44', '1a386a', '3a6090'], star=.95, lamp=1.),
]
EVERY = dict(t=0., name='Every hour at once', sky=['100c34', '34246c', '9c4488', 'ffa078'], amb='3c3c78', F='ff8c50', L='a86cd0', R='3cb4c0', C='ffd080', haze='9c5890', glow='ffe8a0', moon='fffbe6', spark=.6, sun=1., gk=1., dawn=1.,
             cloud=['34286c', 'c45890', 'ffcc90'], deep=['0c1038', '24285c', '4c5490', 'c0808c'], star=1., lamp=1.)

# after the 256: colours no dot wears by itself
AT, SIZE = {}, 256
for _k, _c in [('disc', 2), ('gleam', 2), ('flame', 2), ('wick', 1)]: AT[_k] = (SIZE, _c); SIZE += _c


def palette(h, hidden=0.):
    """hidden: 1 shows the ship and the house in the water. The moon and the rising lanterns are lit by shine()."""
    P = np.zeros((SIZE, 3))

    def setr(name, cols):
        s, n = SLOT[name] if name in SLOT else AT[name]
        assert len(cols) == n, (name, len(cols), n)
        P[s:s + n] = np.clip(cols, 0, 1)

    amb, Fr, L, R, C, haze = (lin(hx(h[k])) for k in ('amb', 'F', 'L', 'R', 'C', 'haze'))

    def lit(name, n, key, dark, light, fog=0., lo=.16, fill=1.):
        s = np.linspace(0, 1, n)[:, None]
        a = mix(lin(hx(dark)), lin(hx(light)), s ** 1.25)
        setr(name, srgb(mix(a * (amb * (lo + 1.05 * s) * 1.9 * fill + key * 1.95 * (.10 + .90 * s ** 1.2)), haze, fog * (.35 + .65 * s))))

    sk, glow = ramp(h['sky'], NB), hx(h['glow'])
    sky_ = [sk[b] for b in range(PLAIN)] + [mix(sk[b], glow, [0, .38, .78][g] * h.get('gk', 0)) for b in range(PLAIN, NB) for g in range(3)]
    setr('sky', np.array(sky_))
    setr('sun', np.array([mix(sky_[b], mix(glow, hx('fff8d8'), .8), h.get('sun', 0)) for b in (-4, -1)]))
    setr('star', np.array([mix(sk[b], hx('f4f6ff'), h['star'] * [.95, .62, .85, .5][b]) for b in range(4)]))
    setr('cloud', ramp(h['cloud'], 4))
    setr('far', np.array([mix(srgb(lin(hx('646c84')) * (amb * 2 + Fr * t * .9 + (L + R) * .12)), hx(h['haze']), .46 - .12 * t) for t in (0., .15, .4, .75, 1.5)]))
    top = lambda a, k: np.maximum(a, Fr * k)                                                            # what the moon lights, the sun behind us lights by day
    lit('rockF', 5, Fr, '7c5c54', 'e8c8a4', .04); lit('rockL', 4, top(L, .80), '7c5c54', 'e8ccac', .04); lit('rockR', 4, top(R, .74), '7c5c54', 'e8ccac', .04)
    lit('rockC', 4, top(C, .30), '80605a', 'f0d8b8', .02); lit('rockS', 5, (Fr + L + R + C) * .022, '6c6478', 'a498a4', .05, .05, .92)
    lit('moss', 5, (Fr * .60 + (L + R) * .22), '40603c', 'a4b850', .03, .12)
    lam = h['lamp']
    day = ramp(['2a1c1a', '6a4a38', 'b08a66', 'ccaa80', 'dcc29a', 'e8d4b0', 'f2e4c8', 'faf0dc'], 8) * (.30 + .55 * srgb(amb + Fr * .5).max())
    setr('lamp', mix(day, ramp(['1c0c0a', '6a2410', 'b8480e', 'e87414', 'fc9c2c', 'ffc054', 'ffe08c', 'fff6cc'], 8), lam))
    lamps = P[slice(SLOT['lamp'][0], sum(SLOT['lamp']))]; setr('float', np.array([lamps[(1, 4, 6)[lv]] for lv, _ in FLOATS])); setr('wick', np.array([[lam] * 3]))
    dp = ramp(h['deep'], 33); d_ = lambda q: dp[(np.clip(np.asarray(q), 0, 1) * 32).astype(int)]
    wave = np.array([0., .25, .7, 1., .6, .2])
    setr('seaF', mix(d_(.50 + .36 * wave), sk[7], .26)); near = mix(d_(.22 + .46 * wave), sk[4], .14); setr('seaN', near)
    dark = mix(d_(np.array([.02, .10, .24, .12])), srgb(lin(hx('7c5c54')) * (amb * .7 + Fr * .30)), .42); setr('seaD', dark)
    xs = GX + GW * np.arange(GROUPS); spark = mix(sk[7], mix(glow, np.ones(3), .3), .7)
    sunny = h.get('dawn', 0) * np.exp(-((xs - SUNX) / 38) ** 2)
    setr('road', np.array([mix(d_(.52 + .10 * q), spark, np.clip(h['spark'] * (.35 + .75 * q) * .55 + sunny[g] * (.55 + .45 * q), 0, 1)) for g in range(GROUPS) for q in (0, 1)]))
    setr('glow', np.array([hx('ffa83c')] * 3))
    moon = hx(h['moon']); setr('disc', np.array([moon * .975, moon])); setr('gleam', np.array([mix(sk[6], moon, .50), moon])); setr('flame', np.array([hx('ffb040'), hx('ffe2a0')]))
    # what is hidden
    win, wall, roof = hx('ffc058'), srgb(lin(hx('d0b89c')) * (amb * 1.9 + (L + C) * .5)), srgb(lin(hx('8478a0')) * (amb * 1.5 + L * .25))
    setr('house', np.array([mix(dark[q * 2], c * (1. - .10 * q), hidden * a) for c, a in ((win, .88), (wall, .50), (roof, .80)) for q in (0, 1)]))
    hull = srgb(lin(hx('3c3450')) * (amb * 1.2)); setr('ship', np.array([mix(sky_[b], c, hidden * a) for c, a in ((hull, .94), (hx('ffd070'), 1.)) for b in (PLAIN + 3, PLAIN + 6)]))
    return np.round(P * 255).astype(np.uint8)


CYCLES = [[*SLOT['seaF'], 1.3], [*SLOT['seaN'], 1.7], [*SLOT['seaD'], 1.2]] + [[SLOT['road'][0] + g * 2, 2, 2.1 + .37 * (g % 3)] for g in range(GROUPS)]


# ---------------------------------------------------------------- what the page does each frame. page.html does the same sums.
SECRETS = dict(house=(20.9, 23.1), rise=(25.6, 29.9), ship=(28.3, 30.3))                                 # from and to which hour; some run past midnight
LEAVE, RETURN = (26.2, 27.8), (31.2, 32.4)  # while those rise, the ones on the water go; by day they are back, unlit
LIFTOFF, ALOFT = 25.6, 28.0               # the first of them leaves the water; the last of them has


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def shown(a, b, t): return float(max(smooth(min(q - a, b - q) / .6) for q in (t, t + 24)))


def shine(P, t, sec, every, hide):
    """lights the moon of the moment, its column on the water, and the lanterns on their way up"""
    n = t if t > 12 else t + 24                                        # hours counted on through the night
    up = smooth(min(n - RISE + .5, SET + .3 - n) / .8)
    k = float(np.interp(n, WHEN, np.arange(COUNT))); i = min(int(k), COUNT - 2); f = float(smooth((k - i - .5) / .16 + .5))
    w = np.zeros(COUNT); w[i], w[i + 1] = 1 - f, f
    if hide: w[:] = 0; up = 0.
    mx, free = float(w @ MOONS[:, 0]), float(w @ SEEN) * up
    w *= up
    if every: w = (np.arange(COUNT) % 3 == 1) * 1.
    s = SLOT['moon'][0]
    for c, (a, b, q) in enumerate(CELLS): P[s + c] = mix(P[ALIAS[s + c]], P[AT['disc'][0] + q % 2], float(w[a:b + 1].sum()))
    s = SLOT['road'][0]
    for g in range(GROUPS):
        x = GX + GW * g
        q = .55 if every else free * np.exp(-((x - mx) / 30.) ** 2)
        for j in range(2): P[s + g * 2 + j] = mix(P[s + g * 2 + j], P[AT['gleam'][0] + j], q * (.82 + .18 * j))
    gone = 0. if every else float(smooth((n - LEAVE[0]) / (LEAVE[1] - LEAVE[0])) * (1 - smooth((n - RETURN[0]) / (RETURN[1] - RETURN[0]))))
    below = [SLOT[n][0] + o for n, o in UNDER]
    for k, (lv, u) in enumerate(FLOATS): P[SLOT['float'][0] + k] = mix(P[SLOT['float'][0] + k], P[below[u]], gone)
    wick = P[AT['wick'][0]][0] / 255 * (1 - gone)
    for u in range(3): P[SLOT['glow'][0] + u] = mix(P[below[u]], P[SLOT['glow'][0] + u], wick * (.52 + .26 * np.sin(sec * 3.1 + u * 2.1)))
    s, go = SLOT['rise'][0], (sec * 1.9) % TURNS
    for c, (p, q, a, b) in enumerate(LIFTS):
        base = P[ALIAS[s + c]] if a < 0 else mix(P[ALIAS[s + c]], P[AT['disc'][0] + q % 2], float(w[a:b + 1].sum()))       # on the moon's way it is moon when the moon is there
        high = 1 - min(q if q < PLAIN else PLAIN + (q - PLAIN) // 3, NB - 1) / (NB - 1)                                   # 0 at the horizon, 1 at the top
        d = abs(go - p); v = float(smooth((.5 - min(d, TURNS - d)) / .36 + .5))                                                         # whose turn it is
        v *= float(smooth((n - LIFTOFF - 1.1 * high) / .25) * smooth((ALOFT + 1.1 * high - n) / .4))
        if high > .7: v = max(v, float(smooth((n - ALOFT + .5) / .8) * smooth((29.9 - n) / .8)) * (.80 + .06 * p))              # up there they stay, as stars
        if hide: v = 0.
        if every: v = 1. if p % 2 else 0.
        P[s + c] = mix(base, P[AT['flame'][0] + (high > .5)], v)
    return P


def live(t, sec=0., every=False, hide=False):
    """the 256 colours at any moment, as the page shows them"""
    if every: base = palette(EVERY, 1).astype(float)
    else:
        i = max(k for k, h in enumerate(HOURS) if h['t'] <= t); a, b = HOURS[i], HOURS[(i + 1) % len(HOURS)]
        k = (t - a['t']) / ((b['t'] or 24) - a['t'])
        base = mix(palette(a, 0).astype(float), palette(b, 0).astype(float), k); on = mix(palette(a, 1).astype(float), palette(b, 1).astype(float), k)
        if not hide:
            for name in ('house', 'ship'): z = slice(SLOT[name][0], sum(SLOT[name])); base[z] = mix(base[z], on[z], shown(*SECRETS[name], t))
    P = base.copy()
    for s, n, v in CYCLES:
        sh = (sec * v) % n; w = int(sh); f = sh - w
        for i in range(n): P[s + i] = mix(base[s + (i - w) % n], base[s + (i - w - 1) % n], f)
    s = SLOT['house'][0]
    if not every:                                                       # the house lies on moving water: hidden, it moves with it
        q = 0. if hide else shown(*SECRETS['house'], t)
        for k in range(6): P[s + k] += (P[ALIAS[s + k]] - base[ALIAS[s + k]]) * (1 - q)
        for k in range(2): P[s + k] = mix(P[s + k], P[ALIAS[s + k]], q * (.20 + .20 * np.sin(sec * 2.6 + k * 2.4)))   # shown, its light shivers
    return np.clip(np.round(shine(P, t, sec, every, hide)), 0, 255).astype(np.uint8)[:256]
