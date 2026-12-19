"""Drawing tools shared by the pictures after the falls. A picture is 640x400 slot numbers; nothing in it moves.
Call slots([...]) first: it names the 256 palette places and clears the picture."""
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

W, H = 640, 400
Y, X = np.mgrid[0:H, 0:W]
I = np.zeros((H, W), np.uint8)
SLOT = {}
B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32
BAYER = np.tile(B4, (H // 4, W // 4))
is_ = lambda *names: np.any([(I >= SLOT[n][0]) & (I < sum(SLOT[n])) for n in names], 0)


def slots(table):
    SLOT.clear(); I[:] = 0
    at = 0
    for name, n in table: SLOT[name] = (at, n); at += n
    assert at <= 256, at
    return at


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


def glow_on(cx, base, w, h, seed, on):
    """the lantern's light on the water running past it"""
    r = np.random.default_rng(seed)
    wet = is_(*on)
    for d in range(1, int(h * 1.9)):
        half = w * .62 * (1 - d / (h * 2.4))
        for x in range(int(cx - half), int(cx + half) + 1):
            if 0 <= x < W and base + d < H and wet[base + d, x] and r.random() < .80 - .62 * d / (h * 1.9):
                px(x, base + d, 'glow', (d + int(r.random() < .3)) % 4)


def lantern(cx, base, w, h, seed, on):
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
    glow_on(cx, base, w, h, seed, on)


# ---------------------------------------------------------------- colour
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
