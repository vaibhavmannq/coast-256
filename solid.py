"""Shapes shared by the sculpted places (cove, arch): prisms, beams, worn stones, bent tubes. Metres; x right, y away, z up."""
import numpy as np
from scipy.ndimage import zoom
from scipy.spatial import Voronoi

verts, polys, mats, ids = [], [], [], []


def add(vs, fs, mat, cid):
    n = len(verts)
    verts.extend(tuple(map(float, v)) for v in vs)
    for f in fs: polys.append([n + k for k in f]); mats.append(mat); ids.append(cid)


def save(path, cam):
    v = np.array(verts, np.float32); assert np.isfinite(v).all()
    np.savez_compressed(path, v=v, n=np.array([len(p) for p in polys]), idx=np.concatenate(polys).astype(np.int32), mat=np.array(mats), cid=np.array(ids), cam=cam)
    print(len(verts), 'corners', len(polys), 'faces')


def field(seed, s, x0=-80, x1=90, y0=0, y1=180):
    """smooth random hills, about s metres across"""
    r = np.random.default_rng(seed)
    g = zoom(r.normal(0, 1, (int((y1 - y0) / s) + 4, int((x1 - x0) / s) + 4)), 8, order=3)
    g = (g - g.mean()) / g.std()
    def at(x, y):
        a, b = np.clip((np.asarray(y) - y0) / s * 8, 0, g.shape[0] - 1.001), np.clip((np.asarray(x) - x0) / s * 8, 0, g.shape[1] - 1.001)
        i, j = a.astype(int), b.astype(int); p, q = a - i, b - j
        return (g[i, j] * (1 - q) + g[i, j + 1] * q) * (1 - p) + (g[i + 1, j] * (1 - q) + g[i + 1, j + 1] * q) * p
    return at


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


def prism(p, z0, z1, mat, cid, tilt=(0, 0), shrink=1., slide=(0, 0)):
    c = p.mean(0); q = c + (p - c) * shrink; n = len(q)
    top = z1 + (q - c) @ np.asarray(tilt)
    add([(*a, z0) for a in q] + [(*(a + slide), z) for a, z in zip(q, top)],
        [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)] + [list(range(n, 2 * n)), list(range(n))[::-1]], mat, cid)


def box(x0, x1, y0, y1, z0, z1, mat, cid=0): prism(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float), z0, z1, mat, cid)


def tube(points, radii, mat, cid=0, sides=9, rough=0., seed=0):
    """a round limb along a line of points, its bark in ridges if rough"""
    r = np.random.default_rng(seed); P = np.array(points, float); n = len(P)
    d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    u = np.cross(d[0], (0, 1, 0) if abs(d[0][1]) < .9 else (1, 0, 0)); rings = []
    ridge = r.normal(0, 1, sides) * rough
    for k in range(n):
        u = u - d[k] * (u @ d[k]); u /= np.linalg.norm(u); v = np.cross(d[k], u)
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        q = radii[k] * (1 + ridge + r.normal(0, rough * .35, sides))
        rings.append(P[k] + np.cos(a)[:, None] * u * q[:, None] + np.sin(a)[:, None] * v * q[:, None])
    add(np.concatenate(rings), [[k * sides + i, k * sides + (i + 1) % sides, (k + 1) * sides + (i + 1) % sides, (k + 1) * sides + i] for k in range(n - 1) for i in range(sides)] + [list(range((n - 1) * sides, n * sides))], mat, cid)


def beam(a, b, r, mat, cid=0, sides=6): tube([a, b], [r, r * .9], mat, cid, sides)


def boulder(x, y, z, rx, ry, rz, mat, cid, seed, rough=.22, n=(18, 11), cuts=14):
    """a worn lump: a ball cut by a few flat planes, then roughened"""
    r = np.random.default_rng(seed)
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n[0], endpoint=False), np.linspace(.02, np.pi - .02, n[1]))
    d = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3)
    q = np.ones(len(d))
    for _ in range(cuts):
        m = r.normal(0, 1, 3); m /= np.linalg.norm(m); q = np.minimum(q, r.uniform(.66, .92) / np.maximum(d @ m, 1e-3))
    k = r.normal(0, 1, (4, 3)) * 2.2
    q = q * (1 + rough * .30 * np.sin(d @ k.T + r.uniform(0, 6, 4)).sum(1) + rough * .10 * r.normal(0, 1, len(d)))
    fs = [[j * n[0] + i, j * n[0] + (i + 1) % n[0], (j + 1) * n[0] + (i + 1) % n[0], (j + 1) * n[0] + i] for j in range(n[1] - 1) for i in range(n[0])]
    add(d * q[:, None] * (rx, ry, rz) + (x, y, z), fs, mat, cid)
