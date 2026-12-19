"""Looks at the place through every one of the 640x400 dots and asks: what is here, which way does it face, and does the
morning sun, the evening sun or the open sky reach it? Run: blender -b --factory-startup --python trace.py"""
import math
import pathlib
import time

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

here = pathlib.Path(__file__).parent
D = np.load(here / 'place.npz')
W, H, F, HZ, CX = 640, 400, 600., 160., 320.
ends = np.cumsum(D['n'])
idx = D['idx'].tolist()
polys = [idx[e - n:e] for e, n in zip(ends.tolist(), D['n'].tolist())]
t0 = time.time()
tree = BVHTree.FromPolygons(D['v'].tolist(), polys, epsilon=0.)
cam = Vector(D['cam'].tolist())
mat, cid = D['mat'], D['cid']
r = np.random.default_rng(1)
SUNS = [Vector(s).normalized() for s in ((.80, -.42, .58), (-.82, -.40, .46))]
jit = [Vector(v) * .022 for v in r.normal(0, 1, (4, 3)).tolist()]
ao = []
# cliffs outside the picture: their ragged shadow leaves one pool of sun high on the wall
rag = np.convolve(np.random.default_rng(5).normal(0, 1, 400), np.hanning(17) / 3.2, 'same') + np.convolve(np.random.default_rng(6).normal(0, 1, 400), np.hanning(5) / 5, 'same')
def over(p, k):
    s = SUNS[k]; side = 26. if k == 0 else -26.
    t = (side - p.x) / s.x
    if t <= 0: return 1.
    y, z = p.y + t * s.y, p.z + t * s.z
    top = (25.5, 21.2)[k] + 1.1 * float(np.interp(y, np.arange(400) * .35 - 70, rag))
    if k == 0: top -= 7.5 * math.exp(-((y + 13.5) / 2.6) ** 2)          # a notch: one shaft of morning sun on the steps
    else: top -= 8.5 * math.exp(-((y + 9) / 2.4) ** 2)
    return min(max((z - top) / .7 + .5, 0.), 1.)
for k in range(18):
    z = math.sqrt((k + .5) / 18); a = k * 2.399963; q = math.sqrt(1 - z * z)
    ao.append((q * math.cos(a), q * math.sin(a), z))
M = np.full((H, W), -1, np.int16); C = np.zeros((H, W), np.int32)
P = np.zeros((H, W, 3), np.float32); N = np.zeros((H, W, 3), np.float32)
L = np.zeros((H, W, 2), np.float32); A = np.ones((H, W), np.float32)
cast = tree.ray_cast
for y in range(H):
    for x in range(W):
        d = Vector(((x + .5 - CX) / F, 1., (HZ - y - .5) / F)).normalized()
        p, n, i, t = cast(cam, d)
        if p is None: continue
        if n.dot(d) > 0: n = -n
        m = int(mat[i]); M[y, x] = m; C[y, x] = cid[i]; P[y, x] = p; N[y, x] = n
        o = p + n * .012
        for k, s in enumerate(SUNS):
            if n.dot(s) > 0:
                q = over(p, k) if m != 10 else 1.
                if q > 0: L[y, x, k] = q * sum(cast(o, s + j, 80)[0] is None for j in jit) / 4
        u = n.orthogonal().normalized(); v = n.cross(u); h = 0.
        rot = ((x * 7 + y * 13) % 16) / 16 * 2.4; c, q = math.cos(rot), math.sin(rot)
        for a, b, z in ao:
            e = cast(o, u * (a * c - b * q) + v * (a * q + b * c) + n * z, 9)[3]
            h += 1 if e is None else min(e / 9, 1) ** .7 * .8
        A[y, x] = h / 18
np.savez_compressed(here / 'form.npz', M=M, C=C, P=P, N=N, L=L, A=A, suns=np.array([list(s) for s in SUNS]))
print('traced in', round(time.time() - t0), 's')
