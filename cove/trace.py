"""As sculpt/trace.py, for the cove: what each of the 640x400 dots is, which way it faces, and whether the morning sun
(behind us, to the left), the evening sun (ahead, low over the sea; a little to the left for the cliffs) and the open sky reach it.
Run: blender -b --factory-startup --python trace.py"""
import math
import pathlib
import time

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

here = pathlib.Path(__file__).parent
D = np.load(here / 'place.npz')
W, H, F, HZ, CX = 640, 400, 600., 198., 320.
ends, idx = np.cumsum(D['n']), D['idx'].tolist()
t0 = time.time()
tree = BVHTree.FromPolygons(D['v'].tolist(), [idx[e - n:e] for e, n in zip(ends.tolist(), D['n'].tolist())], epsilon=0.)
cam, mat, cid = Vector(D['cam'].tolist()), D['mat'], D['cid']
r = np.random.default_rng(1)
SUNS = [Vector(s).normalized() for s in ((-.55, -.62, .56), (.30, .86, .36), (-.90, -.12, .30))]
jit = [Vector(v) * .02 for v in r.normal(0, 1, (4, 3)).tolist()]
ao = []
for k in range(18):
    z = math.sqrt((k + .5) / 18); a = k * 2.399963; q = math.sqrt(1 - z * z); ao.append((q * math.cos(a), q * math.sin(a), z))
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
        M[y, x] = mat[i]; C[y, x] = cid[i]; P[y, x] = p; N[y, x] = n
        o = p + n * .02
        for k, s in enumerate((SUNS[0], SUNS[1] if p.y < 40 else SUNS[2])):
            if n.dot(s) > 0: L[y, x, k] = sum(cast(o, s + j, 120)[0] is None for j in jit) / 4
        u = n.orthogonal().normalized(); v = n.cross(u); h = 0.
        rot = ((x * 7 + y * 13) % 16) / 16 * 2.4; c, q = math.cos(rot), math.sin(rot); far = 2.5 if t < 45 else 9
        for a, b, z in ao:
            e = cast(o, u * (a * c - b * q) + v * (a * q + b * c) + n * z, far)[3]
            h += 1 if e is None else min(e / far, 1) ** .7 * .8
        A[y, x] = h / 18
np.savez_compressed(here / 'form.npz', M=M, C=C, P=P, N=N, L=L, A=A, suns=np.array([list(s) for s in SUNS]))
print('traced in', round(time.time() - t0), 's')
