"""A plain grey look at the sculpted place: morning, evening, and the sky's light alone. python look.py <out.png>"""
import sys, pathlib
import numpy as np
from PIL import Image
D = np.load(pathlib.Path(__file__).parent / 'form.npz'); M, N, L, A = D['M'], D['N'], D['L'], D['A']
out = []
for k in (0, 1, None):
    amb = A[..., None] * np.array([.30, .34, .50]) * (.75 + .25 * N[..., 2:3])
    c = amb if k is None else amb + (L[..., k] * np.clip(N @ D['suns'][k], 0, 1))[..., None] * np.array([1., .80, .52]) * .95
    c = np.where((M < 0)[..., None], np.array([.45, .65, .9]), c); c = np.where((M == 9)[..., None], np.array([.05, .16, .22]) + c * .1, c)
    c = np.where((M == 4)[..., None], c * [.6, .9, .4], c); c = np.where((M == 7)[..., None], [1., .7, .2], c)
    out.append((np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
Image.fromarray(np.concatenate(out[:2], 1)).save(sys.argv[1]); Image.fromarray(out[2]).save(sys.argv[1].replace('.png', '-ao.png'))
