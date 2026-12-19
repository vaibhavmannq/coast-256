"""Plain grey look at the sculpted rock under each of its four lights: python look.py out.png"""
import pathlib, sys
import numpy as np
from PIL import Image
D = np.load(pathlib.Path(__file__).parent / 'form.npz'); tiles = []
for k in range(4):
    v = D['inner'] - D['P']; v /= np.linalg.norm(v, axis=-1)[..., None] + 1e-9
    s = (D['N'] * v).sum(-1) if k == 3 else D['N'] @ D['lights'][k]
    g = .06 + .34 * D['A'] + .75 * D['L'][..., k] * np.clip(s, 0, 1); g[D['M'] < 0] = .62; tiles.append(np.clip(g, 0, 1) * 255)
a = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)])
Image.fromarray(a.astype(np.uint8)).resize((1920, 1200), 0).save(sys.argv[1])
