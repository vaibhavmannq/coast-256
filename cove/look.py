"""Plain grey look at the geometry, morning light above, evening light below: python look.py out.png"""
import pathlib, sys
import numpy as np
from PIL import Image
D = np.load(pathlib.Path(__file__).parent / 'form.npz'); rows = []
near = D['P'][..., 1] < 40
for k in (0, 1):
    s = D['N'] @ D['suns'][0] if k == 0 else np.where(near, D['N'] @ D['suns'][1], D['N'] @ D['suns'][2])
    v = .08 + .42 * D['A'] + .75 * D['L'][..., k] * np.clip(s, 0, 1); v[D['M'] < 0] = .8
    rows.append(np.clip(v, 0, 1) * 255)
Image.fromarray(np.concatenate(rows).astype(np.uint8)).resize((1280, 1600), 0).save(sys.argv[1])
