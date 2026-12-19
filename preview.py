"""Stills of the painting for checking: python preview.py <out dir>"""
import sys

import numpy as np
from PIL import Image

import paint

out = sys.argv[1]
I = paint.paint()
hour = {h['name']: h for h in paint.HOURS}
show = [('Midnight', 0), ('Deep midnight', 1), ('Sunrise', 0), ('Morning', 1), ('Afternoon', 1), ('Golden hour', 0), ('Sunset', 1), ('Every', 1)]
hour['Every'] = paint.EVERY
S = [Image.fromarray(paint.palette(hour[n], k)[I]) for n, k in show]
sheet = Image.new('RGB', (1280, 1600))
for i, s in enumerate(S):
    sheet.paste(s, (640 * (i % 2), 400 * (i // 2)))
sheet.save(out + '/sheet.png')
for n, k in [('Deep midnight', 1), ('Every', 1), ('Afternoon', 0), ('Afternoon', 1), ('Morning', 1), ('Sunset', 1)]:
    Image.fromarray(paint.palette(hour[n], k)[I]).resize((1920, 1200), 0).save(f"{out}/big-{n.split()[0]}-{k}.png")
print('slots used', paint.USED, '- in the picture', len(np.unique(I)),
      '- hidden pixels', {k: int(((I >= paint.SLOT[k][0]) & (I < sum(paint.SLOT[k]))).sum()) for k in ('bow', 'koi', 'bird', 'vein')})
