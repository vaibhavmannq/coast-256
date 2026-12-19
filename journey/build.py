"""Joins the four approved pictures into one page: python build.py -> ../index.html (and journey.html, the same page)
The pictures are taken as they are from the four pages, so nothing in them can change on the way."""
import base64
import json
import pathlib
import zlib

import numpy as np
from scipy.ndimage import label

here = pathlib.Path(__file__).parent
W, H = 640, 400
# page, name, hour of arrival and how many hours we stay, what is said on arrival, and where "Look closer" goes.
# One day and one night: each picture at the hours when its own trick shows best.
PLACES = [
    ('coast-256', 'Falls', 6.0, 6.2, 'The falls at first light. Some things show themselves only at their own hour. If you see one, click it.', (474, 168)),
    ('inlet', 'Inlet', 12.2, 4.7, 'The inlet at midday. The sea has pulled back.', (520, 296)),
    ('cove', 'Cove', 16.9, 4.4, 'The cove, late in the day. Watch the wind.', (236, 236)),
    ('arch', 'Arch', 21.3, 9.4, 'The arch, after dark. From here there is only the sea.', (345, 226))]


def read(page):
    t = (here.parent / f'{page}.html').read_text(encoding='utf-8'); i = t.index('const DATA = ') + 13
    return json.JSONDecoder().raw_decode(t[i:])[0]


def lanterns(d):
    """the boxes of all lanterns, largest first"""
    I = np.frombuffer(zlib.decompress(base64.b64decode(d['picture'])), np.uint8).reshape(H, W)
    g = next(q for q in d['groups'] if q[2] == 'Paper lanterns'); lab, n = label((I >= g[0]) & (I < g[0] + g[1])); out = []
    for k in range(1, n + 1):
        y, x = np.nonzero(lab == k); w, h = np.ptp(x) + 1, np.ptp(y) + 1
        if len(x) > .75 * w * h and w > 5: out.append([int(v) for v in (x.min(), y.min(), w, h)])
    return sorted(out, key=lambda b: -b[2] * b[3])


def main():
    places = []
    for page, name, arrive, stay, line, look in PLACES:
        d = read(page); boxes = [b for b in lanterns(d) if b[1] + b[3] < H - 2]; print(name, boxes[:6])
        places.append(dict(d, name=name, arrive=arrive, stay=stay, line=line, look=dict(x=look[0], y=look[1]), lamp=boxes[0], lampGroups=[i for i, q in enumerate(d['groups']) if q[2] in ('Paper lanterns', 'Lanterns on the water')]))
    t = (here / 'page.html').read_text(encoding='utf-8'); assert t.count('/*PLACES*/null') == 1
    for out in (here.parent / 'index.html', here.parent / 'journey.html'):
        out.write_text(t.replace('/*PLACES*/null', json.dumps(places)), encoding='utf-8'); print(out.name, round(out.stat().st_size / 1024), 'KB')


if __name__ == '__main__': main()
