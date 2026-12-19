"""Paints the scene and writes one self-contained page: python build.py -> coast-256.html"""
import base64
import json
import pathlib
import zlib

import paint

here = pathlib.Path(__file__).parent
b64 = lambda b: base64.b64encode(b).decode()
S = paint.SLOT
NAMES = {
    'sky': ('Sky and aurora', 'up to eight for each height. By day those match; at night they turn and the aurora moves'),
    'star': ('Stars', 'the same blue as the sky until dark'),
    'cloud': ('Clouds', ''), 'far': ('Far headland', ''),
    'rock': ('Cliffs the sun reaches', 'some only in the morning, some only in the evening, so the light crosses the cliff'),
    'rockS': ('Cliffs in shade', ''), 'cave': ('The cave we look out of', ''),
    'step': ('Steps the sun reaches', 'split between morning and evening like the cliffs'), 'stepS': ('Steps in shade', ''),
    'turf': ('The turf roof', ''), 'moss': ('Moss', ''), 'tree': ('Trees', ''), 'leaf': ('Leaves at the cave mouth', ''),
    'win': ('The keeper\'s windows', 'lit at dusk'), 'smoke': ('Chimney smoke', 'turning slowly'),
    'fall': ('Falling water in the sun', 'turning 12 steps a second'), 'fallS': ('Falling water in shade', 'turning at the same speed'),
    'run': ('The stream dropping off a step', 'turning 10 steps a second'), 'sheet': ('The stream lying on a step', 'turning more slowly'),
    'mirA': ('Sunlit rock in the water', ''), 'keep': ('Something hidden', 'it has its own hour'),
    'mist': ('Spray', 'turning slowly outward'),
    'deep': ('Deep water', ''), 'ring': ('Ripples', 'turning, so rings walk out from the fall'),
    'mirror': ("The fall's reflection", 'turning'), 'glow': ('Lantern light on the water', 'turning, and dark by day'),
    'lamp': ('Paper lanterns', ''), 'fly': ('Fireflies', 'each on a hidden track; a few are lit at a time, so the light walks along it'),
    'bow': ('Something hidden', 'it has its own hour'), 'koi': ('Something hidden', 'it has its own hour'),
    'bird': ('Something hidden', 'it has its own hour'), 'vein': ('Something hidden', 'it has its own hour'),
}
# what is hidden: slots, from and to which hour it shows, its name, and what the page says when it is first seen
SECRETS = [
    ('bow', 7.4, 10.8, 'Rainbow', 'A rainbow in the spray. The rest of the day it hides in the rock and the water.'),
    ('koi', 11.2, 15.6, 'Koi', 'Koi, circling. Until noon they are the colour of the water.'),
    ('bird', 16.8, 20.4, 'Birds', 'Birds, crossing. All day they were the colour of the sky.'),
    ('keep', 20.7, 23.6, 'The keeper', 'Someone at the window. The keeper, watching the lanterns go.'),
    ('vein', .9, 4.0, 'Light in the stone', 'Light in the stone. It shows only in the dead of night.'),
]
groups = []
for name, (s, n) in S.items():
    if name in ('rockB', 'rockC', 'stepB', 'fallD', 'fallSD', 'mirB', 'bowF'):
        continue
    n += {'rockA': 10, 'stepA': 3, 'fall': 4, 'fallS': 4, 'mirA': 2}.get(name, 0)
    if name in ('rockA', 'stepA'):
        name = name[:-1]
    if name == 'bow':
        n += S['bowF'][1]
    groups.append([s, n, *NAMES[name]])

pal = lambda h, k: b64(paint.palette(h, k).tobytes())
data = dict(
    view=dict(label='Pixel painting seen from a basalt cave: a waterfall drops into a pool below a turf-roofed house, and four paper lanterns float down stone steps towards us',
              home=[320, 352, 206], close=dict(x=335, y=315), start=dict(x=376, y=214), time=18.5),
    picture=b64(zlib.compress(paint.paint().tobytes(), 9)), sky=S['sky'][0] + paint.BAND[3], flock=paint.FLOCK, cycles=paint.CYCLES, groups=groups,
    secrets=[dict(slots=[[S[k][0], S[k][1] + (S['bowF'][1] if k == 'bow' else 0)]], high=k == 'koi', a=a, b=b, x=dict(bow=340, koi=296, keep=482).get(k, 0), name=name, say=say) for k, a, b, name, say in SECRETS],
    hours=[dict(t=h['t'], name=h['name'], off=pal(h, 0), on=pal(h, 1)) for h in paint.HOURS],
    every=pal(paint.EVERY, 1))
page = (here / 'page.html').read_text(encoding='utf-8')
assert page.count('/*DATA*/null') == 1
out = here / 'coast-256.html'
out.write_text(page.replace('/*DATA*/null', json.dumps(data)), encoding='utf-8')
print(out.name, round(out.stat().st_size / 1024), 'KB')
