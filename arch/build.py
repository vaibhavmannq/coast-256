"""Paints the arch and writes one self-contained page: python build.py -> ../arch.html"""
import base64
import json
import pathlib
import zlib

import paint

here = pathlib.Path(__file__).parent
b64 = lambda b: base64.b64encode(b).decode()
S = paint.SLOT
NAMES = {
    'sky': ('Sky', 'the lower ones also in rings round the rising sun'), 'star': ('Stars', 'the same blue as the sky until dark'), 'cloud': ('Clouds', ''),
    'sun': ('The rising sun', 'the colour of the sky behind it for most of the day'), 'far': ('The shore the lanterns came from', ''),
    'rockF': ('Rock, lit from behind us', 'by the sun, late in the day'), 'rockL': ('Rock, lit from the left', 'by the moon as it rises'), 'rockR': ('Rock, lit from the right', 'by the moon as it sets'),
    'rockC': ('Rock, lit through the opening', 'by the moon, then by the sun'), 'rockS': ('Rock in shade', ''), 'moss': ('Grass and weed', ''),
    'lamp': ('Paper lanterns', ''), 'float': ('Lanterns on the water', 'they leave before dawn'), 'glow': ('Lantern light on the water', 'turning, and dark by day'),
    'seaF': ('The sea, far out', 'turning slowly'), 'seaN': ('The sea, nearer', 'turning slowly'), 'seaD': ('The arch in the water', 'turning slowly'),
    'road': ('Light on the water', 'in columns. The one under the moon is lit'), 'moon': ('The moon', 'at every place it will ever be. One place is lit at a time'),
    **{k: ('Something hidden', 'it has its own hour') for k in ('house', 'ship', 'rise')},
}
groups = [[s, n, *NAMES[name]] for name, (s, n) in S.items()]
pal = lambda h, k: b64(paint.palette(h, k).tobytes())
picture = b64(zlib.compress(paint.paint().tobytes(), 9))
SAY = dict(house=('The house in the water', 'A house with its windows lit. Look up: there is no house on the rock. It is only in the water.', 402),
           rise=('The last lanterns', 'The last lanterns have left the water. Up there they become stars.', 340),
           ship=('The ship', 'A ship, waiting for the light. All night it was the colour of the sky behind it.', 380))
under = lambda q: S['sky'][0] + q
high = lambda q: 1 - min(q if q < paint.PLAIN else paint.PLAIN + (q - paint.PLAIN) // 3, paint.NB - 1) / (paint.NB - 1)
moon = dict(when=[round(float(q), 4) for q in paint.WHEN], x=[round(float(q), 3) for q in paint.MOONS[:, 0]], seen=[round(float(q), 4) for q in paint.SEEN],
            at=S['moon'][0], cells=[[a, b, under(q), q % 2] for a, b, q in paint.CELLS], disc=paint.AT['disc'][0], gleam=paint.AT['gleam'][0], flame=paint.AT['flame'][0],
            road=[S['road'][0], paint.GROUPS], gx=paint.GX, gw=paint.GW, house=[[s, paint.ALIAS[s]] for s in range(S['house'][0], sum(S['house']))],
            float=[S['float'][0], [S[paint.UNDER[u][0]][0] + paint.UNDER[u][1] for _, u in paint.FLOATS]], glow=[S['glow'][0], [S['seaN'][0] + q for q in (0, 2, 4)], paint.AT['wick'][0]], leave=paint.LEAVE, back=paint.RETURN, rise=S['rise'][0], turns=paint.TURNS, off=paint.LIFTOFF, aloft=paint.ALOFT, lifts=[[p, under(q), a, b, q % 2, round(high(q), 6)] for p, q, a, b in paint.LIFTS])
data = dict(
    view=dict(label='Pixel painting of a sea arch at the end of the coast: paper lanterns drift from stone steps out through the arch, the moon crosses the sky behind it, and its light lies on the water',
              home=[320, 336, 200], close=dict(x=112, y=330), time=17.2),
    picture=picture, sky=S['sky'][0] + paint.PLAIN, cycles=paint.CYCLES, groups=groups, moon=moon,
    secrets=[dict(slots=[list(S[k])], a=a, b=b, high=k == 'house', name=SAY[k][0], say=SAY[k][1], x=SAY[k][2]) for k, (a, b) in paint.SECRETS.items()],
    hours=[dict(t=h['t'], name=h['name'], off=pal(h, 0), on=pal(h, 1)) for h in paint.HOURS],
    every=pal(paint.EVERY, 1))
page = (here.parent / 'page.html').read_text(encoding='utf-8')
assert page.count('/*DATA*/null') == 1
out = here.parent / 'arch.html'
out.write_text(page.replace('/*DATA*/null', json.dumps(data)), encoding='utf-8')
print(out.name, round(out.stat().st_size / 1024), 'KB')
