"""Paints the cove and writes one self-contained page: python build.py -> ../cove.html"""
import base64
import json
import pathlib
import zlib

import paint

here = pathlib.Path(__file__).parent
b64 = lambda b: base64.b64encode(b).decode()
S = paint.SLOT
NAMES = {
    'sky': ('Sky', 'the lower ones also in rings round the low sun'), 'star': ('Stars', 'the same blue as the sky until dark'), 'cloud': ('Clouds', ''),
    'sun': ('The evening sun', 'the colour of the sky behind it until late in the day'), 'far': ('The country across the water', ''),
    'sea': ('The sea', 'turning slowly'), 'glit': ('Sparkle under the sun', 'turning, so it glitters'),
    'rock': ('Cliffs the sun reaches', 'some in the morning, some in the evening'), 'rockS': ('Cliffs in shade', ''),
    'woodS': ('The house, in shade', ''), 'woodA': ('The house, where the sun reaches', ''), 'win': ('Windows', 'lit at dusk'), 'smoke': ('Chimney smoke', 'turning slowly'),
    'barkS': ('The tree and the bench, in shade', ''), 'bark': ('Bark the sun reaches', 'some in the morning, some in the evening'), 'dark': ('The dark between blades and leaves', ''),
    'leaf': ('Leaves', 'four shades, each with five slots from one gust to the next'),
    'grass': ('Near grass', 'five shades, each with ten slots from one gust to the next. Turning them is the wind'), 'mdark': ('The dark in the far grass', ''),
    'mid': ('Far grass', 'four shades, each with ten slots for the wind'), 'stone': ('The wall', ''), 'petal': ('Flowers', 'they close at night'),
    'lamp': ('Paper lanterns', ''), 'glow': ('Lantern light on the water', 'turning, and dark by day'),
    **{k: ('Something hidden', 'it has its own hour') for k in ('fox', 'tail', 'fly', 'rain', 'drip')},
}
groups = []
for name, (s, n) in S.items():
    if name in ('rockB', 'barkB', 'tail', 'drip'): continue
    n += {'rockA': 5, 'barkA': 3, 'fox': 6, 'rain': 3}.get(name, 0)
    groups.append([s, n, *NAMES[name[:-1] if name in ('rockA', 'barkA') else name]])
pal = lambda h, k: b64(paint.palette(h, k).tobytes())
picture = b64(zlib.compress(paint.paint().tobytes(), 9))
LAMP = paint.LAMPS[-1]
SAY = dict(fox=('The fox', 'A fox. Until dusk it was the colour of the dark under the bramble.', paint.FOX[0] + 18),
           petal=('Closed flowers', 'The flowers have closed for the night. They open again at sunrise.', 0),
           fly=('Fireflies', 'The wind has stopped. Only now do the fireflies come out.', 0),
           rain=('Rain', 'Rain, passing over. Until now every drop was the colour of the sky behind it.', 0))
data = dict(
    view=dict(label='Pixel painting of a meadow above the sea: a tree bent by the wind with a paper lantern in it, a bench, flowers, a stone wall and a small house on stilts under basalt cliffs, while gusts cross the grass',
              home=[320, 306, 206], close=dict(x=LAMP[0], y=LAMP[1] - 8), time=16.9),
    picture=picture, sky=S['sky'][0] + paint.PLAIN, cycles=paint.CYCLES, groups=groups,
    wind=dict(rows=paint.ROWS, calm=paint.CALM, tail=S['tail'][0], dark=S['dark'][0]),
    secrets=[dict(slots=[list(S[n]) for n in paint.HIDDEN[k]], a=a, b=b, high=k == 'fox', name=SAY[k][0], say=SAY[k][1], x=SAY[k][2]) for k, (a, b) in paint.SECRETS.items()],
    hours=[dict(t=h['t'], name=h['name'], off=pal(h, 0), on=pal(h, 1)) for h in paint.HOURS],
    every=pal(paint.EVERY, 1))
page = (here.parent / 'page.html').read_text(encoding='utf-8')
assert page.count('/*DATA*/null') == 1
out = here.parent / 'cove.html'
out.write_text(page.replace('/*DATA*/null', json.dumps(data)), encoding='utf-8')
print(out.name, round(out.stat().st_size / 1024), 'KB')
