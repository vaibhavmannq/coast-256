"""Paints the inlet and writes one self-contained page: python build.py -> ../inlet.html"""
import base64
import json
import pathlib
import zlib

import paint

here = pathlib.Path(__file__).parent
b64 = lambda b: base64.b64encode(b).decode()
S, AT = paint.SLOT, paint.AT
NAMES = {
    'sky': ('Sky and aurora', 'the lower ones also in four rings round the low sun'), 'star': ('Stars', 'the same blue as the sky until dark'),
    'cloud': ('Clouds', ''), 'sun': ('The evening sun', 'the colour of the sky behind it until late in the day'), 'far': ('The country across the water', ''),
    'rock': ('Cliffs the sun reaches', 'some all day, some not in the evening'), 'rockS': ('Cliffs in shade', ''),
    'near': ('The dune we stand on', ''), 'moss': ('Turf and seaweed', ''), 'leaf': ('Marram grass and leaves', ''),
    'woodS': ('Boat, shed and nets, in shade', ''), 'wood': ('Wood the sun reaches', ''), 'win': ('Windows and the beacon', 'lit at dusk'),
    'lamp': ('Paper lanterns', ''), 'glow': ('Lantern light on the water', 'turning, and dark by day'),
    'seaF': ('Sea, far out', 'turning slowly towards us'), 'seaN': ('Sea, nearer', 'turning a little faster'), 'seaD': ('Reflections of the rocks', ''),
    'glit': ('Sparkle under the sun', 'turning, so it glitters'), 'surf': ('Breakers', 'turning; they calm down when the tide is high'),
    'band': ('The beach', 'in thirteen strips. Dry, its dots are ripples in the sand; wet, the same dots are waves'),
    'sand': ('Dry sand', ''), 'sandA': ('Shadows on the sand', 'some for the morning sun, some for the evening'),
    'river': ('The river from the falls', 'running; where the tide can cover it, its dots are also waves'),
    'foot': ('Something hidden', 'it has its own hour'), 'stone': ('Something hidden', 'it has its own hour'),
}
groups = []
for name, (s, n) in S.items():
    if name in ('rockB', 'woodB', 'sandB'): continue
    n += {'rockA': 5, 'woodA': 4, 'sandA': 2}.get(name, 0)
    groups.append([s, n, *NAMES[name[:-1] if name in ('rockA', 'woodA') else name]])
pal = lambda h, k: b64(paint.palette(h, k).tobytes())
picture = b64(zlib.compress(paint.paint().tobytes(), 9))
stone, foot = S['stone'][0], S['foot'][0]
data = dict(
    view=dict(label='Pixel painting of a sea inlet: basalt cliffs, an islet with a small beacon, an old boat on the sand, and paper lanterns floating down a stream to the sea while the tide goes in and out',
              home=[320, 372, 206], close=dict(x=332, y=302), time=17.4),
    picture=picture, sky=S['sky'][0] + 12 + 2 * 4, cycles=paint.CYCLES, groups=groups,
    tide=dict(strips=paint.BANDS, band=S['band'][0], river=S['river'][0], arms=paint.ARMS, surf=S['surf'][0], mid=5.6, swing=7.2, high=7, wave=paint.WAVE, walk=[12.2, 17.],
              **{k: AT[k][0] for k in ('dry', 'wet', 'shal', 'deepw', 'foam')}, flat=AT['seaflat'][0],
              stones=[[stone + i, paint.ALIAS[stone + i], AT['rockTop' if i < 3 else 'rockSide'][0]] for i in range(6)],
              prints=[[foot + i, paint.ALIAS[foot + i]] for i in range(10)]),
    secrets=[
        dict(slots=[[AT['foam'][0], 1], list(S['surf'])], a=22.4, b=28.2, name='Glowing waves', say='Each wave lights up as it breaks. Only after dark.'),
        dict(slots=[[stone, 6]], a=11.5, b=14.5, x=400, name='Stepping stones', say='Stepping stones, out to the light. The tide hides them again.'),
        dict(slots=[[foot, 10]], a=13.4, b=16.6, x=450, name='Footprints', say='Footprints, one at a time. Someone came over from the light.')],
    hours=[dict(t=h['t'], name=h['name'], off=pal(h, 0), on=pal(h, 1)) for h in paint.HOURS],
    every=pal(paint.EVERY, 1))
# the stones and prints are coloured by the tide itself, not by the table
for q in data['secrets'][1:]: assert all(s + n <= 256 for s, n in q['slots'])
page = (here.parent / 'page.html').read_text(encoding='utf-8')
assert page.count('/*DATA*/null') == 1
out = here.parent / 'inlet.html'
out.write_text(page.replace('/*DATA*/null', json.dumps(data)), encoding='utf-8')
print(out.name, round(out.stat().st_size / 1024), 'KB')
