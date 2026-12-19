"""How well is each hidden thing hidden? For every hour, compares the hidden colour of each of its pixels with the colour
that pixel would have had without it, in steps a person can see (CIE Lab; about 2 is the least visible). Run: python ghosts.py"""
import numpy as np

import paint

S = paint.SLOT
names = ('bow', 'bowF', 'koi', 'bird', 'vein', 'keep')


def lab(rgb):
    c = paint.lin(rgb / 255.) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / np.array([.9505, 1, 1.089])
    f = np.where(c > .008856, np.cbrt(c), 7.787 * c + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def steady(pal):
    """moving ranges as the eye averages them"""
    p = pal.astype(float).copy()
    for s, n, *_ in paint.CYCLES:
        if S['fall'][0] <= s < S['bird'][0]: p[s:s + n] = p[s:s + n].mean(0)
    return p


I = paint.paint()
under = paint.UNDER
if __name__ == '__main__':
    print(f"{'':16}" + ''.join(f'{n:>16}' for n in names) + '   (mean step / worst tenth)')
    for h in paint.HOURS:
        L = lab(steady(paint.palette(h, 0)))
        row = ''
        for n in names:
            m = (I >= S[n][0]) & (I < sum(S[n]))
            d = np.linalg.norm(L[I[m]] - L[under[m]], axis=-1)
            row += f'{d.mean():9.1f} /{np.quantile(d, .9):5.1f}'
        print(f"{h['name']:16}{row}")
