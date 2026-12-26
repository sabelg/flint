"""python cityregister.py PLACE [write] : fronts of the houses in the City of Aspen's registers (aspenvictorian.com, aspenmod.com), on the City's true walls (PLACE/register_walls.json) -> their block in PLACE/facades.txt.
Shapes, materials and colours read off the registers' pages by eye; nothing copied. Then rebuild.sh."""
import sys, os, re, json, math, struct, zlib, shapely, numpy as np
P = sys.argv[1]; WA = {int(k): np.array(v) for k, v in json.load(open(f'{P}/register_walls.json')).items()}; _g = dict(os=os, re=re, math=math, shapely=shapely, np=np, json=json, struct=struct, zlib=zlib, sys=sys, P=P, W=json.load(open(f'{P}/web/world.json'))); _s = open('facades.py').read(); exec(_s[_s.index('def heights'):_s.index('class Front')], _g); hz = lambda p: _g['hz']((float(p[0]), float(p[1])))
MARK = '% City register of historic houses'; OUT = []; WHT = '#e2dfd6'; cur = {}
m = lambda *v: ' '.join(f'{q:.2f}m' if isinstance(q, (int, float, np.floating)) else q for q in v)
def house(name, i, mat, body, trim=WHT, roof='#6a5f55'): cur.update(name=name, i=i, mat=mat, body=body, trim=trim, roof=roof, n=0); OUT.append('% ' + name)
def piece(js, parts, l=0., r=0., e=None, p=None, g=None, opt=''):
    """js: walls that stand side by side (left to right); parts: things on them; g: (mat, colour) of the gable field"""
    J = [WA[j] for j in js]; b = max(J, key=lambda w: math.hypot(*(w[2:4] - w[:2]))); n = b[4:6] / math.hypot(*b[4:6]); t = np.array([n[1], -n[0]]); X = [v for w in J for v in (w[:2] @ t, w[2:4] @ t)]; x0, x1 = min(X) + l, max(X) + r; dp = max(max(w[:2] @ n, w[2:4] @ n) for w in J); L = x1 - x0
    at = lambda x, o=0: t * x + n * (dp + o); foot = min(hz(at(x0 + .3, .5)), hz(at(x1 - .3, .5)), hz(at((x0 + x1) / 2, .5))) - .05
    ends = sorted([(w[:2] @ t, w[6]) for w in J] + [(w[2:4] @ t, w[8]) for w in J]); E = min(ends[0][1], ends[-1][1]) - foot if e is None else e; K_ = max(w[7] for w in J) - foot if p is None else p
    cur['n'] += 1; c = at((x0 + x1) / 2, .05); f = math.degrees(math.atan2(n[0], -n[1])) % 360; o = opt if opt else ('cap 0 overpaint bare' if cur['n'] == 1 else 'cap 0 nopaint bare')
    OUT.append(f"F {cur['name']} {cur['n']} | {c[0]:.2f} {c[1]:.2f} {f:.1f} | 39.193 -106.823 {(f + 180) % 360:.0f} 0 | {cur['mat']} {cur['body']} | -{L / 2:.2f}m {L / 2:.2f}m free {foot:.2f} | {E:.2f}m | {o}")
    G = [f"g {m(-.05, L + .05, E, K_)} {g[1]} {g[0]} {cur['trim']}"] if g and K_ > E + .5 else []
    for q in parts: G += q(L, E, K_)
    OUT.extend(G + [f"b {m(0, 0, .12, E)} .03 {cur['trim']}", f"b {m(L - .12, 0, L, E)} .03 {cur['trim']}", '']); print(cur['name'], cur['n'], f'{L:.1f} wide, eave {E:.1f}, top {K_:.1f}')
def w(c, wd=1.1, y0=.9, y1=2.75, p='1x2', hood=None, s='C', col=None):
    def f(L, E, K):
        a = c * L; r = [f"w {m(a - wd / 2, y0, a + wd / 2, y1)} {p} {col or cur['trim']} {s}"]
        if hood: r += [f"s {m(a - wd / 2 - .25, a + wd / 2 + .25, y1 + .55, y1 + .15)} .05 .5 {hood if hood is not True else cur['roof']} shingle .15 {cur['trim']}", f"b {m(a - wd / 2 - .12, y0 - .35, a + wd / 2 + .12, y0 - .08)} .1 {cur['trim']}"]
        return r
    return f
def d(c, col, wd=.95, y0=.35, y1=2.5): return lambda L, E, K: [f'd {m(c * L - wd / 2, y0, c * L + wd / 2, y1)} 1x2 {col}', f'e {m(c * L - .75, c * L + .75, 0, y0)} 0 .7 #8a8074']
def box(a, b, y0, y1, o0, o1, col, mat=''): return lambda L, E, K: [f'e {m(a * L, b * L, y0, y1)} {o0} {o1} {col} {mat}'.rstrip()]
def band(y0, y1, col, o=.08, mat=''): return lambda L, E, K: [f'b {m(0, y0, L, y1)} {o} {col} {mat}'.rstrip()]
def field(y0, y1, mat, col): return lambda L, E, K: [f'm {m(0, y0, L, y1)} {mat} {col}']
def rec(things, n=3, deep=1.3, h=None, col=None, post=None, rail=True, gap=None, x0=.05, x1=.95, shade='#6f675c'):
    """an open porch under the roof: things = ('d', c, colour) or ('w', c, wide)"""
    def f(L, E, K):
        P_ = post or cur['trim']; hh = min(E - .3, 2.75) if h is None else h; a, b = x0 * L, x1 * L; r = [f'v {m(a, .3, b, hh)} {deep} {col or cur["body"]} {cur["mat"]}']; k = deep - .16
        for q in things:
            c = q[1] * L; wd = (q[3] if len(q) > 3 else .95) if q[0] == 'd' else q[2]
            if q[0] == 'd': r += [f'e {m(c - wd / 2 - .1, c + wd / 2 + .1, .3, min(hh, 2.55))} -{k - .02:.2f} -{k - .05:.2f} {P_}', f'e {m(c - wd / 2, c + wd / 2, .3, min(hh - .1, 2.4))} -{k - .05:.2f} -{k - .09:.2f} {q[2]}', f'e {m(c - wd / 4, c + wd / 4, 1.35, min(hh - .3, 2.2))} -{k - .09:.2f} -{k - .11:.2f} #2c3438 glass']
            else: r += [f'e {m(c - wd / 2 - .1, c + wd / 2 + .1, .85, min(hh, 2.6))} -{k - .02:.2f} -{k - .05:.2f} {P_}', f'e {m(c - wd / 2, c + wd / 2, .95, min(hh - .1, 2.5))} -{k - .05:.2f} -{k - .08:.2f} #2c3438 glass', f'e {m(c - wd / 2, c + wd / 2, 1.7, 1.76)} -{k - .08:.2f} -{k - .1:.2f} {P_}']
        xs = [a + .1 + (b - a - .2) * i / (n - 1) for i in range(n)]; r += [f'p {m(x, .3, hh)} .06 .075 {P_}' for x in xs] + [f'n {m(a, hh - .28, b, hh - .06)} .14 .06 .05 {P_}', f'e {m(a - .05, b + .05, 0, .3)} -.1 .22 #857a6c board', f'b {m(0, hh, L, E if E < hh + .9 else hh + .3)} .06 {P_}']
        if rail:
            for i, (u, v) in enumerate(zip(xs, xs[1:])):
                if i != (n // 2 - 1 if gap is None else gap): r += [f'nn {m(u, .42, v, 1.08)} .14 .05 .03 .08 {P_}', f'e {m(u, v, 1.08, 1.15)} 0 .11 {P_}']
        return r
    return f
def porch(n=3, deep=1.5, y=2.6, rise=.7, rail=True, gap=None, x0=0., x1=1., post=None):
    def f(L, E, K):
        P_ = post or cur['trim']; a, b = x0 * L, x1 * L; xs = [a + .12 + (b - a - .24) * i / (n - 1) for i in range(n)]; r = [f"s {m(a - .2, b + .2, y + rise, y)} .1 {deep + .25} {cur['roof']} shingle .1 {P_}"] + [f'p {m(x, 0, y - .1)} {deep} .075 {P_}' for x in xs] + [f'n {m(a, y - .35, b, y - .15)} .12 .07 {deep - .05:.2f} {P_}', f'e {m(a - .1, b + .1, 0, .3)} 0 {deep + .1:.2f} #857a6c board']
        if rail:
            for i, (u, v) in enumerate(zip(xs, xs[1:])):
                if i != (n // 2 - 1 if gap is None else gap): r += [f'nn {m(u, .42, v, 1.08)} .14 .05 {deep - .03:.2f} {deep + .03:.2f} {P_}', f'e {m(u, v, 1.08, 1.15)} {deep - .06:.2f} {deep + .06:.2f} {P_}']
        return r
    return f
sh = lambda c: ('shingle', c)
# ---- 19th century
house('East Bleeker house 1', 1969, 'clap', '#d9cfae', '#8b9c86')
piece([34054, 34053, 34052], [w(.5, 1.7, .9, 2.7, '2x1', True)], e=3.2, g=sh('#b3a0b8'))
piece([34049], [d(.7, '#6d7a68'), w(.3, 1., .9, 2.6), porch(3, 1.3, 2.4, .6, False)], e=3.)
house('East Bleeker house 2', 1959, 'brick', '#cfc3ac', '#765a80')
piece([33865, 33863, 33879, 33877, 33875], [w(.27, 1.5, .9, 2.4, '2x1', True), d(.68, '#7b6090'), w(.87, 1.2, 1.1, 2.4, '3x1')], e=3.9)
house('East Bleeker house 3', 1911, 'clap', '#dcdad2', '#cfccc2')
piece([33118], [w(.45, 1.3, .9, 2.8, '2x1', True), w(.45, .6, 4.1, 4.9)], e=3.8)
piece([33117], [d(.5, '#b5793f'), porch(2, 1.2, 2.6, .6, False)], e=3.8)
house('East Bleeker house 4', 1905, 'clap', '#6b4632', '#3f6b55')
piece([32933], [w(.5, 1.4, .9, 2.9, '2x2'), w(.5, .8, 3.9, 5.4)], g=('clap', '#6b4632'))
piece([32931], [d(.3, '#3b2c24'), w(.7, 1.), porch(3, 1.6)])
house('Community Church', 1894, 'stone', '#9c5b48', '#6d3c30')
piece([32683, 32688], [w(.5, 2.3, 6.8, 9.1, '3x3', s='A'), w(.25, .8, 3.0, 5.0, '1x2', s='A'), w(.5, .8, 3.0, 5.0, '1x2', s='A'), w(.75, .8, 3.0, 5.0, '1x2', s='A'), band(2.4, 2.6, '#7d4a3c'), band(5.7, 5.9, '#7d4a3c')], e=9.8)
piece([32685, 32686], [d(.5, '#4a2c22', 1.7, .4, 3.2), w(.5, 1.2, 5.6, 7.6, '2x2', s='A'), band(3.8, 4., '#7d4a3c')])
piece([32676, 32675], [w(.5, .6, 3.6, 5.4, '1x2', s='A'), w(.5, .6, 7.6, 9.6, '1x2', s='A'), band(6.4, 6.6, '#7d4a3c'), band(10.4, 10.7, '#7d4a3c')])
house('East Bleeker house 5', 1888, 'clap', '#dedbd2')
piece([32565], [rec([('d', .75, '#8a8a84'), ('w', .3, 1.1)], 4, 1.6, 2.4)], e=2.75)
piece([32567], [w(.5, .9, .9, 2.8)])
piece([32563], [w(.45, 1.1, .8, 2.7)])
house('East Bleeker house 6', 1871, 'clap', '#dedbd2', '#2f7f7c')
piece([32248], [rec([('d', .55, '#2f7f7c'), ('w', .2, 1.1), ('w', .82, 1.1)], 5, 2., 2.35)], e=2.7)
piece([32244], [w(.4, .8, 4.0, 5.4, '1x2', s='A')], e=3.6)
house('East Bleeker house 7', 3751, 'clap', '#d9b95c')
piece([68326], [w(.5, 2.3, 1., 2.7, '3x1', True)], g=('clap', '#d9b95c'))
piece([68329], [d(.28, '#e2dfd6'), w(.68, 1.2, .9, 2.6, '2x1')])
house('East Hallam house 1', 2025, 'clap', '#e0d3a0')
piece([34846], [q for c in (.1, .28, .72, .9) for q in (w(c, .8, .8, 2.7), box(c - .078, c - .048, .8, 2.7, .1, .2, '#2f3432'), box(c + .048, c + .078, .8, 2.7, .1, .2, '#2f3432'))] + [d(.5, '#b06a35', 1.05), porch(2, 1.3, 2.7, .6, False, x0=.4, x1=.6)])
house('East Hallam house 2', 2014, 'clap', '#2f8a8f', '#d8c9a8')
piece([34781], [w(.5, 1.3, .9, 2.8, '1x2', '#8e3f4a')], g=sh('#8e3f4a'))
piece([34790], [w(.45, 1.0, 1.2, 2.9)])
piece([34784], [d(.5, '#d8c9a8', .9)])
house('East Hallam house 3', 1999, 'clap', '#cdb184', '#3f7f6c')
piece([34564, 34563], [w(.5, 1.7, 4.0, 5.5, '2x2'), d(.28, '#2f4a42'), w(.66, 1.5, .8, 2.7, '2x1'), porch(4, 1.5, 2.8, .7, True, 0)], g=('clap', '#cdb184'))
piece([34568], [rec([('d', .35, '#2f4a42'), ('w', .72, 1.1)], 3, 1.2)], g=('plain', '#a23b3b'))
piece([34577], [w(.5, 1.1, .9, 2.8), w(.5, 1.1, 4.3, 5.9)])
house('East Hallam house 4', 2071, 'clap', '#dedbd2', '#4f7358')
piece([35977], [w(.5, 1.7, .9, 2.8, '2x2', True)], g=('clap', '#dedbd2'))
piece([35983], [d(.5, '#cfd6cc')])
house('East Hallam house 5', 2058, 'clap', '#9c9b95', '#c9c7c0')
piece([35694], [w(.5, 3., .9, 3., '4x1'), band(4.15, 4.55, '#c9c7c0', .3), band(3.15, 3.4, '#c9c7c0', .2)])
piece([35680], [d(.5, '#2a2b2c', 1.6, .4, 3.), porch(4, 1.9, 3.1, .4, False)], e=4.4)
house('East Hopkins house 1', 1607, 'clap', '#b48f9c', '#d9b9ae')
piece([27843, 27841], [w(.5, 1.5, .8, 2.7, '2x2'), w(.5, .9, 3.6, 4.15, '3x1', s='A')], e=3.1, g=sh('#ddd3bf'))
piece([27845], [rec([('w', .22, .8), ('w', .68, .8)], 3, 1.2, rail=False)])
house('East Hopkins house 2', 1361, 'clap', '#4d7a56', '#c4ab7e')
piece([22857], [w(.5, 1.3, .9, 2.8, '1x2', '#8a6f52')], e=3.2)
piece([22867], [rec([('d', .3, '#b58a50'), ('w', .72, 1.)], 3, 1.2, 2.3)], e=2.6)
house('Gibson house 1', 1565, 'clap', '#8a5a3c')
piece([27021], [w(.5, 1.3, .7, 2.9, '2x1', True)], g=sh('#7d4a30'))
piece([27019], [d(.3, '#a0552b'), w(.72, 1.), porch(3, 1.5, 2.6, .6, False)])
house('North Third house 1', 2736, 'clap', '#4a4c4e', '#6f7274', '#3a3a3c')
piece([51289], [w(.5, 1.7, 3.9, 5.5, '2x2'), w(.48, .9, 6.9, 7.8, '2x1'), d(.33, '#a03030'), w(.68, 1.8, .9, 2.5, '2x1'), porch(5, 1.7, 2.7, .6, True, 1)], e=6.3)
cur['mat'], cur['body'] = 'board', '#5a4436'
piece([51293, 51298], [w(.6, 1.8, .4, 2.6, '2x3')], g=('board', '#5a4436'))
piece([51292], [w(.5, 1.4, .9, 2.3, '2x1')])
house('Juan house 1', 1126, 'clap', '#8b5438')
piece([19544], [rec([('d', .5, '#b03a3a')], 2, .9, 4.2, rail=False)], g=('clap', '#8b5438'))
piece([19546], [w(.5, 1.0, 1.3, 3.4)])
piece([19548], [w(.45, 1.0, 1.3, 3.4)])
house('King house 1', 1563, 'clap', '#a9b5a8')
piece([26937, 26936], [rec([('d', .68, '#7a2a2e'), ('w', .2, 1.1), ('w', .43, 1.)], 4, 1.2)])
house('King house 2', 1593, 'clap', '#c9c6bd')
piece([27548], [w(.5, 1.7, .5, 2.5, '2x2', col='#2e2f31')], g=('clap', '#c9c6bd'))
piece([27556], [rec([('d', .35, '#dcd8cc'), ('w', .74, .8)], 3, 1.4, 2.25, rail=False)], e=2.5)
house('Lake house 1', 2500, 'clap', '#5a4a42', '#5f7f8a')
piece([46402], [rec([('w', .42, 1.8), ('d', .8, '#b5793f')], 5, 1.6, 2.5, post='#dedbd2', gap=3)], e=2.8)
piece([46391, 46392], [w(.5, .8, 4.1, 5.4)], e=3.6, g=sh('#5a4a42'))
house('Lake house 2', 2548, 'clap', '#cdb3a5', '#2f7d78')
piece([47515], [w(.5, .9, .9, 2.7)], g=sh('#a05a55'))
piece([47526], [w(.35, .9, .9, 2.6), d(.75, '#7a3f3c')])
house('North Monarch house 1', 1886, 'clap', '#ddd0a6', '#8b99a6')
piece([32484], [w(.5, 2.4, .8, 2.7, '3x2'), w(.5, 2.2, 4.0, 5.7, '3x2'), field(2.95, 3.85, 'shingle', '#8b99a6')], g=('clap', '#ddd0a6'))
piece([32488], [w(.6, 1.6, .9, 2.6, '2x1'), porch(3, 1.6, 2.7, .6, False), w(.5, 1., 4.0, 5.5)], e=2.9)
house('North Monarch house 2', 1839, 'clap', '#dcd7c8')
piece([31683], [rec([('d', .5, '#8a6a45'), ('w', .2, 1.2), ('w', .8, 1.2)], 6, 1.8, 3.1, gap=2), lambda L, E, K: [f'nn {m(.1, E, L - .1, E + .55)} .16 .06 .02 .1 {WHT}', f'e {m(0, L, E + .55, E + .63)} -.02 .14 {WHT}']])
house('Neale house 1', 1618, 'log', '#6b4a33', '#5a3c28')
piece([28139], [rec([('d', .55, '#8a5a30'), ('w', .2, 1.1), ('w', .82, 1.)], 4, 1.5, rail=False)])
house('Park house 1', 1358, 'clap', '#dcd6b4')
piece([22811, 22820], [w(.2, .9, .9, 2.4), d(.6, '#4a4a48'), w(.5, .7, 3.35, 4.2), porch(4, 1.3, 2.6, .4, False)], g=sh('#dcd6b4'))
house('West Bleeker house 1', 2194, 'clap', '#e3c77e')
piece([38624], [rec([('w', .35, 2.), ('d', .72, '#cfd8c8')], 6, 1.7, 2.8, gap=3)])
piece([38618, 38619], [w(.5, .8, 4., 5.2)], e=3.5, g=('clap', '#e3c77e'))
house('West Francis house 1', 2246, 'clap', '#b9aa92', '#6b4a3a')
piece([39987], [rec([('d', .2, '#5a3a30'), ('w', .66, 1.7)], 5, 1.2, 2.4, gap=0)], e=2.75)
piece([39992, 39995, 39991], [box(.42, .58, 3.6, 4.2, .05, .12, '#a0483c')], e=3.5, g=('clap', '#b9aa92'))
house('West Francis house 2', 2308, 'clap', '#a59c92')
piece([41631], [rec([('d', .76, '#26221f'), ('w', .32, 1.)], 3, 1.3, 3.0, gap=1, x1=1.)])
piece([41633, 41635], [w(.22, .85, .8, 2.9), w(.52, .85, .8, 2.9), w(.82, .85, .8, 2.9), band(3.4, 4., WHT, .1)])
house('West Francis house 3', 2312, 'clap', '#8d93a8', '#574c80')
piece([41702, 41697], [w(.5, 1.7, .8, 2.6, '1x1', True)], e=3.6, g=sh('#8a7fb8'))
piece([41718, 41722], [d(.5, '#b5652e')], e=3.2, g=sh('#3f7f74'))
piece([41708], [w(.5, 1.2, 1., 2.3, '1x1')])
house('West Hallam house 1', 2506, 'clap', '#8fa0ae', '#dcd6c6')
piece([46526], [w(.5, 1.3, .8, 2.7, '1x2', '#a08870')], g=sh('#5c6a78'))
piece([46531], [rec([('d', .3, '#2c2f33'), ('w', .74, 1.)], 3, 1.4, 2.9, gap=0)])
house('West Hopkins house 1', 1737, 'clap', '#d8d3c8', '#2f5fa5')
piece([30073], [w(.55, 1.6, .8, 2.6, '3x1')], g=('clap', '#d8d3c8'))
piece([30067], [d(.5, '#2f5fa5')])
piece([30068], [w(.5, .8, 1., 2.3)])
house('West Hopkins house 2', 3743, 'clap', '#a9bccb')
piece([68202, 68206], [w(.45, 1.3, .8, 2.7, '2x1', True), w(.5, 1.3, 4.2, 5.8, '2x2')], e=6.2, g=('clap', '#a9bccb'))
piece([68193], [rec([('d', .18, '#d3d8da'), ('w', .42, .8), ('w', .75, 1.8)], 4, 1.5, 2.9), w(.3, 1.1, 4.2, 5.8), w(.7, 1.1, 4.2, 5.8), lambda L, E, K: [f'nn {m(.05, 3.35, L - .05, 4.1)} .14 .05 .1 .16 {WHT}', f'e {m(0, L, 4.1, 4.2)} .06 .2 {WHT}', f'e {m(0, L, 3.05, 3.3)} 0 .25 {WHT}']], e=6.4)
house('West Hopkins house 3', 1748, 'clap', '#a9946c', '#6b5a3c')
piece([30248], [w(.5, 1.2, .8, 2.7, '1x2', True)], g=sh('#a9946c'))
piece([30263], [rec([('d', .3, '#3a3a34'), ('w', .7, .9)], 4, 1.3, rail=False)])
house('West Hopkins house 4', 1681, 'board', '#dcd9d0', '#3f6a94')
piece([29196, 29194], [w(.3, .95, .8, 2.6, '2x2'), w(.72, .95, .8, 2.6, '2x2')], e=2.9)
piece([29201], [rec([('w', .22, .9), ('d', .52, '#dcd9d0'), ('w', .8, .8)], 5, 1.2, 2.55, gap=2)])
house('West Hopkins house 5', 1730, 'clap', '#e0c56e')
piece([30013], [w(.5, 1.3, .8, 2.8, '1x2', True), w(.5, .75, 4.1, 5.3)], g=sh('#e0c56e'))
piece([30019], [rec([('w', .3, .7), ('d', .72, '#3a3d3c', .8)], 3, 1.3, rail=False)])
house('West Hyman house 1', 1624, 'clap', '#d79aa5', '#24443c')
piece([28260], [w(.5, 1.9, 1.2, 2.3, '3x2'), box(.1, .2, 1.2, 2.3, .1, .2, '#24443c'), box(.8, .9, 1.2, 2.3, .1, .2, '#24443c')], g=('clap', '#d79aa5'))
piece([28253, 28259], [w(.5, 1.5, 1.2, 2.3, '3x2'), box(.08, .2, 1.2, 2.3, .1, .2, '#24443c'), box(.8, .92, 1.2, 2.3, .1, .2, '#24443c')], g=('clap', '#d79aa5'))
piece([28264], [d(.3, '#5f8f93'), w(.7, 2.2, 1., 2.2, '5x3', col=WHT), w(.08, .5, 1., 2.2, '1x3', col=WHT)])
house('West Hyman house 2', 1625, 'clap', '#ddd3bd', '#d8d4ca')
piece([28287], [w(.45, 1.6, .8, 2.6, '3x2', '#55585c'), w(.47, .95, 3.55, 4.6, '2x2')], g=('clap', '#ddd3bd'))
piece([28280], [rec([('w', .5, 1.4)], 3, 1.1, gap=2)])
house('West Main house 1', 2163, 'clap', '#4f7fc4', '#e4e0cc')
piece([37769], [d(.5, '#e6dc9c', 1.), w(.17, .5, .9, 2.5), w(.83, .5, .9, 2.5), band(2.8, 3.1, '#e4e0cc', .3)])
piece([37766], [w(.5, 1., .8, 2.6)])
piece([37765], [w(.5, 1., .8, 2.6)])
house('West Main house 2', 2176, 'clap', '#b9a27c', '#8e3a30')
piece([38157], [w(.5, 1.1, .9, 2.8), w(.5, .8, 4.3, 6.)], e=5.)
piece([38151], [rec([('d', .2, '#8e3a30'), ('w', .42, 1.2), ('w', .65, 1.6), ('w', .87, 1.)], 8, 1.7, 2.6, post='#dedbd2', gap=1), lambda L, E, K: [f'g {m(.1 * L, .3 * L, E - .1, E + .9)} #b9a27c shingle #8e3a30']])
house('West Main house 3', 2045, 'stucco', '#9c9a96', '#d9a92f')
piece([35178], [w(.2, .8, .9, 2.7), d(.52, '#d9a92f'), w(.84, .8, .9, 2.7)])
house('West Smuggler house 1', 2581, 'clap', '#dedcd6')
piece([48268], [w(.52, 1.6, 4.3, 6., '2x1'), w(.16, .9, .9, 2.6)], g=sh('#4a4441'))
piece([48299], [rec([('d', .5, '#e6e4de', 1.5)], 3, 1., rail=False)])
house('West Smuggler house 2', 2562, 'clap', '#8e4a34', '#2f9aa5')
piece([47812, 47803], [w(.5, 1.5, .9, 2.9, '1x2', '#b5654a'), w(.5, .9, 4.75, 5.25)], e=4.2, g=sh('#a5553c'))
piece([47805], [rec([('d', .5, '#8e2f2c')], 2, 1.1, 2.8, rail=False)])
house('West Smuggler house 3', 2623, 'clap', '#e0c77a')
piece([49397, 49399], [w(.5, 1.3, .8, 2.6, '1x2', '#4f5052')], e=3.2, g=sh('#e0c77a'))
piece([49402], [rec([('d', .3, '#e4e2d8'), ('w', .74, .8)], 3, 1.3, rail=False)])
# ---- 20th century
def tb(col, o, h): return lambda L, E, K: [f'b {m(0, E - h, L, E - .02)} {o} {col}']
def flat(x, z, f, L, foot, top, parts, g=None, K=None):
    r = math.radians(f); n = np.array([math.sin(r), -math.cos(r)]); t = np.array([n[1], -n[0]]); gr = min(hz((x, z) + n * .5 + t * v) for v in (-L / 2 + .3, 0, L / 2 - .3)) - .05; foot_ = max(foot, gr) if gr - foot < 3 else foot; E = top - (foot_ - foot); c = np.array([x, z]) + n * .05; cur['n'] += 1
    OUT.append(f"F {cur['name']} {cur['n']} | {c[0]:.2f} {c[1]:.2f} {f:.1f} | 39.193 -106.823 {(f + 180) % 360:.0f} 0 | {cur['mat']} {cur['body']} | -{L / 2:.2f}m {L / 2:.2f}m free {foot_:.2f} | {E:.2f}m | {'cap 0 overpaint bare' if cur['n'] == 1 else 'cap 0 nopaint bare'}")
    for q in parts: OUT.extend(q(L, E, K or E))
    OUT.append(''); print(cur['name'], cur['n'], f'{L:.1f} wide, {E:.1f} high')
def rail(a, b, y, o=1.1, col=None): return lambda L, E, K: [f"e {m(a * L, b * L, y - .2, y)} 0 {o} {col or cur['trim']} board", f"nn {m(a * L, y, b * L, y + .95)} .13 .07 {o - .08} {o} {col or cur['trim']}", f"e {m(a * L, b * L, y + .95, y + 1.05)} {o - .1} {o + .02} {col or cur['trim']}"]
def shut(c, wd, y0, y1, col): return lambda L, E, K: [f'b {m(c * L - wd / 2 - .5, y0, c * L - wd / 2 - .1, y1)} .1 {col}', f'b {m(c * L + wd / 2 + .1, y0, c * L + wd / 2 + .5, y1)} .1 {col}']
house('West Hopkins house 6', 1687, 'clap', '#6e3b3d', '#2f6f72')
piece([29418], [w(.55, 1.4, 1., 2.2, '3x2', col=WHT), shut(.55, 1.4, 1., 2.2, '#2f6f72')])
piece([29423], [d(.5, '#2f6f72', .9, .15, 2.25)])
piece([29421], [w(.5, 2., 1., 2.2, '5x3', col=WHT), shut(.5, 2., 1., 2.2, '#2f6f72')])
house('West Hyman house 3', 1669, 'board', '#5e4634', '#4a3626')
piece([29030], [field(0, 2.6, 'stucco', '#d8d4c8'), w(.25, 1.9, 3., 4.8, '2x1'), w(.75, 1.9, 3., 4.8, '2x1'), d(.5, '#4a3626', .95, 2.75, 4.85), rail(.08, 1., 2.8, 1.2, '#7a5a40'), d(.44, '#4a3626', 2.2, .05, 2.1), d(.78, '#4a3626', 2.2, .05, 2.1), w(.12, .9, 1.4, 2., '2x1')], g=('board', '#5e4634'))
house('Lodge on West Hopkins', 1865, 'stone', '#b9ab93', '#5a4334')
piece([32115], [w(.5, 5.6, 3.3, 4.9, '5x1'), band(2.7, 3.2, '#5a4334'), field(3.2, 5.6, 'board', '#6b5040')])
house('West Smuggler house 4', 2585, 'board', '#9c5a34', '#5a3a28')
piece([48383], [w(.55, 4., 2.4, 5.8, '3x2'), w(.55, 4., .3, 2., '3x1'), box(.36, .43, 0, 7.4, 0, .5, '#a89680', 'stone'), w(.2, 2., 1., 2.4, '2x1'), w(.82, 2., 1., 2.4, '2x1')], g=('board', '#9c5a34'))
house('East Hallam house 6', 1965, 'board', '#9a6238', '#e0ddd4')
flat(3970.7, 3031.51, 15., 11.89, 2404.62, 6.7, [w(.72, 1.4, 1.4, 3., '2x1', col='#2c2c2c'), box(.4, .47, 0, 6., 0, .6, '#e0ddd4', 'stucco'), tb('#e0ddd4', .25, .4)])
flat(3962.04, 3032.13, 15., 3.7, 2404.62, 6.7, [d(.5, '#3a2c22'), tb('#e0ddd4', .25, .4)])
house('West Main house 4', 2155, 'log', '#7a6248', '#9c2f38')
flat(2961.88, 2938.82, 19.3, 19.73, 2417.44, 4.2, [w(.08 + .075 * i, 1.2, 1.2, 2.7, '1x1', s='-') for i in range(5)] + [d(.5, '#9c2f38', 1.), w(.66, 3.2, 1.2, 2.7, '1x1'), w(.88, 2.4, 1.2, 2.7, '2x1'), tb('#9c2f38', .3, .35)])
house('West Hyman house 4', 1701, 'stucco', '#dcd9d0', '#4a3426')
piece([29591, 29586], [w(c, 1.1, 1., 2.3, '2x1') for c in (.2, .5, .8)] + [w(c, 1.1, 4., 5.8, '2x1') for c in (.25, .5, .75)] + [w(.5, .9, 6.7, 7.7, '2x1'), shut(.5, .9, 6.7, 7.7, '#2f6aa0'), shut(.2, 1.1, 1., 2.3, '#2f6aa0'), shut(.8, 1.1, 1., 2.3, '#2f6aa0'), rail(.15, .85, 3.5, 1.2)], g=('stucco', '#dcd9d0'))
house('Gilbert house 1', 969, 'board', '#9a6840', '#2f62a5')
piece([16837], [w(c, 1.5, 6.1, 7.6, '2x1', col=WHT) for c in (.12, .38, .62, .88)] + [w(c, 1.5, 3.3, 5., '2x1', col=WHT) for c in (.12, .38, .62, .88)] + [w(c, 1.5, .6, 2.2, '2x1', col=WHT) for c in (.12, .38, .62, .88)] + [rail(0, 1., 5.7, 1.5, '#6b4028'), rail(0, 1., 2.9, 1.5, '#6b4028'), band(5.35, 5.6, '#2f62a5', 1.45), band(2.55, 2.8, '#2f62a5', 1.45)], g=('board', '#9a6840'))
house('East Hyman house 1', 1573, 'board', '#8a6a48', '#4a3626')
piece([27166], [field(0, 2.6, 'clap', '#3d5a80'), w(.3, 2.6, 3.1, 4.8, '3x1'), w(.7, 2.6, 3.1, 4.8, '3x1'), rail(.02, .98, 2.8, 1.4, '#8a6a48'), w(.7, 2.6, .5, 2.1, '3x1'), d(.35, '#b5653a')], g=('board', '#8a6a48'))
house('East Hopkins house 3', 1589, 'log', '#9a7f58', '#4f6a86')
piece([27467], [d(.22, '#4f6a86', 1., .2, 2.3), w(.45, 1.2, .9, 2.3, '2x1'), w(.68, 1.2, .9, 2.3, '2x1'), box(.3, .36, 0, 3.8, 0, .5, '#93684f', 'stone'), w(.88, 1.2, .9, 2.3, '2x1')])
house('West Hyman house 5', 1686, 'board', '#7a5236', '#4a3226')
piece([29414], [w(.66, 3., 3.4, 5.2, '3x1'), w(.66, 3., .6, 2.2, '3x1'), box(0, .3, 0, 6.8, 0, .6, '#7d4a3c', 'brick')])
house('Dean house 1', 881, 'stucco', '#dedad0', '#4a342a')
piece([15199], [w(.35, 1.5, 1.1, 2.3, '3x1'), box(.2, .5, .8, 1.05, .05, .4, '#a5303a'), w(.8, 1., 1.1, 2.3, '2x1')])
piece([15208], [w(.5, 1.7, .1, 2.5, '1x1', s='A', col='#4a342a')])
house('Red brick school', 2162, 'brick', '#9c5544', '#4a3a34')
for x, z, L, h_ in ((3874.22, 2959.58, 28.98, 5.1), (3897.71, 2964.68, 19.01, 5.), (3915.8, 2971.12, 19.31, 5.1), (3941.69, 2967.01, 21.52, 4.7)): flat(x, z, 195.6, L, 2405.3, h_, [w((i + .5) / round(L / 2.7), 1.5, 1.2, 3.1, '2x2') for i in range(round(L / 2.7))] + [tb('#d8d2c6', .25, .4)])
house('Yellow brick school', 2100, 'brick', '#b5a56e', '#8e3535')
flat(3808.2, 2998.12, 105.6, 31.11, 2404.88, 4.7, [q for i in range(8) for q in (w(.3 + .09 * i, 2.2, 1.5, 3.1, '3x2', col=WHT), box(.3 + .09 * i - .036, .3 + .09 * i + .036, .6, 1.45, .03, .1, '#8e3535'))] + [tb('#8e3535', .5, .5)])
house('West Hallam house 2', 2509, 'board', '#b3b0a6', '#b5303a')
flat(2941.89, 2716.03, 195., 3.87, 2409.81, 5.5, [w(.3, 1., 1.2, 2.5, '2x2'), d(.74, '#b5303a')])
flat(2946.21, 2717.06, 178.6, 2.61, 2411.59, 5., [w(.5, 1.6, .8, 2.3, '4x3')])
def tone(c):  # under the game's sun strong colours come out stronger than on a photograph
    v = np.array([int(c.group(0)[i:i + 2], 16) for i in (1, 3, 5)], float); s_ = 1 - v.min() / max(v.max(), 1); k = min(1, max(0, (s_ - .22) / .3)); b_ = v[0] > v[1] > v[2] and v[0] < 190; v = (v + (v.mean() - v) * (.46 if b_ else .32) * k) * (1 - (.16 if b_ else .1) * k); return '#' + ''.join(f'{int(round(q)):02x}' for q in v)
OUT = [re.sub('#[0-9a-f]{6}', tone, l) for l in OUT]
if 'write' in sys.argv:
    f = f'{P}/facades.txt'; T = open(f, encoding='utf8').read(); R = '% National Register houses (register.py)'; a, b = T.split(R); a = a.split(MARK)[0].rstrip(); open(f, 'w', encoding='utf8').write(a + f'\n\n{MARK} (aspenvictorian.com, aspenmod.com)\n' + '\n'.join(OUT) + '\n\n' + R + b)
print(sum(l.startswith('F ') for l in OUT), 'walls of', sum(l.startswith('% ') for l in OUT), 'houses')
