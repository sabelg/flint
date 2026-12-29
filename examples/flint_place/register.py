"""python register.py PLACE : fronts of the old houses in the National Register, from its descriptions and photographs of 1974-1986 -> the last block of PLACE/facades.txt.
Every wall is given by its two ends on the ground, left and right as seen from the street."""
import sys, math
P = sys.argv[1]; O = []; MARK = '% National Register houses (register.py)'
def wall(name, A, B, foot, top, mat, parts, opt='cap 0 nopaint', out=0.):
    dx, dz = B[0] - A[0], B[1] - A[1]; L = math.hypot(dx, dz); t = (dx / L, dz / L); n = (-t[1], t[0]); f = math.degrees(math.atan2(n[0], -n[1])) % 360; x, z = (A[0] + B[0]) / 2 + n[0] * out, (A[1] + B[1]) / 2 + n[1] * out
    O.append(f'F {name} | {x:.2f} {z:.2f} {f:.1f} | 39.193 -106.823 {(f + 180) % 360:.0f} 0 | {mat} | -{L / 2:.2f}m {L / 2:.2f}m free {foot:.2f} | {top:.2f}m | {opt}'); O.extend(parts); O.append('')
    return L
m = lambda *v: ' '.join(f'{q:.2f}m' if isinstance(q, (int, float)) else q for q in v)
def win(x0, y0, x1, y1, g='1x2', c='#efeadf', s='C'): return f'w {m(x0, y0, x1, y1)} {g} {c} {s}'
SIZE = {'Shilling-Lamb tower east': (1.8, 6.2, 2402.4), 'Shilling-Lamb tower north': (2.1, 6.2, 2402.4), 'Shilling-Lamb tower corner': (1.4, 6.3, 2402.4), 'Shilling-Lamb tower south': (1.4, 6.4, 2402.4), 'Shilling-Lamb south bay': (3.8, 4.1, 2402.4),
    'Dixon-Markle corner bay north': (2.8, 6.05, 2411.7), 'Dixon-Markle corner bay east': (1.9, 6.05, 2411.7), 'Dixon-Markle corner bay west': (1.7, 5.9, 2411.7), 'Dixon-Markle east bay': (6.0, 3.5, 2411.7),
    'Judge Shaw house': (5.3, 7.6, 2402.4), 'Judge Shaw front gable': (2.5, 7.6, 2402.4), 'Judge Shaw front gable 2': (2.2, 7.6, 2402.4), 'Judge Shaw east part': (3.2, 6.8, 2402.2)}  # wide, high, foot
def city(name, x, z, f, mat, parts):  # a wall of the City's outline, by its middle
    L, top, foot = SIZE[name]; r = math.radians(f); t = (-math.cos(r), -math.sin(r)); wall(name, (x - t[0] * L / 2, z - t[1] * L / 2), (x + t[0] * L / 2, z + t[1] * L / 2), foot, top, mat, parts, out=.03)
# ---- Pioneer Park (Henry Webber house), 442 West Bleeker: painted brick below, a steep mansard with pedimented dormers above, two bays and the porch between them
o, e, u = (3433.6, 2940.2), (.961, .276), (.276, -.961); W = lambda a, b: (o[0] + e[0] * a + u[0] * b, o[1] + e[1] * a + u[1] * b); PINK, WH, SL = '#c99a8e', '#f0ebe0', '#45444a'; F0 = 2410.8
wall('Pioneer Park', W(0, 1.5), W(12.7, 1.5), F0, 4.0, 'brick ' + PINK, [f'd {m(4.65, .8, 5.95, 3.2)} 2x1 {WH} S', win(11.1, 1.2, 12.0, 3.0, '1x2', WH, 'S'), f'e {m(4.0, 6.6, .1, .8)} 0 1.55 #9a9086 stone', f'e {m(4.5, 6.1, .1, .45)} 1.55 1.95 #9a9086 stone',
    f's {m(.1, 10.5, 4.3, 3.6)} 0 1.85 {SL} shingle 1.0 {WH}', f'p {m(4.2, .8, 3.5)} 1.6 .08 {WH}', f'p {m(6.4, .8, 3.5)} 1.6 .08 {WH}', f'n {m(4.3, 3.2, 6.35, 3.45)} .16 .07 1.6 {WH}', f'e {m(1.0, 9.5, 3.9, 7.42)} -9.2 -1.05 #55534f roof',
    f's {m(-.15, 10.6, 7.45, 4.2)} -1.05 .25 {SL} shingle 1.15 {WH}', f'e {m(.9, 9.6, 7.36, 7.6)} -1.3 -.95 {WH}', f'e {m(3.3, 3.9, 7.4, 8.9)} -5 -4.3 #9a5a48 brick', f'e {m(7.0, 7.6, 7.4, 8.9)} -5 -4.3 #9a5a48 brick'], 'cap 10.4 whole clear 2 overpaint')
for i, (x0, x1) in enumerate(((.35, 4.0), (6.6, 10.25))):
    c = [(x0, 1.5), (x0 + 1.05, .1), (x1 - 1.05, .1), (x1, 1.5)]
    for j in range(3):
        L = math.hypot(c[j + 1][0] - c[j][0], c[j + 1][1] - c[j][1]); ws = [win(L / 2 - .42, 1.1, L / 2 + .42, 3.05, '1x2', WH, 'SH')]
        wall(f'Pioneer Park bay {i + 1}{"abc"[j]}', W(*c[j]), W(*c[j + 1]), F0, 3.65, 'brick ' + PINK, ws + [f'b {m(0, 3.3, L, 3.55)} .08 {WH}', f'b {m(0, -.2, L, .7)} .05 #9a9086 stone'])
for nm, A, B, ds in (('west', W(0, 11.4), W(0, 1.5), (2.8, 7.0)), ('north', W(10.4, 11.4), W(0, 11.4), ()), ('east', W(10.4, 1.5), W(10.4, 11.4), (2.8, 7.0))):
    L = math.hypot(A[0] - B[0], A[1] - B[1]); wall('Pioneer Park mansard ' + nm, A, B, F0, 4.0, 'none ' + SL, [f's {m(-.2, L + .2, 7.45, 4.2)} -1.05 .25 {SL} shingle 1.15 {WH}'])
for nm, A, B in (('east wall', W(12.75, 1.42), W(12.95, 11.5)), ('west wall', W(-.03, 11.4), W(-.03, 1.42))):
    wall('Pioneer Park ' + nm, A, B, F0, 4.0, 'brick ' + PINK, [win(x, 1.1, x + .85, 3.0, '1x2', WH, 'SH') for x in (1.6, 4.6, 7.6)] + [f'b {m(0, 3.65, 9.8, 3.95)} .1 {WH}'], out=.12)
def dormer(nm, A, B, x): 
    t = ((B[0] - A[0]), (B[1] - A[1])); L = math.hypot(*t); t = (t[0] / L, t[1] / L); wall(nm, (A[0] + t[0] * (x - .75), A[1] + t[1] * (x - .75)), (A[0] + t[0] * (x + .75), A[1] + t[1] * (x + .75)), F0 + 4.75, 1.95, 'clap ' + WH, [win(.35, .25, 1.15, 1.7, '1x2', WH), f'e {m(0, 1.5, -.4, 1.93)} -1.5 -.05 {SL} shingle', f'g {m(-.05, 1.55, 1.95, 2.55)} {WH} clap {WH}'])
for k, x in enumerate((2.2, 8.35)): dormer(f'Pioneer Park dormer {k + 1}', W(0, 1.6), W(10.4, 1.6), x)
for k, x in enumerate((2.8, 7.0)): dormer(f'Pioneer Park dormer {k + 3}', W(.1, 11.4), W(.1, 1.5), x); dormer(f'Pioneer Park dormer {k + 5}', W(10.3, 1.5), W(10.3, 11.4), x)
# ---- Shilling-Lamb house, 525 North Second: a two-storey corner tower, the porch beside it with a small gable over the steps
C, s_, i_ = (3665.9, 2702.4), (-.28, .96), (-.96, -.28); S = lambda a, b: (C[0] + s_[0] * a + i_[0] * b, C[1] + s_[1] * a + i_[1] * b); BL = '#75869a'; F0 = 2402.4
wall('Shilling-Lamb house', S(6.7, 2.1), S(.15, 2.1), F0, 6.6, 'clap ' + BL, [f'd {m(.75, 1.05, 1.7, 3.25)} 1x2 {WH}', win(2.6, 1.6, 3.5, 3.5), win(4.6, 1.6, 5.5, 3.5), f'e {m(0, 6.55, -.2, 1.0)} 0 2.05 #a08c78 stone', f'e {m(0, 6.55, 1.0, 1.07)} 0 2.12 #8a7c6c', f'e {m(.3, 2.1, -.2, .72)} 2.05 2.4 #9a9084 stone', f'e {m(.3, 2.1, -.2, .42)} 2.4 2.75 #9a9084 stone',
    f's {m(0, 6.55, 5.3, 4.0)} 0 2.35 #6a5a4c shingle 0 {WH}', f's {m(0, 6.7, 6.95, 6.55)} -.2 .4 #6a5a4c shingle 0 {WH}', *[f'p {m(x, 1.07, 3.95)} 2.0 .06 {WH}' for x in (.12, 2.25, 4.4, 6.4)], f'n {m(.15, 3.62, 6.4, 3.85)} .12 .06 2.0 {WH}', f'e {m(.1, 6.45, 3.85, 3.98)} 1.94 2.06 {WH}', f'nn {m(2.3, 1.2, 6.4, 1.85)} .14 .05 1.98 2.03 {WH}', f'e {m(2.3, 6.4, 1.85, 1.93)} 1.96 2.05 {WH}'], 'cap 0 clear 2.6 overpaint')
wall('Shilling-Lamb porch gable', S(6.75, -.2), S(4.3, -.2), F0, 3.9, 'none ' + BL, [f'g {m(.1, 2.35, 3.95, 5.15)} {BL} shingle {WH}', f'n {m(.8, 4.05, 1.65, 4.4)} .13 .06 0.02 {WH}'])
city('Shilling-Lamb tower east', 3663.2, 2710.5, 108, 'clap ' + BL, [win(.5, 1.4, 1.3, 3.3), win(.5, 4.2, 1.3, 5.7)])
city('Shilling-Lamb tower north', 3663.2, 2708.7, 73, 'clap ' + BL, [win(.65, 4.2, 1.45, 5.7)])
city('Shilling-Lamb tower corner', 3662.0, 2712.3, 145, 'clap ' + BL, [win(.3, 1.4, 1.1, 3.3), win(.3, 4.2, 1.1, 5.7)])
city('Shilling-Lamb tower south', 3660.7, 2712.6, 190, 'clap ' + BL, [])
city('Shilling-Lamb south bay', 3654.8, 2713.7, 196, 'clap ' + BL, [win(.35, 1.1, 1.15, 3.2), win(1.5, 1.1, 2.3, 3.2), win(2.65, 1.1, 3.45, 3.2)])
# ---- Dixon-Markle house, 135 East Cooper: bright blue clapboard, front gable, angled corner bay with an iron cresting, porch over the full width
B2 = '#6489aa'; F0 = 2411.7
wall('Dixon-Markle gable', (3791.85, 3459.5), (3787.15, 3458.1), F0, 5.75, 'clap ' + B2, [win(1.15, 3.95, 1.95, 5.45), win(2.95, 3.95, 3.75, 5.45), win(.9, 1.1, 1.8, 2.75), f'd {m(3.1, .55, 4.0, 2.75)} 1x2 {WH}', f'b {m(0, 5.6, 4.9, 5.8)} .06 {WH}', f'g {m(0, 4.9, 5.8, 8.5)} {B2} shingle {WH}'], 'cap 0 overpaint', out=.2)
for nm, x, z, f, L, lo in (('north', 3794.6, 3460.3, 63, 2.8, 1), ('east', 3794.4, 3462.1, 149, 1.9, 1), ('west', 3792.8, 3459.2, 332, 1.7, 0)):
    xs = (.35, 1.6) if L > 2.5 else (L / 2 - .42,); city('Dixon-Markle corner bay ' + nm, x, z, f, 'clap ' + B2, [win(a, b, a + .84, c) for a in xs for b, c in ([(1.1, 2.7)] if lo else []) + [(3.95, 5.4)]] + ([f'b {m(0, 5.75, L, 6.05)} .14 {WH}', f'b {m(0, 3.1, L, 3.4)} .07 {WH}', f'nn {m(.05, 6.1, L - .05, 6.45)} .1 .03 .1 .13 #26262a', f'e {m(.05, L - .05, 6.45, 6.49)} .1 .13 #26262a'] if lo else []))
city('Dixon-Markle east bay', 3793.1, 3468.4, 106, 'clap ' + B2, [win(a, .9, a + .85, 2.75) for a in (1.4, 2.6, 3.8)] + [f'b {m(.2, 3.2, 5.8, 3.45)} .1 {WH}'])
# ---- Judge Shaw house (Newberry), 206 Lake Avenue: dark green, clapboard below and shingles above, two front gables, a wide porch at the south-west corner
GR = '#33493c'; F0 = 2401.9; a0, b0 = (3772.0, 2760.45), (3782.4, 2763.4); L = math.hypot(b0[0] - a0[0], b0[1] - a0[1]); t = ((b0[0] - a0[0]) / L, (b0[1] - a0[1]) / L); N = lambda x, back=0: (a0[0] + t[0] * x + t[1] * back, a0[1] + t[1] * x - t[0] * back)
def pair(x0, y0, x1, y1): return win(x0, y0, x1, y1, '2x2', WH)
city('Judge Shaw house', 3774.4, 2761.0, 202, 'clap ' + GR, []); O[-1:] = [f'm {m(0, 3.9, 5.3, 7.6)} shingle {GR}', pair(1.5, 4.4, 3.8, 6.2), f'v {m(.25, .55, 5.05, 3.35)} 1.7 #2c3d33', f'e {m(3.3, 4.2, .6, 2.75)} -1.6 -1.5 {WH}', f'e {m(1.0, 2.4, 1.3, 2.75)} -1.6 -1.5 #c9d2cf', *[f'p {m(x, .55, 3.35)} -.05 .07 {WH}' for x in (.35, 2.65, 4.95)], f'nn {m(.45, .75, 2.6, 1.4)} .14 .05 -.07 -.02 {WH}', f'e {m(.45, 2.6, 1.4, 1.48)} -.08 0 {WH}', f'e {m(3.0, 4.6, 0, .35)} .1 .6 #8a7c6c', f'b {m(0, 3.45, 5.3, 3.75)} .05 {WH}', '']
k_ = next(i for i in range(len(O)) if O[i].startswith('F Judge Shaw house |')); O[k_] = O[k_].replace('nopaint', 'overpaint')
city('Judge Shaw front gable', 3778.4, 2761.4, 199, 'clap ' + GR, [f'm {m(0, 3.9, 2.5, 7.6)} shingle {GR}', win(.8, 4.4, 1.7, 6.2), pair(.5, 1.1, 2.1, 2.7)])
city('Judge Shaw front gable 2', 3780.8, 2761.4, 198, 'clap ' + GR, [f'm {m(0, 3.9, 2.2, 7.6)} shingle {GR}'])
city('Judge Shaw east part', 3784.4, 2760.1, 196, 'clap ' + GR, [f'm {m(0, 3.9, 3.2, 6.7)} shingle {GR}', pair(.7, 4.3, 2.5, 5.9), pair(.7, 1.1, 2.5, 2.8), f'b {m(0, 6.5, 3.2, 6.8)} .15 {WH}'])
# ---- Wheeler-Stallard house, 620 West Bleeker: brick, triple windows under a wide front gable, shingles in the gable
BR = '#96513f'; F0 = 2413.15
wall('Wheeler-Stallard gable', (3242.55, 2879.2), (3248.0, 2880.8), F0, 6.3, 'brick ' + BR, [win(a, 1.3, a + .95, 3.4, '1x2', WH, 'S') for a in (1.0, 2.35, 3.7)] + [win(a, 4.35, a + .95, 6.05, '1x2', WH, '-') for a in (1.0, 2.35, 3.7)] + [f'b {m(.7, 3.75, 4.95, 3.9)} .08 {WH}', f'n {m(.75, 3.55, 4.9, 3.75)} .22 .1 .1 {WH}', f'g {m(-.1, 5.75, 6.3, 10.2)} #7d5a48 shingle {WH}'], out=.06)
wall('Wheeler-Stallard gable window', (3243.9, 2879.6), (3246.7, 2880.4), F0 + 7.1, 1.35, 'none #7d5a48', [], out=.12)
# ---- Hallett house, 432 West Francis: one storey, the south gable and the bay
if __name__ == '__main__':
    f = f'{P}/facades.txt'; T = open(f, encoding='utf8').read().split(MARK)[0].rstrip() + '\n\n' + MARK + '\n'; open(f, 'w', encoding='utf8').write(T + '\n'.join(O) + '\n'); print(sum(l.startswith('F ') for l in O), 'walls written')
