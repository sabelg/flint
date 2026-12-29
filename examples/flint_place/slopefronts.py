"""python slopefronts.py PLACE : after `newhouses.py PLACE slopes` and quick.sh. Fits the approved fronts of houses with sloped roofs to their true walls and keeps the houses where every front stays what it was:
the same width and height within a small step. -> PLACE/slope_ok.json (houses), PLACE/pins.json (where every front stands now). Then newhouses.py and the rest again."""
import sys, json, subprocess, numpy as np, os, math, town_io, collections
P = sys.argv[1]; T = json.load(open(f'{P}/slope_try.json')); old = json.load(open(f'{P}/pins_first.json')); subprocess.run([sys.executable, 'facades.py', P, 'pins'], check=True, stdout=subprocess.DEVNULL); new = json.load(open(f'{P}/pins.json')); ok = []; why = {}
NO = [l.strip() for l in open(f'{P}/slopeskip.txt') if l.strip() and l[0] != '%'] if os.path.exists(f'{P}/slopeskip.txt') else []
T = {k: fs for k, fs in T.items() if not any(l[2:].startswith(n) for l in fs for n in NO)}
for k, fs in T.items():
    r = []
    for l in fs:
        if l not in new or l not in old: r.append('gone'); continue
        a, b = old[l], new[l]; d = np.array(b[0]) - np.array(a[0]); n, t = np.array(a[1]), np.array(a[2]); free = 'free' in l.split('|')[4]
        if np.array(b[1]) @ n < .985: r.append('turned')
        elif abs(d @ n) > 2.2: r.append('other wall')
        elif abs(d @ t) > 1.2: r.append('beside')
        elif abs(b[4] - a[4]) > max(.8, .1 * a[4]): r.append('width %.1f %.1f' % (a[4], b[4]))
        elif abs((b[6] - b[5]) - (a[6] - a[5])) > .7: r.append('height %.1f %.1f' % (a[6] - a[5], b[6] - b[5]))
    (ok.append(k) if not r else why.__setitem__(k, r))
# the true wall is broken where the front is one piece: the front keeps its size and goes to the line where most of the wall stands
W, V, ii, pos, _, _ = town_io.load(P); ii = np.array(ii); [ii.__setitem__(slice(q[3], q[3] + q[4]), ii[q[3]:q[3] + q[4]] + q[2]) for q in W['tiles']]; TR = pos[ii.reshape(-1, 3)]; NR = np.cross(TR[:, 1] - TR[:, 0], TR[:, 2] - TR[:, 0]); NR /= np.linalg.norm(NR, axis=1)[:, None] + 1e-9; CT = TR.mean(1)
def along(c, n, t, w_, foot):  # how high the wall stands, every quarter metre
    k = np.nonzero((np.hypot(CT[:, 0] - c[0], CT[:, 2] - c[1]) < w_ + 25) & (np.abs(NR[:, 0] * n[0] + NR[:, 2] * n[1]) > .95))[0]; q = TR[k]; u = (q[:, :, [0, 2]] - c) @ t; o = (q[:, :, [0, 2]] - c) @ n; g = np.abs(o).max(1) < .9; u, y = u[g], q[g][:, :, 1]; out = []
    for x in np.arange(-w_ / 2 + .25, w_ / 2 - .2, .25):
        b = -1e9
        for i in np.nonzero((u.min(1) <= x) & (u.max(1) >= x))[0]:
            for p, r in ((0, 1), (1, 2), (2, 0)):
                a0, a1 = u[i, p], u[i, r]
                if (a0 - x) * (a1 - x) <= 0 and abs(a1 - a0) > 1e-6: b = max(b, y[i, p] + (y[i, r] - y[i, p]) * (x - a0) / (a1 - a0))
        if b > foot + 1.5: out.append(b)
    return out if len(out) > .8 * w_ / .25 - 3 else []
w = np.array([q[:7] for q in town_io.walls(V, pos, np.ones(len(V), bool))]); skin = []; moved = {}; bad2 = {}; TOP = {}
TALL = json.load(open(f'{P}/fronts_tall.json'))  # how high the highest window of each front reaches
for k in list(why):
    r = []; sh = {}
    for l in T[k]:
        a = old.get(l)
        if not a: r.append('gone'); continue
        c, n, t = [np.array(v) for v in a[:3]]; W2 = a[4]; q = w[(np.hypot(w[:, 0] - c[0], w[:, 1] - c[1]) < W2 + 16) & (w[:, 2] * n[0] + w[:, 3] * n[1] > .95)]; o = []; tp = []
        for u in np.arange(-W2 / 2 + .25, W2 / 2, .5):
            best = None
            for x, z, nx, nz, L, f0, t0 in q:
                e = np.array([nz, -nx]); d = c + t * u - [x, z]; m = np.array([nx, nz])
                if abs(d @ e) > L / 2 + .15 or t0 - max(f0, a[5]) < 1.6 or f0 > a[5] + 2.2: continue
                h = -(d @ m)
                if abs(h) < 2.3 and (best is None or h > best[0]): best = (h, t0)
            if best: o.append(best[0]); tp.append(best[1])
        need = W2 / .5
        if len(o) < .8 * need: r.append('open'); continue
        m = float(np.median(o)); o = np.array(o)
        if (np.abs(o - m) < .55).mean() < .75: r.append('stepped'); continue
        if (o > m + .55).mean() > .1: r.append('bay'); continue
        ys = along(c + n * m, n, t, W2, a[5])
        if not ys: r.append('open'); continue
        top = float(np.percentile(ys, 6)); tall = TALL.get(l, 0)  # under a gable the front ends at the eaves
        if l.split('|')[5].strip() != 'city' and top < a[6] - .6: r.append('lower than the photo'); continue
        if l.split('|')[5].strip() == 'city' and abs(top - a[6]) > .35:  # the City's wall is higher or lower than the one we had: the front follows, as long as its windows fit under it
            if top - a[5] < tall + .12: r.append('windows higher than the wall'); continue
            if top - a[6] > 1.2 or top - a[6] < -4: r.append('height'); continue
            TOP[l] = top
        sh[l] = m
    if r: bad2[k] = r
    else: moved[k] = sh
# what is left: the front is taken apart, and each window and door goes to the outermost true wall that is wide and high enough for it
PT = json.load(open(f'{P}/front_parts.json')); SP = {}; third = []; bad3 = {}; XY = {'w': 0, 'd': 0, 'v': 0, 'b': 0, 'f': 0, 'n': 0, 't': 0, 'm': 0, 'a': 1, 's': 1, 'g': 1, 'h': 1, 'e': 1, 'p': 2, 'q': 2}
def span(p): k = XY.get(p[0]); return (p[1], p[3]) if k == 0 else (p[1], p[2]) if k == 1 else (p[1], p[1]) if k == 2 else None
def high(p): return p[4] if XY[p[0]] == 0 else p[4] if p[0] == 'e' else 0
def moved_part(p, d, lo, hi):  # d: where the new front begins on the old one; long parts are cut at the ends of the wall
    q = list(p); k = XY[p[0]]
    if k == 2: q[1] = round(p[1] - d, 3); return q
    i1 = 3 if k == 0 else 2; cut = p[0] in 'bmfnes'; a, b = (max(p[1], lo), min(p[i1], hi)) if cut else (p[1], p[i1]); q[1], q[i1] = round(a - d, 3), round(b - d, 3); return q
for k in list(bad2):
    fr = {}; r = []
    for l in T[k]:
        a = old.get(l); ps = PT.get(l)
        if not a or ps is None or a[9] < 0 and not ps: continue
        c, n, t = [np.array(v) for v in a[:3]]; W2, foot = a[4], a[5]; wl = []
        for x, z, nx, nz, L, f0, t0 in w[(np.hypot(w[:, 0] - c[0], w[:, 1] - c[1]) < W2 + 18) & (w[:, 2] * n[0] + w[:, 3] * n[1] > .95) & (w[:, 6] - np.maximum(w[:, 5], foot) > 1.4) & (w[:, 4] > .7)]:
            m = np.array([nx, nz]); e = np.array([nz, -nx]); h = (np.array([x, z]) - c) @ n; u = (np.array([x, z]) - c) @ t + W2 / 2; a0, a1 = u - L / 2, u + L / 2
            if not (-7.5 < h < 2.6) or a1 < .4 or a0 > W2 - .4: continue
            wl.append(dict(h=float(h), a=float(a0), b=float(a1), c=np.array([x, z]), n=m, t=e, L=float(L), foot=float(f0)))
        # pieces in one line are one wall
        wl.sort(key=lambda q: q['a']); mw = []
        for q in wl:
            o_ = next((m for m in mw if m['n'] @ q['n'] > .985 and abs(m['h'] - q['h']) < .4 and -.4 < q['a'] - m['b'] < .4 and abs(m['foot'] - q['foot']) < 1.6), None)
            if o_: o_['b'] = max(o_['b'], q['b']); o_['ps'].append(q)
            else: mw.append(dict(q, ps=[q]))
        wl = sorted(mw, key=lambda q: -q['h'])
        for q in wl:  # how high it stands along its length
            q['x'] = []; q['y'] = []
            for v in q['ps']:
                m_ = along(v['c'], v['n'], v['t'], v['b'] - v['a'], foot); xs = np.linspace(v['a'] + .25, v['b'] - .25, len(m_)) if m_ else []; q['x'] += list(xs); q['y'] += [y - foot for y in m_]
            q['x'], q['y'] = np.array(q['x']), np.array(q['y'])
        wl = [q for q in wl if len(q['x'])]
        def tall(q, x0, x1): m_ = (q['x'] > x0 - .2) & (q['x'] < x1 + .2); return float(q['y'][m_].min()) if m_.any() else 0.
        need = [p for p in ps if p[0] in 'wd']; best = None
        def fit(p, s, z, slack=.2):  # the wall that carries this window: how far it moves along it, how far up or down, how much narrower it gets
            c_ = (p[1] + p[3]) / 2 + s; hw = (p[3] - p[1]) / 2; r_ = None
            for sw in (1., .86, .74) if p[0] == 'w' and hw > .8 else (1.,):
                for dy in (0, -.3, .3, -.6, .6, -.9, .9, -1.2, 1.2) if p[0] == 'w' and p[2] > 2.2 else (0, .25) if p[0] == 'w' else (0,):
                    x0, x1 = c_ - hw * sw, c_ + hw * sw; top = p[4] * z + dy; low_ = p[2] * z + dy; k_ = abs(dy) * 1.3 + (1 - sw) * 7
                    if r_ is not None and k_ >= r_[4]: continue
                    for i, q in enumerate(wl):
                        if x1 - x0 > q['b'] - q['a'] + .1 or q['foot'] - foot > low_ + .25: continue
                        d = max(0, q['a'] + .12 - x0) - max(0, x1 - q['b'] + .12)
                        if abs(d) < .02: d = 0
                        if abs(d) > 1.15 or tall(q, x0 + d, x1 + d) < top - .1: continue
                        if r_ is None or k_ + abs(d) < r_[4] - .3: r_ = (i, d, dy, sw, k_ + abs(d))
                        if abs(d) < .05: break
            return r_
        for z in (1., .95, .9, .85, .8):
            for s in np.arange(-2., 2.01, .25):
                f_ = [fit(p, s, z) for p in need]; lost = sum(v is None for v in f_); c_ = lost * 10 + sum(v[4] for v in f_ if v) * .8 + abs(s) * .7 + (1 - z) * 14
                if best is None or c_ < best[0]: best = (c_, s, z, lost)
        _, SH, ZS, lost = best if best else (0, 0., 1., 0)
        if lost > max(0, .12 * len(need)):
            r.append('windows without a wall')
            if 'say' in sys.argv: print(l.split('|')[0][2:34], 'wide %.1f' % W2, 'lost', lost, 'of', len(need), 'shift', SH, 'scale', ZS, '| walls', [(round(q['h'], 1), round(q['a'], 1), round(q['b'], 1), round(q['foot'] - foot, 1), round(float(np.median(q['y'])), 1)) for q in wl], '| lost', [(p[0], round(p[1] + SH, 1), round(p[3] + SH, 1), round(p[2] * ZS, 1), round(p[4] * ZS, 1)) for p in need if fit(p, SH, ZS) is None][:5])
            continue
        def stretched(p):  # the front as it stands on the true walls: moved along and a little lower
            q = list(p); k_ = XY[p[0]]
            for i in ((1, 3) if k_ == 0 else (1, 2) if k_ == 1 else (1,)): q[i] = p[i] + SH
            for i in ((2, 4) if k_ == 0 else (3, 4) if p[0] in 'ageh' and p[0] != 'h' else (2, 3) if p[0] in 'pq' else (4, 5) if p[0] == 'h' else (3, 5) if p[0] == 's' else ()): q[i] = p[i] * ZS
            return q
        if any(span(p) is None for p in ps): r.append('part'); continue
        place = []; taken = {}
        for p in ps:
            p1 = stretched(p); s_ = span(p1); got = []
            if p[0] in 'wd':
                v = fit(p, SH, ZS)
                if v is None: continue
                m_ = (p1[1] + p1[3]) / 2 + v[1]; h_ = (p1[3] - p1[1]) / 2 * v[3]; p1[1], p1[3] = m_ - h_, m_ + h_; p1[2] += v[2]; p1[4] += v[2]
                if any(min(p1[3], o_[1]) - max(p1[1], o_[0]) > .15 and min(p1[4], o_[3]) - max(p1[2], o_[2]) > .15 for o_ in taken.get(v[0], [])): continue
                taken.setdefault(v[0], []).append((p1[1], p1[3], p1[2], p1[4])); got = [v[0]]
            elif p[0] in 'vtgpqah':
                x0, x1 = s_; got = [i for i, q in enumerate(wl) if q['a'] - .6 <= x0 and x1 <= q['b'] + .6 and (p[0] not in 'vt' or tall(q, x0, x1) > high(p1) - .12)][:1]
            else:
                y = high(p1) or 0; seen_ = []
                for i, q in enumerate(wl):  # a band runs over every wall that you see at its height
                    lo, hi = max(s_[0], q['a']), min(s_[1], q['b'])
                    for s0, s1 in seen_:
                        if s0 <= lo and hi <= s1: lo = hi
                    if hi - lo > .3 and tall(q, lo, hi) > y - .3: got.append(i); seen_.append((lo, hi))
            place += [(p1, i) for i in got]
        seg = {}
        for p, i in place: seg.setdefault(i, []).append(p)
        cover = np.zeros(max(2, int(W2 * 4)), bool); X_ = (np.arange(len(cover)) + .5) / 4 + SH
        for i, q in enumerate(wl):  # the outermost walls wear the front's material even without a window
            v = (X_ > q['a']) & (X_ < q['b'])
            if (v & ~cover).sum() * .25 > .8: seg.setdefault(i, [])
            if i in seg: cover |= v
        if cover.mean() < .55: r.append('hardly any wall'); continue
        G = []
        for i, pp in sorted(seg.items()):
            q = wl[i]; far = [v for p in pp for v in span(p)]; lo, hi = max(q['a'], min([SH - .3, *far])), min(q['b'], max([W2 + SH + .3, *far])); m_ = (q['x'] > lo - .1) & (q['x'] < hi + .1)
            if hi - lo < .6 or not m_.any():
                if any(p[0] in 'wd' for p in pp): r.append('wall too small')
                continue
            ys = q['y'][m_] + foot
            top = float(np.percentile(ys, 5)); at = q['c'] + q['n'] * .06 + q['t'] * ((lo + hi) / 2 - (q['a'] + q['b']) / 2); G.append(dict(at=[at.tolist(), q['n'].tolist(), q['t'].tolist()], w=round(hi - lo, 3), top=top, parts=[moved_part(p, lo, lo, hi) for p in pp]))
        fr[l] = G
    if r or not fr: bad3[k] = r or ['nothing']
    else: third.append(k); SP.update(fr)
json.dump(SP, open(f'{P}/slope_split.json', 'w')); print('taken apart', len(third), 'left', len(bad3), collections.Counter(q for r in bad3.values() for q in r) if 'collections' in globals() else '')
P2 = dict(old); [P2.__setitem__(l, new[l]) for k in ok for l in T[k]]
for k, sh in moved.items():
    for l, m in sh.items(): a = json.loads(json.dumps(old[l])); m += .06; [a[i].__setitem__(j, a[i][j] + a[1][j] * m) for i in (0,) for j in (0, 1)]; a[6] = TOP.get(l, a[6]); P2[l] = a
skin = [l for k in [*ok, *moved] for l in T[k]]; json.dump(P2, open(f'{P}/pins.json', 'w')); json.dump(skin, open(f'{P}/slope_skin.json', 'w')); json.dump([*ok, *moved, *third], open(f'{P}/slope_ok.json', 'w')); import collections; print('houses measured again', len(ok), 'moved to the true wall', len(moved), 'left', len(bad2), collections.Counter(q for r in bad2.values() for q in r))
