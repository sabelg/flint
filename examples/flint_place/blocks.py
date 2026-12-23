"""python3 blocks.py PLACE : the historic corners. PLACE/blocks.txt: kind | name | face | x z width top | corner | photo -> extra.blocks. Shops on those walls move onto the wall, take the building's colours, and gaps get a plain shop window."""
import sys, json, math, numpy as np
P = sys.argv[1]; J = json.load(open(f'{P}/web/world.json')); G = np.array([.9632, .2688]); DIR = dict(E=G, W=-G, S=np.array([-.2688, .9632]), N=np.array([.2688, -.9632])); out = []; COL = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6}; AW = {2: 1, 6: 1, 7: 1}; K9 = 1024 + 0; rec = 0; new = 0; low = J['low']; J['signs'] = [s for s in J['signs'] if len(s) < 11]; J['extra']['roof'] = [q for q in J['extra'].get('roof', []) if q[5] != 3]
for ln in open(f'{P}/blocks.txt'):
    if not ln.strip() or ln[0] == '#': continue
    q = [s.strip() for s in ln.split('|')]; k = int(q[0]); d = DIR[q[2]] if q[2] in DIR else np.array([float(v) for v in q[2].split(',')]); d = d / np.hypot(*d); t = np.array([d[1], -d[0]]); mx, mz, w, top = [float(v) for v in q[3].split()]; c = np.array([mx, mz]); photo = int(q[5]); taken = []; gr = []
    if k in (9, 11): J['signs'] = [s for s in J['signs'] if not (abs((np.array([s[1], s[3]]) - c) @ d) < 3.5 and abs((np.array([s[1], s[3]]) - c) @ t) < w / 2 + .6 and s[4] * d[0] + s[5] * d[1] > .9 and not (len(q) > 6 and q[6].split(':')[0] == s[0]))]
    if len(q) > 6 and q[6]:  # name:kind:width:off  a shop that the lists do not have
        nm, kd, wd, of = (q[6].split(':') + ['0'])[:4]; n_ = sorted((math.hypot(s[1] - mx, s[3] - mz), s[2]) for s in J['signs'] if s[2])[:2]; J['signs'] = [s for s in J['signs'] if s[0] != nm]; J['signs'].insert(max(i for i, s in enumerate(J['signs']) if s[0]) + 1, [nm, round(mx + t[0] * float(of), 2), n_[0][1], round(mz + t[1] * float(of), 2), round(d[0], 3), round(d[1], 3), float(wd), int(kd), 1000 + COL.get(k, 0) * 8, int(k in (9, 11)), 1])
    for s in J['signs']:
        e = np.array([s[1], s[3]]) - c
        if abs(e @ d) < 1.8 and abs(e @ t) < w / 2 + .3 and s[4] * d[0] + s[5] * d[1] > .9:
            u = e @ t + w / 2
            if s[2]: gr.append((u, s[2]))
            if s[9] or photo: continue
            if len(s) < 11: s[1] = round(s[1] - d[0] * (e @ d - .03), 3); s[3] = round(s[3] - d[1] * (e @ d - .03), 3)
            s[8] = 1000 + COL.get(k, 0) * 8 + (int(s[8]) % 3 if s[8] < 1000 else int(s[8]) % 8 % 3) + (4 if AW.get(k) else 0); rec += 1; taken.append((u - s[6] / 2, u + s[6] / 2))
    taken.sort(); gaps = []; a = 0.
    for x0, x1 in taken + [(w, w)]:
        if x0 - a > .05: gaps.append([a, x0])
        a = max(a, x1)
    ground = float(np.median([g for _, g in gr])) if gr else None; rest = []
    for x0, x1 in gaps:
        n = max(0, int((x1 - x0 - .3) // 3.4)) if ground and not photo and k < 11 and k not in (8, 9) and w > 5 and top - ground > 5 else 0
        if not n: rest.append([round(x0, 2), round(x1, 2)]); continue
        ww = min(5.6, (x1 - x0 - .3) / n); n = int(round((x1 - x0 - .3) / ww)); pad = (x1 - x0 - ww * n) / (n + 1); rest += [[round(x0 + i * (ww + pad), 2), round(x0 + i * (ww + pad) + pad, 2)] for i in range(n + 1) if pad > .02]
        for i in range(n):
            u = x0 + pad + i * (ww + pad) + ww / 2; p = c + t * (u - w / 2) + d * .03; g = min(gr, key=lambda z: abs(z[0] - u))[1]; J['signs'].append(['', round(p[0], 3), g, round(p[1], 3), round(d[0], 3), round(d[1], 3), round(ww, 2), int((i * 7 + k) % 11), 1000 + COL.get(k, 0) * 8 + (i % 3) + (4 if AW.get(k) and i % 2 else 0), 0, 1]); new += 1
    if k == 2 and q[4] == '2': p = c + t * w / 2 - d * .75 - t * .75; J['extra'].setdefault('roof', []).append([round(p[0], 2), round(top - low - 1.1, 2), round(p[1], 2), .6, .3, 3])
    out.append([k, *[round(float(v), 3) for v in (c[0], c[1], d[0], d[1], w, 0, top)], int(q[4]), photo, rest])
J['extra']['blocks'] = out; json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('blocks', len(out), 'shops repainted', rec, 'windows added', new)
