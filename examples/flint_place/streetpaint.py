"""The paint of every other street, traced from the air photo. python streetpaint.py PLACE trace -> PLACE/streetpaint.json (slow, once); python streetpaint.py PLACE -> adds it to extra.more.mark"""
import sys, json, os, math, numpy as np, cv2
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D, U = C['wide'], C['deep'], C['unit']; OUT = f'{P}/streetpaint.json'; R = 8; HALF = 13
KINDS = ('residential', 'tertiary', 'secondary', 'primary', 'trunk', 'unclassified', 'living_street', 'tertiary_link', 'primary_link', 'secondary_link', 'trunk_link')
def chains(T):
    """pieces of one street joined end to end"""
    L = [(l['name'], l.get('one'), [tuple(p) for p in l['p']], l) for l in T['lanes'] if l['kind'] in KINDS and len(l['p']) > 1]; key = lambda p: (round(p[0], 1), round(p[1], 1)); out = []; used = set()
    for i, (n, o, p, l) in enumerate(L):
        if i in used: continue
        used.add(i); p = list(p); w = [l]
        for end in (1, 0):
            while True:
                e = p[-1] if end else p[0]; d = np.subtract(p[-1], p[-2]) if end else np.subtract(p[0], p[1]); best = None
                for j, (n2, o2, q, l2) in enumerate(L):
                    if j in used or n2 != n or o2 != o: continue
                    for r in (0, 1):
                        a = q if not r else q[::-1]
                        if o and r: continue
                        a = a if end else a[::-1]
                        if key(a[0]) == key(e): v = np.subtract(a[1], a[0]); c = float(d @ v / (np.hypot(*d) * np.hypot(*v) + 1e-9)); best = max(best or (-1, 0, None), (c, j, a), key=lambda t: t[0])
                if not best or best[0] < .8: break
                used.add(best[1]); w.append(L[best[1]][3]); p = p + list(best[2][1:]) if end else list(best[2][:0:-1]) + p
        out.append((n, bool(o), np.array(p, float), w))
    return out
def smooth(p, step=.5):
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > .2]]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; k = np.arange(0, s[-1], step); b = np.c_[np.interp(k, s, p[:, 0]), np.interp(k, s, p[:, 1])]; m = 9
    if len(b) < 2 * m + 2: return b
    w = np.hanning(2 * m + 1); w /= w.sum(); q = np.pad(b, ((m, m), (0, 0)), mode='reflect', reflect_type='odd'); return np.c_[np.convolve(q[:, 0], w, 'valid'), np.convolve(q[:, 1], w, 'valid')]
class Photo:
    def __init__(s):
        from pyproj import Transformer
        s.S = f'{P}/raw/air25/'; s.g = json.load(open(s.S + 'grid.json')); s.X = Transformer.from_crs(C['crs'], 3857, always_xy=True); s.c = {}
    def tile(s, r, q):
        if (r, q) not in s.c: f = f'{s.S}{r}_{q}'; im = cv2.imdecode(np.fromfile(f, 'u1'), 1) if os.path.exists(f) and os.path.getsize(f) > 200 else None; s.c[(r, q)] = im if im is not None else np.zeros((256, 256, 3), 'u1')
        return s.c[(r, q)]
    def strip(s, A, half=HALF, R=R):
        """the street laid straight: rows across (first row north or left), columns along"""
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]; n = int(L[-1] * R); H = int(2 * half * R); u = np.arange(n) / R; c = np.c_[np.interp(u, L, A[:, 0]), np.interp(u, L, A[:, 1])]; d = np.gradient(c, axis=0); d = np.c_[cv2.blur(d[:, :1], (1, 9)), cv2.blur(d[:, 1:], (1, 9))]; d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]; nn = np.c_[-d[:, 1], d[:, 0]]; v = (np.arange(H) + .5) / R - half
        O = np.zeros((H, n, 3), 'u1')
        for a in range(0, n, 800):
            b = min(n, a + 800); x = c[None, a:b, 0] + nn[None, a:b, 0] * v[:, None]; z = c[None, a:b, 1] + nn[None, a:b, 1] * v[:, None]; mx, my = s.X.transform(C['x0'] + x / U, C['y0'] + (D - z) / U); px = (mx - s.g['ox']) / s.g['res']; py = (s.g['oy'] - my) / s.g['res']; c0, c1, r0, r1 = int(px.min() // 256), int(px.max() // 256), int(py.min() // 256), int(py.max() // 256); I = np.concatenate([np.concatenate([s.tile(r, q) for q in range(c0, c1 + 1)], 1) for r in range(r0, r1 + 1)], 0); O[:, a:b] = cv2.remap(I, np.float32(px - c0 * 256 - .5), np.float32(py - r0 * 256 - .5), cv2.INTER_LINEAR)
        return O, c, nn
def ridge(I, R=R):
    """bright narrow stripes along the street: brighter than both sides"""
    I = cv2.blur(I, (int(1.6 * R) | 1, 1)); k = int(round(.45 * R)); up = np.roll(I, k, 0); dn = np.roll(I, -k, 0); up2 = np.roll(I, k * 2, 0); dn2 = np.roll(I, -k * 2, 0); r = cv2.blur(I, (1, 3)) - np.maximum(np.maximum(up, dn), np.maximum(up2, dn2)); r[:k * 2] = r[-k * 2:] = -99; return r
def path(E, lo, hi, step=4, bend=1):
    """the best line from end to end; E good per place (rows lo..hi)"""
    e = E[lo:hi, ::step]; n = e.shape[1]; c = np.zeros_like(e); b = np.zeros(e.shape, 'i2'); c[:, 0] = e[:, 0]
    for j in range(1, n):
        q = np.stack([np.roll(c[:, j - 1], s) - abs(s) * 3. for s in range(-bend, bend + 1)]); q[0 if bend else 0, -1] = -1e9; q[-1, 0] = -1e9; a = q.argmax(0); c[:, j] = q[a, np.arange(len(a))] + e[:, j]; b[:, j] = a - bend
    i = int(c[:, -1].argmax()); o = [i]
    for j in range(n - 1, 0, -1): i = i - b[i, j]; o.append(i)
    return np.array(o[::-1]) + lo
if __name__ == '__main__' and 'trace' in sys.argv:
    T = json.load(open(f'{P}/town.json')); PH = Photo(); out = []; NODES = [(p[0], p[1], l['name']) for l in T['lanes'] if l['kind'] in KINDS for p in (l['p'][0], l['p'][-1])]; near = lambda A, q: (lambda d: (int(d.argmin()), float(d.min())))(np.hypot(A[:, 0] - q[0], A[:, 1] - q[1]))
    for name, one, p, w in chains(T):
        if 'Main Street' in name and p[:, 0].max() > 3085: continue
        A = smooth(p)
        if len(A) < 60: continue
        O, c, nn = PH.strip(A); f = O.astype('f4'); lum = f.mean(-1); hw = max(max(l.get('l', l['w'] / 2), l.get('r', l['w'] / 2)) for l in w); H = O.shape[0]; mid = H // 2; lim = int(min(max(hw - .5, 9.) if w[0]['kind'] in ('trunk', 'primary', 'trunk_link', 'primary_link') else hw - .5, HALF - 1.5) * R)
        yy = (f[..., 2] + f[..., 1]) / 2 - f[..., 0]; yel = ridge(yy); wh = ridge(np.minimum(np.minimum(f[..., 0], f[..., 1]), f[..., 2])); br = ridge(np.maximum(f[..., 2], f[..., 1])); o = []; raw = br.copy(); E = np.clip(np.maximum(br, yel * 1.6), -4, 40); jn = [float(np.arange(len(A))[k] * .5) for q in NODES if q[2] != name for k, d in [near(A, q)] if d < 6]
        for _ in range(7):
            i = path(np.where(E > 11, E, -2.), mid - lim, mid + lim); j = np.minimum(np.arange(len(i)) * 4, E.shape[1] - 1); v = E[i, j]; on = v > 11
            if on.sum() * 4 / R < 9: break
            k = 21; dens = np.convolve(np.pad(on.astype('f4'), k // 2, 'edge'), np.ones(k) / k, 'valid')[:len(on)]; good = dens > .6; ex = yy[i, j] - (yy[np.maximum(i - 6, 0), j] + yy[np.minimum(i + 6, H - 1), j]) / 2; st = raw[i, j]
            for a, b in zip(i, j): E[max(0, a - 5):a + 6, b:b + 4] = -4
            a = 0; g = np.r_[good, False]; off = i / R + .5 / R - HALF; m = 4; sm = np.convolve(np.pad(off, m, 'edge'), np.ones(2 * m + 1) / (2 * m + 1), 'valid'); S = j / R
            while a < len(i):
                if not g[a]: a += 1; continue
                b = a
                while g[b]: b += 1
                a0, b0 = a, b - 1; a = b
                while a0 < b0 and not on[a0]: a0 += 1
                while b0 > a0 and not on[b0]: b0 -= 1
                if (b0 - a0) * 4 / R < 7: continue
                q = slice(a0, b0 + 1); yl = float(np.median(ex[q])); wt = float(np.median(st[q])); o.append([1 if yl > 5.5 else 0, round(yl, 1), round(wt, 1), [[round(float(x), 1), round(float(y), 2)] for x, y in zip(S[q][::8].tolist() + [S[b0]], sm[q][::8].tolist() + [sm[b0]])]])
            # short pieces in a row: a broken line
            r_ = np.diff(np.r_[0, (on & ~good).astype(int), 0]); runs = [(a, b) for a, b in zip(np.nonzero(r_ == 1)[0], np.nonzero(r_ == -1)[0]) if 1.4 <= (b - a) * 4 / R <= 6.5 and st[a:b].mean() > 20]; mids = np.array([(a + b) / 2 * 4 / R for a, b in runs])
            for (a, b), c_ in zip(runs, mids):
                if (np.abs(mids - c_) < 50).sum() >= 5: o.append([2 if np.median(ex[a:b]) < 5.5 else 3, round(float(np.median(ex[a:b])), 1), round(float(st[a:b].mean()), 1), [[round(float(S[a]), 1), round(float(sm[a]), 2)], [round(float(S[b - 1]), 1), round(float(sm[b - 1]), 2)]]])
        L = len(A) * .5; out.append(dict(name=name, one=one, len=round(L), hw=round(hw, 1), kind=w[0]['kind'], jn=[round(v, 1) for v in jn], a=[[round(float(v), 2) for v in q] for q in A[::4].tolist() + [A[-1].tolist()]], lines=o)); y = sum(l[3][-1][0] - l[3][0][0] for l in o if l[0] == 1); wl = sum(l[3][-1][0] - l[3][0][0] for l in o if l[0] == 0 and l[2] > 26); ds = sum(l[0] > 1 for l in o)
        if y > 15 or wl > 40 or ds > 5: print(f'{name or "-":30s} {L:6.0f} m  yellow {y:6.0f}  white {wl:6.0f}  dashes {ds:4d}  half {hw:.1f}', flush=True)
    json.dump(out, open(OUT, 'w'), separators=(',', ':')); print(len(out), 'streets traced')

def clean(q, K):
    """what of the traced lines is paint: yellow in the middle, white where a road has lines at all and no kerb is meant"""
    A = np.array(q['a'], float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]; dA = np.gradient(A, axis=0); dA /= np.maximum(np.hypot(*dA.T), 1e-6)[:, None]
    def at(s, v): x = np.interp(s, L, A[:, 0]); z = np.interp(s, L, A[:, 1]); dx = np.interp(s, L, dA[:, 0]); dz = np.interp(s, L, dA[:, 1]); return np.c_[x - dz * v, z + dx * v]
    big = q['kind'] in ('trunk', 'primary', 'secondary', 'tertiary', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'); Y, out = [], []
    for k, yl, wt, l in q['lines']:
        l = np.array(l); n = l[-1, 0] - l[0, 0]
        if k == 1 and np.abs(l[:, 1]).max() < 5 and n > 8 and wt > 10: Y.append(l)
    Y.sort(key=lambda l: l[0, 0]); J = []
    for l in Y:  # under trees and in shadows the line goes on, not across a junction
        if J and l[0, 0] - J[-1][-1, 0] < (70 if big else 62) and l[0, 0] > J[-1][-1, 0] - 1 and abs(l[0, 1] - J[-1][-1, 1]) < 1.6 and not any(J[-1][-1, 0] - 3 < v < l[0, 0] + 3 for v in q['jn']): J[-1] = np.r_[J[-1], l]
        else: J.append(l)
    ylen = sum(l[-1, 0] - l[0, 0] for l in J)
    for l in J:
        if l[-1, 0] - l[0, 0] < 14: continue
        a, b = l[0, 0], l[-1, 0]; s = np.arange(a, b, 3.); s = np.r_[s, b]; v = np.interp(s, l[:, 0], l[:, 1]); m = min(3, len(v) // 3); v = np.convolve(np.pad(v, m, 'edge'), np.ones(2 * m + 1) / (2 * m + 1), 'valid') if m else v; out.append((1, .10, at(s, v)))
    if big or ylen > .3 * L[-1]:
        for k, yl, wt, l in q['lines']:
            l = np.array(l); P_ = at(l[:, 0], l[:, 1]); d = K.query(P_)[0] if K is not None else np.full(len(l), 9.); n = l[-1, 0] - l[0, 0]
            if np.median(d) < .85: continue
            if k == 0 and yl < 5 and wt > 24 and n > 12: out.append((0, .12, P_))
            if k == 2 and wt > 22 and np.abs(l[:, 1]).max() < 6.5 and q['kind'] in ('trunk', 'primary', 'trunk_link', 'primary_link'): out.append((0, .10, P_))
    return out
if __name__ == '__main__' and 'trace' not in sys.argv:
    from scipy.spatial import cKDTree
    from pyproj import Transformer
    TF = Transformer.from_crs(4326, C['crs'], always_xy=True); k = []
    for f in json.load(open(f'{P}/raw/city/curbs.json'))['features']:
        for l in (f.get('geometry') or {}).get('paths', []): a = np.array(l, float); x, y = TF.transform(a[:, 0], a[:, 1]); b = np.c_[(np.asarray(x) - C['x0']) * U, D - (np.asarray(y) - C['y0']) * U]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(b, axis=0).T))]; u = np.arange(0, s[-1] + .3, .3); k.append(np.c_[np.interp(u, s, b[:, 0]), np.interp(u, s, b[:, 1])])
    K = cKDTree(np.concatenate(k)); Q = json.load(open(OUT)); M = []; tot = [0., 0.]
    for q in Q:
        for c, w, l in clean(q, K):
            l = l[(l > 4).all(1) & (l[:, 0] < W - 4) & (l[:, 1] < D - 4)]
            if len(l) > 1: M.append([c, w, *np.round(l, 1).ravel().tolist()]); tot[c] += np.hypot(*np.diff(l, axis=0).T).sum()
    J = json.load(open(f'{P}/web/world.json')); m = J['extra']['more']; m['mark'] = m.get('mark', []) + M; json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('paint on the other streets: yellow', round(tot[1]), 'm, white', round(tot[0]), 'm in', len(M), 'lines')
