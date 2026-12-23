"""Which shop stands behind which stretch of wall. Names, kinds and rough places come from Overture Maps (PLACE/shops.txt) and OpenStreetMap; the walls from the City's buildings.
A slot is a stretch of wall 4 to 7 m wide that looks at a pavement, a mall or a street. Every shop gets the slot that suits all of them together best."""
import os, re, math, numpy as np
from scipy.optimize import linear_sum_assignment
OSM = dict(tattoo=11, cosmetics=11, massage=11, restaurant=1, bar=4, pub=4, nightclub=4, cafe=5, fast_food=5, bank=9, gallery=2, clothes=0, sports=3, outdoor=3, alcohol=6, wine=6, supermarket=6, chemist=6, cannabis=6, butcher=6, jewelry=7, optician=7, beauty=11, hairdresser=11, books=10, second_hand=10, bakery=5, hotel=8, guest_house=8, rental=3, bicycle_rental=3, dry_cleaning=9, cinema=4)
norm = lambda n: re.sub(r'^the|aspen|bar$|bistro$|gallery$|cafe$|bank$|restaurant$|shop$|co$', '', re.sub(r'[^a-zà-ÿ0-9]', '', n.lower().split('(')[0].split('/')[0]))


def shops(P, loc2, places):
    out = []; c = 0
    if os.path.exists(f'{P}/shops.txt'):
        for l in open(f'{P}/shops.txt', encoding='utf8').read().split('\n'):
            if l.startswith('#'): c = int(l[1:]); continue
            for q in filter(None, l.split(';')): n, x, y = q.split('|'); p = loc2([[-106.835 + int(x) / 1e5, 39.183 + int(y) / 1e5]])[0]; out.append([n, c, float(p[0]), float(p[1]), 0])
    seen = {norm(o[0]): o for o in out}
    for x, z, n, k in places:
        if k not in OSM: continue
        n = re.sub(r' \(.*', '', n); o = seen.get(norm(n))
        if o: o[2:] = [float(x), float(z), 1]; continue  # OpenStreetMap knows the door, not just the address
        out.append([n, OSM[k], float(x), float(z), 1]); seen[norm(n)] = out[-1]
    return out


def slots(WL, front):
    """WL: ax, az, bx, bz, nx, nz, base, style, height, photo. front(x, z) -> how far a street, pavement or mall is, or None when something stands in the way."""
    S = []
    for w in WL:
        a, b, n, h, photo = np.array(w[:2]), np.array(w[2:4]), np.array(w[4:6]), w[8], w[9]; L = float(np.hypot(*(b - a)))
        if L < 3.9 or h < 3.7: continue
        k = max(1, int(L // 5.4)); u = (b - a) / L
        for i in range(k):
            c = a + u * L * (i + .5) / k; f = front(c, n)
            if f is None: continue
            S.append((c[0], c[1], n[0], n[1], min(L / k - .14, 7.2), h, photo, f))
    keep = []; P = np.array([s[:4] for s in S])  # two skins of one wall: keep the outer
    for i, s in enumerate(S):
        d = P[:, :2] - P[i, :2]; al = np.abs(d @ np.array([-P[i, 3], P[i, 2]])); ou = d @ P[i, 2:4]; same = (P[:, 2:4] @ P[i, 2:4] > .9) & (al < 2.4) & (np.arange(len(S)) != i) & (np.abs(ou) < 2.5)
        if (same & ((ou > .02) | ((np.abs(ou) <= .02) & (np.arange(len(S)) < i)))).any(): continue
        keep.append(s)
    return keep


def place(SH, SL):
    A = np.array([s[2:4] for s in SH]); B = np.array([s[:2] for s in SL]); d = np.hypot(*(A[:, None] - B[None]).transpose(2, 0, 1)); f = np.array([s[7] for s in SL]); ph = np.array([s[6] for s in SL]); sure = np.array([s[4] for s in SH])
    cost = np.where(d < 58, d ** 1.5 * np.where(sure, 1.6, 1.)[:, None] + f * 6 + ph * 25, 5e3); i, j = linear_sum_assignment(cost); return [(SH[a], SL[b]) for a, b in zip(i, j) if cost[a, b] < 4e3]
