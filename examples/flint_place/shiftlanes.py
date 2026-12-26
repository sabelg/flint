"""Where slanted cars stand on one side the traffic keeps to the other: moves the lines that cars follow. Used by parking.py (streets) and drives.py (scenic drives)."""
import json, os, math, numpy as np
from scipy.spatial import cKDTree
class Shift:
    def __init__(s, P):
        F = f'{P}/shift.json'; s.on = os.path.exists(F); s.W = {}
        if s.on:
            for n, A, u, v in json.load(open(F)): s.W.setdefault(n, []).append((np.array(A, float), np.array(u), np.array(v)))
            s.T = {n: [cKDTree(a[0]) for a in l] for n, l in s.W.items()}
    def line(s, name, p):
        """a line of points along the street, closer together and moved sideways where needed; both ends stay"""
        if not s.on: return p
        W = [(w, t) for n in ([name] if name else s.W) for w, t in zip(s.W.get(n, []), s.T.get(n, []))]
        if not W: return p
        p = np.array(p, float).reshape(-1, 2); out = [p[0]]; hit = False
        for a, b in zip(p[:-1], p[1:]):
            L = np.hypot(*(b - a)); m = max(1, int(L / 4)); q = a + (b - a) * np.arange(1, m + 1)[:, None] / m; add = []; d_ = (b - a) / max(L, .01)
            for i, c in enumerate(q):
                sh = np.zeros(2)
                for (A, u, v), t in W:
                    d, j = t.query(c)
                    if d > 1.6: continue
                    e = A[min(j + 1, len(A) - 1)] - A[max(j - 1, 0)]; e /= np.hypot(*e) + 1e-9
                    if abs(e @ d_) < .9: continue
                    w = float(np.interp(j * .5, u, v)); sh = np.array([-e[1], e[0]]) * w; break
                if np.abs(sh).max() > .02 and not (len(add) and False): hit = True; add.append(c + sh)
                elif i == m - 1 or (add and True): add.append(c)
            out += add if add else [b]
        return np.round(np.array(out), 1) if hit else p
