"""Real street edges. The City's surveyed curb lines are found from the middle of every street, side by side, and the street is redrawn between them; the lines themselves become raised kerbs."""
import json, math, numpy as np, cv2
from scipy.spatial import cKDTree

KINDS = ('residential', 'tertiary', 'secondary', 'primary', 'trunk', 'unclassified', 'living_street', 'tertiary_link', 'primary_link')


def resample(a, step):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]
    if s[-1] < .3: return a[:1], s[:1]
    q = np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1)); return np.c_[np.interp(q, s, a[:, 0]), np.interp(q, s, a[:, 1])], q


def lines(HV, loc2, W, D):
    out = []
    for f in json.load(open(HV + 'curbs.json'))['features']:
        for p in (f.get('geometry') or {}).get('paths', []):
            a = loc2(p); a = a[np.r_[True, np.hypot(*np.diff(a, axis=0).T) > .02]]
            if len(a) > 1 and (a > 3).all() and (a[:, 0] < W - 3).all() and (a[:, 1] < D - 3).all(): out.append(a)
    return out


def streets(road, lanes, L, S=2):
    """road: 0/1 raster at S cells a metre, drawn with guessed widths. Returns it with the surveyed widths where there are curbs."""
    P = np.concatenate([resample(a, .25)[0] for a in L]); T = cKDTree(P); fix = lambda a: np.int32(np.round(np.asarray(a) * S * 16)); new = np.zeros_like(road); old = np.zeros_like(road); got = tot = 0
    for q in lanes:
        if q['kind'] not in KINDS: continue
        a, s = resample(np.array(q['p'], float), 1.)
        if len(a) < 4: continue
        v = np.gradient(a, axis=0); v /= np.maximum(np.hypot(*v.T), 1e-6)[:, None]; n = np.c_[-v[:, 1], v[:, 0]]; side = []
        lim = q['w'] / 2 + 7.5
        for sg in (-1, 1):
            ts = np.arange(2.2, lim, .2); hit = (T.query((a[:, None] + (n * sg)[:, None] * ts[None, :, None]).reshape(-1, 2), distance_upper_bound=.17)[0] < .17).reshape(len(a), -1); d = np.where(hit.any(1), ts[hit.argmax(1)], np.nan)
            ok = np.isfinite(d); tot += len(a); got += ok.sum()
            if ok.sum() > max(4, .22 * len(a)):
                k = np.arange(len(a)); near = np.abs(k[:, None] - k[ok][None]).min(1); f = np.interp(k, k[ok], d[ok]); med = np.median(d[ok]); f = np.where(near > 14, med, f); f = np.where(np.isfinite(d), d, np.minimum(f, med + .4))
            else: f = np.full(len(a), q['w'] / 2)
            side.append(a + n * sg * f[:, None])
        q['l'], q['r'] = [round(float(np.median(np.hypot(*(e - a).T))), 2) for e in side]; A, B = side; cv2.polylines(old, [fix(a)], False, 1, int((q['w'] + .8) * S), cv2.LINE_8, 4)
        for i in range(len(a) - 1): cv2.fillConvexPoly(new, fix([A[i], A[i + 1], B[i + 1], B[i]]), 1, cv2.LINE_8, 4)
    keep = (road > 0) & (old == 0)  # car parks, drives and alleys stay as they were
    out = np.maximum(new, np.uint8(keep)); out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), 'u1'))
    print('   curbs found beside', round(100 * got / max(tot, 1)), '% of the streets', flush=True); return out


def kerbs(L, road, ramps, S=2, step=2.):
    """Points along each curb with the way to the pavement: x, z, nx, nz, height (0 at a ramp); a break between lines has height -1."""
    R = cKDTree(ramps) if len(ramps) else None; out = []; big = road.shape
    at = lambda p: road[np.clip((p[:, 1] * S).astype(int), 0, big[0] - 1), np.clip((p[:, 0] * S).astype(int), 0, big[1] - 1)]
    for a in L:
        p, s = resample(a, .5)
        if len(p) < 4: continue
        v = np.gradient(p, axis=0); v /= np.maximum(np.hypot(*v.T), 1e-6)[:, None]; n = np.c_[-v[:, 1], v[:, 0]]
        sg = sum(at(p + n * t).astype(int) - at(p - n * t).astype(int) for t in (.8, 1.4, 2.2)); tot = sg.sum()
        if abs(tot) < .25 * len(p): continue  # no street on one side: an island edge or an old line
        n = -n * np.sign(tot)  # away from the street
        h = np.ones(len(p))
        if R is not None: h = np.clip((R.query(p)[0] - .8) / .9, 0, 1)
        h = np.minimum(h, np.clip(np.minimum(s, s[-1] - s) / .6 + .15, 0, 1))
        keep = [0]  # fewer points on straight runs, all of them where it bends or dips
        for i in range(1, len(p) - 1):
            j = keep[-1]
            if s[i] - s[j] >= step - .01 or abs(h[i] - h[j]) > .24 or n[i] @ n[j] < .985: keep.append(i)
        keep.append(len(p) - 1); out.append(np.c_[p, n, h][keep])
    return out
