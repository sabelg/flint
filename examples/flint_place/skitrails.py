"""The groomed ski trails of winter and the posts beside them, as the City of Aspen maps them (citymap.py): python skitrails.py PLACE -> extra.ski in world.json. After trails.py."""
import sys, json, struct, zlib, numpy as np
P = sys.argv[1]; F = f'{P}/web/world.json'; J = json.load(open(F)); W, D = J['wide'], J['deep']; V = f'{P}/raw/city/v/'
b = open(f'{P}/web/near.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; N = []
for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; N.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
road, wet = [np.cumsum(N[k].reshape(D, W), 1, dtype='u1').astype('f4') * .063 - 8.06 for k in (0, 5)]; cov = N[4].reshape(D, W); at = lambda a, q: a[np.clip(q[:, 1].astype(int), 0, D - 1), np.clip(q[:, 0].astype(int), 0, W - 1)]; out = []; tot = 0
for o in json.load(open(V + 'skitrails.json')):
    a = o['a']; hard = a.get('difficulty', ''); kind = 1 if 'Easiest' in hard else 3 if 'Difficult' in hard else 2
    if hard in ('', 'N/A') and a.get('ski') != 'yes': continue  # plowed and packed ways are drawn as trails already
    for q in o['p']:
        q = np.array(q)[:, :2]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        if s[-1] < 8: continue
        t = np.arange(0, s[-1], 3.); m = np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1); m = np.stack([np.convolve(np.pad(m[:, k], 2, 'edge'), np.ones(5) / 5, 'valid') for k in (0, 1)], 1)
        ok = (m[:, 0] > 6) & (m[:, 0] < W - 6) & (m[:, 1] > 6) & (m[:, 1] < D - 6); ok &= (at(road, m) < 1.) & (at(cov, m) != 13) & (at(wet, m) < 0); i = 0
        while i < len(m):
            j = i
            while j < len(m) and ok[j]: j += 1
            if j - i > 3: out.append([kind, *np.round(m[i:j], 1).ravel().tolist()]); tot += (j - i) * 3
            i = max(j, i + 1)
posts = [[round(v, 1) for v in o['p'][0][0][:2]] for o in json.load(open(V + 'skisigns.json')) if o['p'] and 6 < o['p'][0][0][0] < W - 6 and 6 < o['p'][0][0][1] < D - 6]; Q = np.array(posts); posts = [q for q, k in zip(posts, (at(road, Q) < -.3) & (at(cov, Q) != 13)) if k]
J['extra']['ski'] = dict(t=out, s=posts); json.dump(J, open(F, 'w'), separators=(',', ':'), ensure_ascii=False); print('groomed ski trails', len(out), 'pieces', round(tot / 1000, 1), 'km, posts', len(posts))
