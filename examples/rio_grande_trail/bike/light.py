"""A lighter copy of the trail for live riding: python light.py -> live.bin. Keeps what a rider can see."""
import os, struct, sys, numpy as np
from scipy.spatial import cKDTree
T = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'); f = np.memmap(T + 'trail.bin', 'u1', 'r'); import json; names = {v: k for k, v in json.load(open(T + 'names.json')).items()}
z = np.load(T + 'ride.npz'); C = z['C']; S = np.arange(len(C)) * .5; q = (S > 10) & (S < 290); KT = cKDTree(np.c_[C[q, 0], -C[q, 2]]); u32 = lambda o, n=1: np.frombuffer(f[o:o + 4 * n].tobytes(), '<u4')
o = 4; nm = int(u32(o)[0]); o += 4
for _ in range(nm):
    o += 48
    for k in range(3): w, h = u32(o, 2); o += 8 + 4 * int(w) * int(h)
head = o; n = int(u32(o)[0]); o += 4; out = []; stat = {}; r = np.random.default_rng(1); SHOW = len(sys.argv) > 1 and sys.argv[1] == 'show'
for i in range(n):
    m, nv, ni, c = [int(v) for v in u32(o, 4)]; g = 16 + nv * 36 + 4 * ni; nam = names[m]; key = (nam.rstrip('0123456789') if nam[:4] == 'leaf' else nam, nv * 0 + (ni // 3 > 3000)); s = stat.setdefault(key, [0, 0, 0, 0.]); s[0] += 1; s[1] += nv; s[2] += max(1, c); s[3] += ni / 3 * max(1, c); body = f[o:o + g]; M = np.frombuffer(f[o + g:o + g + 64 * c].tobytes(), '<f4').reshape(-1, 16)
    if not SHOW:
        if c:
            d = KT.query(M[:, [12, 14]])[0]; keep = np.ones(c, bool); t = ni / 3
            if nam == 'blade': keep = (d < (11 if t > 1500 else 60)) if t > 1500 else (d < 90)
            elif nam == 'dry': keep = d < 7
            elif nam == 'stone': keep = d < (17 if t > 30000 else 60 if t > 20000 else 12); keep &= (r.random(c) < .8)
            elif nam == 'wood' and t < 30000 and nv < 20000 and M[:, 5].std() < 1e-6: keep = d < 6
            if nam == 'wood' and c > 400 and M[:, 5].std() > 1e-3: keep = d < 30
            if nam == 'leaf' and c > 400: keep = d < 160
            M = M[keep]
            if not len(M): o += g + 64 * c; continue
            cut = .22 if nam == 'stone' and t > 30000 else .45 if nam == 'stone' and 9000 < t < 20000 else .5 if nam == 'blade' and t > 1500 else .5 if nam == 'wood' and 3000 < t < 18000 and M[:, 5].std() < 1e-6 else 1.
            n2 = int(t * cut) * 3; b = bytearray(body[:16].tobytes()); b[8:12] = np.uint32(n2).tobytes(); b[12:16] = np.uint32(len(M)).tobytes(); out.append(bytes(b) + body[16:16 + nv * 36 + 4 * n2].tobytes() + M.tobytes()); s[3] += n2 / 3 * len(M) - t * c; s[2] -= c - len(M)
        else: out.append(body.tobytes())
    o += g + 64 * c
for k, v in sorted(stat.items(), key=lambda x: -x[1][3]): print(k, 'meshes', v[0], 'verts', round(v[1] / 1e6, 2), 'copies', v[2], 'Mtri', round(v[3] / 1e6, 1))
print('total Mtri', round(sum(v[3] for v in stat.values()) / 1e6))
if not SHOW: open(T + 'live.bin', 'wb').write(f[:head].tobytes() + struct.pack('<I', len(out)) + b''.join(out)); print(len(out), 'meshes')
