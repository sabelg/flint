"""Two overlapping scenes from trail.bin, because Flint can hold 262,143 objects: python halves.py -> half0/trail.bin half1/trail.bin"""
import numpy as np, os, json
from scipy.spatial import cKDTree
z = np.load('ride.npz'); C = z['C'][:, [0, 2]]; s = np.arange(len(C)) * .5 - 70; CUT = 330.; T = [cKDTree(C[(s > -30) & (s < CUT + 4)]), cKDTree(C[(s > CUT - 4) & (s < 700)])]; NM = {v: k for k, v in json.load(open('names.json')).items()}
b = np.memmap('trail.bin', 'u1', 'r'); u = lambda p: int(b[p:p + 4].view('<u4')[0]); o = 4; nm = u(o); o += 4
for _ in range(nm):
    o += 48
    for _ in range(3): w, h = u(o), u(o + 4); o += 8 + w * h * 4
os.makedirs('half0', exist_ok=True); os.makedirs('half1', exist_ok=True); F = [open(f'half{k}/trail.bin', 'wb') for k in (0, 1)]; at = []
for f in F: f.write(b[:o].tobytes()); at.append(f.tell()); f.write(b'\0\0\0\0')
n = u(o); o += 4; cnt = [[0, 0], [0, 0]]
for _ in range(n):
    w, nv, ni, c = u(o), u(o + 4), u(o + 8), u(o + 12); s0 = o; o += 16 + nv * 36 + ni * 4; name = NM[w]
    if not c:
        for k in (0, 1): F[k].write(b[s0:o].tobytes()); cnt[k][0] += 1; cnt[k][1] += 1
        continue
    M = np.array(b[o:o + c * 64].view('<f4')).reshape(-1, 4, 4); far = {'dry': 70., 'blade': 185., 'stone': 185., 'wood': 330., 'leaf': 330., 'fall': 120.}.get(name, 460.)
    for k in (0, 1):
        q = T[k].query(np.c_[M[:, 3, 0], -M[:, 3, 2]])[0] < far
        if q.any(): F[k].write(np.array([w, nv, ni, int(q.sum())], '<u4').tobytes() + b[s0 + 16:o].tobytes() + M[q].tobytes()); cnt[k][0] += 1; cnt[k][1] += int(q.sum())
    o += c * 64
for k in (0, 1): F[k].seek(at[k]); F[k].write(np.uint32(cnt[k][0]).tobytes()); F[k].close(); print('half', k, cnt[k][1], 'objects'); assert cnt[k][1] < 258000
