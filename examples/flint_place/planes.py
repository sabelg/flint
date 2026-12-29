"""python planes.py PLACE x0 z0 x1 z1 [least width] : the walls that stand there, as whole flat fronts: middle x z, facing (0 north, 90 east), width, foot, top, pieces, kind (99: a photographed wall)"""
import sys, struct, zlib, numpy as np, town_io as t
_C = {}
def pieces(P):
    if P in _C: return _C[P]
    W, V, ii, pos, T, b = t.load(P); tri = ii.reshape(-1, 3); tile = np.searchsorted([q[3] for q in W['tiles']], np.arange(0, len(ii), 3), 'right') - 1; tri = tri + np.array([q[2] for q in W['tiles']])[tile][:, None]; m = (np.abs(V['n'][tri[:, 0], 1]) < 40) & ((V['q'][tri[:, 0], 0] & 63) < 8); tri = tri[m]; A = pos[tri]; n = V['n'][tri[:, 0], :3] / 127.; k = V['q'][tri[:, 0], 0] & 63
    b_ = open(f'{P}/fronts0.bin' if __import__('os').path.exists(f'{P}/fronts0.bin') else f'{P}/web/fronts.bin', 'rb').read(); c_ = struct.unpack_from('<I', b_, 8)[0]; F = np.frombuffer(zlib.decompress(b_[12:12 + c_]), '<f4').reshape(-1, 3, 8); F = F[np.abs(F[:, 0, 4]) < .3]; A = np.r_[A, F[:, :, :3] + [0, W['low'], 0]]; n = np.r_[n, F[:, 0, 3:6]]; k = np.r_[k, np.full(len(F), 99)]; n[:, 1] = 0; n /= np.linalg.norm(n, axis=1)[:, None]; _C[P] = A, n, k; return _C[P]
def planes(P, box, minw=3.):
    A, n, kd = pieces(P); x0, z0, x1, z1 = box; c = A.mean(1); m = (A[:, :, 0].max(1) > x0) & (A[:, :, 0].min(1) < x1) & (A[:, :, 2].max(1) > z0) & (A[:, :, 2].min(1) < z1); A, n, kd = A[m], n[m], kd[m]; a = np.degrees(np.arctan2(n[:, 0], -n[:, 2])) % 360; d = (n[:, 0] * A[:, 0, 0] + n[:, 2] * A[:, 0, 2]); out = []; left = np.ones(len(A), bool)
    while left.any():
        k = np.nonzero(left)[0][0]; same = left & (np.abs((a - a[k] + 180) % 360 - 180) < 4); p0 = A[k].mean(0)[[0, 2]]; nk = n[k, [0, 2]]; off = (A[:, :, [0, 2]].mean(1) - p0) @ nk; s = same & (np.abs(off) < .5); tt = np.array([nk[1], -nk[0]]); I = np.nonzero(s)[0]; u = (A[I][:, :, [0, 2]] - p0) @ tt; lo, hi = u.min(1), u.max(1); j = int(np.nonzero(I == k)[0][0]); L, H = lo[j], hi[j]; got = np.zeros(len(I), bool); got[j] = True
        while True:
            new = ~got & (lo < H + .4) & (hi > L - .4)
            if not new.any(): break
            got |= new; L, H = min(L, lo[new].min()), max(H, hi[new].max())
        J = I[got]; left[J] = False
        if H - L < minw: continue
        o = ((A[J][:, :, [0, 2]] - p0) @ nk).max(); m_ = p0 + tt * (L + H) / 2 + nk * o; out.append((round(float(m_[0]), 2), round(float(m_[1]), 2), round(float(a[k]), 1), round(float(H - L), 2), round(float(A[J][:, :, 1].min()), 2), round(float(A[J][:, :, 1].max()), 2), len(J), int(np.bincount(kd[J]).argmax())))
    return sorted(out)
if __name__ == '__main__':
    for o in planes(sys.argv[1], [float(v) for v in sys.argv[2:6]], float(sys.argv[6]) if len(sys.argv) > 6 else 3.): print(*o)
