"""Read and write build.bin: every wall and roof of the town as points of 20 bytes."""
import struct, zlib, json, numpy as np
DT = np.dtype([('p', '<i2', 4), ('n', 'i1', 4), ('uv', '<u2', 2), ('q', 'u1', 4)])


def load(P):
    W = json.load(open(f'{P}/web/world.json')); b = open(f'{P}/web/build.bin', 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(np.frombuffer(zlib.decompress(b[p:p + c]), 'u1')); p += c
    d = o[0].reshape(20, -1).T; raw = np.cumsum(d, 0, dtype='u1'); V = np.ascontiguousarray(raw).view(DT).ravel().copy(); z = np.ascontiguousarray(o[1].reshape(4, -1).T).view('<u4').ravel(); ii = np.cumsum((z >> 1).astype('i8') ^ -(z & 1).astype('i8')); pos = np.zeros((len(V), 3)); T = np.zeros(len(V), 'i4'); n_ = len(W['tiles'])
    for k, t in enumerate(W['tiles']): a, e = t[2], (W['tiles'][k + 1][2] if k + 1 < n_ else len(V)); pos[a:e] = V['p'][a:e, :3] / [64, 32, 64] + [t[0], 1000 + W['low'], t[1]]; T[a:e] = k
    return W, V, ii, pos, T, b


def save(P, V, old, index=None):
    raw = V.view('u1').reshape(len(V), 20); d = raw.copy(); d[1:] -= raw[:-1]; r = np.ascontiguousarray(d.T).tobytes(); c = zlib.compress(r, 9); l0 = struct.unpack_from('<II', old, 4)[1]; r1, l1 = struct.unpack_from('<II', old, 12); body = old[20 + l0:20 + l0 + l1]
    if index is not None: body = zlib.compress(index, 9); r1, l1 = len(index), len(body)
    open(f'{P}/web/build.bin', 'wb').write(struct.pack('<IIIII', 2, len(r), len(c), r1, l1) + c + body)


def walls(V, pos, sel):
    """upright pieces of wall: middle x z, normal, width, foot, top, style, seed"""
    i = np.nonzero(sel & (np.abs(V['n'][:, 1]) < 40) & ((V['q'][:, 0] & 63) < 8))[0]; key = {}
    for j in i: n = V['n'][j] / 127.; key.setdefault((round(float(np.arctan2(n[2], n[0])) / .08), round(float(n[0] * pos[j, 0] + n[2] * pos[j, 2]) / .4), int(V['q'][j, 1]), int(V['q'][j, 0])), []).append(j)
    out = []
    for (_, _, s, st), js in key.items():
        n = V['n'][js[0]] / 127.; t = np.array([n[2], -n[0]]); p = pos[js]; u = p[:, [0, 2]] @ t; m = p[0, [0, 2]] + t * ((u.min() + u.max()) / 2 - u[0]); out.append((round(float(m[0]), 2), round(float(m[1]), 2), round(float(n[0]), 2), round(float(n[2]), 2), round(float(np.ptp(u)), 1), round(float(p[:, 1].min()), 1), round(float(p[:, 1].max()), 1), st, s))
    return sorted(out, key=lambda w: -w[4])
