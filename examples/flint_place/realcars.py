"""Parked cars where the County's 2025 air photo shows them. python realcars.py PLACE (after parking.py): the guessed cars on the streets that were looked at make way for realcars.txt"""
import sys, json, struct, zlib, math, numpy as np
from scipy.spatial import cKDTree
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; J = json.load(open(f'{P}/web/world.json')); M = J['extra']['more']; R = np.array([[float(v) for v in l.split()] for l in open(f'{P}/realcars.txt') if l[0] != '%'])
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(zlib.decompress(b[p:p + c])); p += c
    return o
B = load(f'{P}/web/props.bin'); N = load(f'{P}/web/near.bin'); cov = np.frombuffer(N[4], 'u1').reshape(D, W); G = np.frombuffer(B[1], '<f4').reshape(-1, 4)
A = np.vstack([np.reshape([float(v) for v in l.split()], (-1, 2)) for l in open(f'{P}/realcars_streets.txt')]); near = cKDTree(A); mid = lambda x, z: 3840 < x < 4560 and 3180 < z < 3790
keep = np.array([mid(x, z) or near.query((x, z))[0] > 13 for x, z in G[:, :2]]); B[1] = G[keep].tobytes(); G = G[keep]
old = [c for c in M['cars'] if len(c) < 5]; real = cKDTree(R[:, :2]); old = [c for c in old if real.query(c[:2])[0] > 3.1]; stay = cKDTree(np.vstack([G[:, :2], np.array([c[:2] for c in old])])); hard = cKDTree(np.array([q[:2] for k in ('signal', 'bench', 'pin', 'mail', 'charger', 'flag', 'art', 'busstop') for q in M.get(k, [])]))
r = np.random.default_rng(9); out = []; lost = {}
for x, z, a, k in R:
    c, s = math.cos(a), math.sin(a); wall = any(cov[min(D - 1, max(0, int(z + s * u + c * v))), min(W - 1, max(0, int(x + c * u - s * v)))] == 13 for u in (-2.1, 0, 2.1) for v in (-.8, .8)); why = 'wall' if wall else 'another car' if stay.query((x, z))[0] < 2.7 else 'thing' if hard.query((x, z))[0] < 1.4 else ''
    if why: lost[why] = lost.get(why, 0) + 1; continue
    out.append([round(x, 2), round(z, 2), round(a, 3), 3072 + int(k), int(r.choice(4, p=(.46, .20, .20, .14)))])
M['cars'] = old + out; n = len(B); c_ = [zlib.compress(a, 9) for a in B]; open(f'{P}/web/props.bin', 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', len(a), len(c)) for a, c in zip(B, c_)) + b''.join(c_)); json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('real cars', len(out), 'left out', lost, 'guessed cars gone', int((~keep).sum()), 'still guessed', len(G) + len(old))
